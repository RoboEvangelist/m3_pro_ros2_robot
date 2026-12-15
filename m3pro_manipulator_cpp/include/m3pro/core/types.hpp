#ifndef M3PRO_CORE_TYPES_HPP_
#define M3PRO_CORE_TYPES_HPP_

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <array>
#include <cmath>
#include <cstdint>

#include "m3pro/core/status.hpp"

namespace m3pro::core {

struct SE3Pose {
  Eigen::Matrix3d rot{Eigen::Matrix3d::Identity()};
  Eigen::Vector3d pos{Eigen::Vector3d::Zero()};

  static SE3Pose identity() noexcept { return SE3Pose{}; }

  static SE3Pose from_rpy_xyz(
      const double roll,
      const double pitch,
      const double yaw,
      const Eigen::Vector3d& xyz) noexcept {
    const double cr = std::cos(roll), sr = std::sin(roll);
    const double cp = std::cos(pitch), sp = std::sin(pitch);
    const double cy = std::cos(yaw), sy = std::sin(yaw);

    SE3Pose out;
    out.rot(0, 0) = cy * cp;
    out.rot(0, 1) = cy * sp * sr - sy * cr;
    out.rot(0, 2) = cy * sp * cr + sy * sr;
    out.rot(1, 0) = sy * cp;
    out.rot(1, 1) = sy * sp * sr + cy * cr;
    out.rot(1, 2) = sy * sp * cr - cy * sr;
    out.rot(2, 0) = -sp;
    out.rot(2, 1) = cp * sr;
    out.rot(2, 2) = cp * cr;
    out.pos = xyz;
    return out;
  }

  Eigen::Vector3d transform_point(const Eigen::Vector3d& p) const noexcept { return rot * p + pos; }

  SE3Pose compose(const SE3Pose& rhs) const noexcept {
    SE3Pose out;
    out.rot = rot * rhs.rot;
    out.pos = rot * rhs.pos + pos;
    return out;
  }

  SE3Pose inverse() const noexcept {
    SE3Pose out;
    out.rot = rot.transpose();
    out.pos = -(out.rot * pos);
    return out;
  }

  Eigen::Vector3d rpy() const noexcept {
    constexpr double kEps = 1e-12;
    const double pitch = std::atan2(-rot(2, 0), std::hypot(rot(0, 0), rot(1, 0)));
    double roll = 0.0;
    double yaw = 0.0;
    if (std::fabs(rot(2, 0)) < 1.0 - kEps) {
      roll = std::atan2(rot(2, 1), rot(2, 2));
      yaw = std::atan2(rot(1, 0), rot(0, 0));
    } else if (rot(2, 0) < 0.0) {
      roll = std::atan2(rot(0, 1), rot(1, 1));
    } else {
      roll = -std::atan2(rot(0, 1), rot(1, 1));
    }
    return Eigen::Vector3d(roll, pitch, yaw);
  }

  Eigen::Quaterniond quaternion() const noexcept {
    Eigen::Quaterniond q(rot);
    q.normalize();
    return q;
  }

  bool is_valid(const double ortho_tol = 1e-3) const noexcept {
    if (!rot.allFinite() || !pos.allFinite()) {
      return false;
    }
    const Eigen::Matrix3d err = rot.transpose() * rot - Eigen::Matrix3d::Identity();
    return err.norm() <= ortho_tol && std::fabs(rot.determinant() - 1.0) <= ortho_tol;
  }
};

using JointArray5 = std::array<double, kNumArmJoints>;

struct ServoWireCommand {
  std::array<int16_t, kNumWireServos> joints_deg{90, 130, 0, 5, 90, 30};
  int16_t time_ms{1500};
};

struct SingleServoWireCommand {
  uint8_t id{6};
  int16_t joint_deg{30};
  int16_t time_ms{1200};
};

struct GripperFeedback {
  double wire_deg{30.0};
  double urdf_rad{0.0};
  double normalized_closure{0.0};
  double aperture_m{0.068};
  bool is_moving{false};
  bool object_detected_in_jaws{false};
};

struct ArmConfigurationSnapshot {
  JointArray5 kin_deg{90.0, 130.0, 0.0, 5.0, 90.0};
  JointArray5 urdf_rad{0.0, 40.0 * kDegToRad, -90.0 * kDegToRad, -85.0 * kDegToRad, 0.0};
  JointArray5 vel_deg_s{0.0, 0.0, 0.0, 0.0, 0.0};
  ServoWireCommand last_wire{};
  GripperFeedback gripper{};
  SE3Pose ee_pose_base{};
  SE3Pose cam_optical_pose_base{};
  Eigen::Vector3d jaw_center_base{Eigen::Vector3d::Zero()};
  Eigen::Vector3d jaw_axis_base{Eigen::Vector3d::UnitY()};
  bool is_moving{false};
  bool has_hardware_readback{false};
  uint64_t stamp_ns{0};
};

constexpr int16_t round_to_i16(const double v) noexcept {
  return (v >= 0.0) ? static_cast<int16_t>(v + 0.5) : static_cast<int16_t>(v - 0.5);
}

constexpr double wrap_angle_pi(double rad) noexcept {
  while (rad > kPi) {
    rad -= 2.0 * kPi;
  }
  while (rad < -kPi) {
    rad += 2.0 * kPi;
  }
  return rad;
}

constexpr double wrap_angle_half_pi(double rad) noexcept {
  rad = wrap_angle_pi(rad);
  if (rad > 0.5 * kPi) {
    rad -= kPi;
  } else if (rad < -0.5 * kPi) {
    rad += kPi;
  }
  return rad;
}

constexpr JointArray5 kin_deg_to_urdf_rad(const JointArray5& kin_deg) noexcept {
  JointArray5 out{};
  for (std::size_t i = 0; i < kNumArmJoints; ++i) {
    out[i] = (kin_deg[i] - 90.0) * kDegToRad;
  }
  return out;
}

constexpr JointArray5 urdf_rad_to_kin_deg(const JointArray5& urdf_rad) noexcept {
  JointArray5 out{};
  for (std::size_t i = 0; i < kNumArmJoints; ++i) {
    out[i] = urdf_rad[i] * kRadToDeg + 90.0;
  }
  return out;
}

constexpr ServoWireCommand kin_to_wire(
    const JointArray5& kin_deg, const double gripper_deg, const int16_t time_ms) noexcept {
  ServoWireCommand cmd;
  // Hardware wire convention: base servo 1 is mirrored (180 - j1_kin).
  cmd.joints_deg[0] = round_to_i16(180.0 - kin_deg[0]);
  for (std::size_t i = 1; i < kNumArmJoints; ++i) {
    cmd.joints_deg[i] = round_to_i16(kin_deg[i]);
  }
  cmd.joints_deg[5] = round_to_i16(gripper_deg);
  cmd.time_ms = time_ms;
  return cmd;
}

constexpr JointArray5 wire_to_kin_deg(const ServoWireCommand& wire) noexcept {
  return JointArray5{
      180.0 - static_cast<double>(wire.joints_deg[0]),
      static_cast<double>(wire.joints_deg[1]),
      static_cast<double>(wire.joints_deg[2]),
      static_cast<double>(wire.joints_deg[3]),
      static_cast<double>(wire.joints_deg[4]),
  };
}

}  // namespace m3pro::core

#endif  // M3PRO_CORE_TYPES_HPP_
