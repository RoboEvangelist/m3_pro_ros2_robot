#ifndef M3PRO_CORE_TYPES_HPP_
#define M3PRO_CORE_TYPES_HPP_

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <array>
#include <cmath>
#include <cstdint>

#include "m3pro/core/status.hpp"

namespace m3pro::core {

// Default SO(3) orthogonality and unit-determinant tolerance for SE3Pose validation.
inline constexpr double kDefaultSo3OrthoTol = 1e-3;

/**
 *  Rigid-body 3D pose SE(3) = (R, p) with extrinsic XYZ / intrinsic ZYX RPY utilities.
 */
struct SE3Pose {
  // 3x3 orthonormal rotation matrix in SO(3).
  Eigen::Matrix3d rot{Eigen::Matrix3d::Identity()};
  // 3D translation vector [x, y, z] in meters.
  Eigen::Vector3d pos{Eigen::Vector3d::Zero()};

  /**
   *  Return the identity SE(3) rigid transform.
   *  @return SE3Pose with identity rotation and zero translation.
   */
  static SE3Pose identity() noexcept { return SE3Pose{}; }

  /**
   *  Construct SE3Pose from URDF fixed-axis RPY angles (rad) and translation (m).
   *  @param  roll   Rotation around world X axis in radians.
   *  @param  pitch  Rotation around world Y axis in radians.
   *  @param  yaw    Rotation around world Z axis in radians.
   *  @param  xyz    Translation vector in meters.
   *  @return Constructed SE3Pose representing T = Trans(xyz) * Rz(yaw) * Ry(pitch) * Rx(roll).
   */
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

  /**
   *  Transform a 3D point from child/local coordinates into parent coordinates.
   *  @param  p  Point coordinates in local frame (m).
   *  @return Point coordinates R * p + pos in parent frame (m).
   */
  Eigen::Vector3d transform_point(const Eigen::Vector3d& p) const noexcept { return rot * p + pos; }

  /**
   *  Compose two SE(3) transforms sequentially (this * rhs).
   *  @param  rhs  Right-hand child transform relative to this frame.
   *  @return Combined SE(3) transform.
   */
  SE3Pose compose(const SE3Pose& rhs) const noexcept {
    SE3Pose out;
    out.rot = rot * rhs.rot;
    out.pos = rot * rhs.pos + pos;
    return out;
  }

  /**
   *  Compute the exact rigid inverse SE3Pose T^-1 = (R^T, -R^T * pos).
   *  @return Inverse rigid-body transform.
   */
  SE3Pose inverse() const noexcept {
    SE3Pose out;
    out.rot = rot.transpose();
    out.pos = -(out.rot * pos);
    return out;
  }

  /**
   *  Extract [roll, pitch, yaw] Euler angles (rad) with gimbal-lock guard near +-90 deg pitch.
   *  @return 3-vector (roll, pitch, yaw) in radians.
   */
  Eigen::Vector3d rpy() const noexcept {
    constexpr double kGimbalEps = 1e-12;
    const double pitch = std::atan2(-rot(2, 0), std::hypot(rot(0, 0), rot(1, 0)));
    double roll = 0.0;
    double yaw = 0.0;
    if (std::fabs(rot(2, 0)) < 1.0 - kGimbalEps) {
      roll = std::atan2(rot(2, 1), rot(2, 2));
      yaw = std::atan2(rot(1, 0), rot(0, 0));
    } else if (rot(2, 0) < 0.0) {
      roll = std::atan2(rot(0, 1), rot(1, 1));
    } else {
      roll = -std::atan2(rot(0, 1), rot(1, 1));
    }
    return Eigen::Vector3d(roll, pitch, yaw);
  }

  /**
   *  Convert rotation matrix to a normalized unit quaternion.
   *  @return Normalized Eigen::Quaterniond representing rot.
   */
  Eigen::Quaterniond quaternion() const noexcept {
    Eigen::Quaterniond q(rot);
    q.normalize();
    return q;
  }

  /**
   *  Validate finiteness, rotation orthogonality (||R^T R - I||), and det(R) = +1.
   *  @param  ortho_tol  Maximum Frobenius/determinant deviation allowed.
   *  @return True if SE(3) element is finite and lies on SO(3) within ortho_tol.
   */
  bool is_valid(const double ortho_tol = kDefaultSo3OrthoTol) const noexcept {
    if (!rot.allFinite() || !pos.allFinite()) {
      return false;
    }
    const Eigen::Matrix3d err = rot.transpose() * rot - Eigen::Matrix3d::Identity();
    return err.norm() <= ortho_tol && std::fabs(rot.determinant() - 1.0) <= ortho_tol;
  }
};

// Fixed 5-element vector storing arm joints 1..5 in deg or rad.
using JointArray5 = std::array<double, kNumArmJoints>;

// Default safe tucked initial arm configuration in kinematic degrees [j1..j5].
inline constexpr JointArray5 kDefaultInitKinDeg{90.0, 130.0, 0.0, 5.0, 90.0};
// Default open jaw servo command on wire (deg).
inline constexpr double kDefaultGripperOpenWireDeg = 30.0;
// Default mechanical maximum gripper opening aperture (m).
inline constexpr double kDefaultGripperMaxApertureM = 0.068;
// Default hardware move duration for 6-servo arm motions (ms).
inline constexpr int16_t kDefaultArmMoveTimeMs = 1500;
// Default hardware move duration for single-servo gripper motions (ms).
inline constexpr int16_t kDefaultGripperMoveTimeMs = 1200;

/**
 *  Round a floating-point angle symmetrically to the nearest signed 16-bit integer degree.
 *  @param  v  Continuous angle value.
 *  @return Nearest int16_t wire value.
 */
constexpr int16_t round_to_i16(const double v) noexcept {
  constexpr double kRoundHalf = 0.5;
  return (v >= 0.0) ? static_cast<int16_t>(v + kRoundHalf)
                    : static_cast<int16_t>(v - kRoundHalf);
}

/**
 *  Wrap an angle into [-pi, pi] radians.
 *  @param  rad  Input angle in radians.
 *  @return Equivalent angle wrapped into [-pi, pi].
 */
constexpr double wrap_angle_pi(double rad) noexcept {
  const double two_pi = 2.0 * kPi;
  while (rad > kPi) {
    rad -= two_pi;
  }
  while (rad < -kPi) {
    rad += two_pi;
  }
  return rad;
}

/**
 *  Wrap symmetric yaw modulo pi into [-pi/2, pi/2] because blocks and jaws are 180-deg symmetric.
 *  @param  rad  Input orientation angle in radians.
 *  @return Equivalent angle folded into [-pi/2, pi/2].
 */
constexpr double wrap_angle_half_pi(double rad) noexcept {
  constexpr double kHalfPi = 0.5 * kPi;
  rad = wrap_angle_pi(rad);
  if (rad > kHalfPi) {
    rad -= kPi;
  } else if (rad < -kHalfPi) {
    rad += kPi;
  }
  return rad;
}

/**
 *  Convert kinematic servo degrees [j1..j5] (90 deg = zero) into URDF joint angles (rad).
 *  @param  kin_deg  Arm joint angles in kinematic degrees.
 *  @return Joint angles in radians centered at URDF zero.
 */
constexpr JointArray5 kin_deg_to_urdf_rad(const JointArray5& kin_deg) noexcept {
  JointArray5 out{};
  for (std::size_t i = 0; i < kNumArmJoints; ++i) {
    out[i] = (kin_deg[i] - kUrdfZeroOffsetDeg) * kDegToRad;
  }
  return out;
}

/**
 *  Convert URDF joint angles (rad) into kinematic servo degrees [j1..j5] (90 deg = zero).
 *  @param  urdf_rad  Arm joint angles in radians.
 *  @return Arm joint angles in kinematic degrees.
 */
constexpr JointArray5 urdf_rad_to_kin_deg(const JointArray5& urdf_rad) noexcept {
  JointArray5 out{};
  for (std::size_t i = 0; i < kNumArmJoints; ++i) {
    out[i] = urdf_rad[i] * kRadToDeg + kUrdfZeroOffsetDeg;
  }
  return out;
}

// Stowed wire-frame joint targets matching kDefaultInitKinDeg (hardware servo 1 is mirrored).
inline constexpr std::array<int16_t, kNumWireServos> kDefaultInitWireDeg{
    round_to_i16(kHalfTurnDeg - kDefaultInitKinDeg[0]),
    round_to_i16(kDefaultInitKinDeg[1]),
    round_to_i16(kDefaultInitKinDeg[2]),
    round_to_i16(kDefaultInitKinDeg[3]),
    round_to_i16(kDefaultInitKinDeg[4]),
    round_to_i16(kDefaultGripperOpenWireDeg),
};

/**
 *  Hardware packet format published on /arm6_joints for coordinated 6-servo motion.
 */
struct ServoWireCommand {
  // Target wire angles (deg) for servos [1..6], where servo 1 is mirrored as (180 - j1_kin).
  std::array<int16_t, kNumWireServos> joints_deg{kDefaultInitWireDeg};
  // Execution duration sent to servo controller (ms).
  int16_t time_ms{kDefaultArmMoveTimeMs};
};

/**
 *  Hardware packet format published on /arm_joint for single-servo actuation.
 */
struct SingleServoWireCommand {
  // Hardware servo ID [1..6].
  uint8_t id{kGripperServoId};
  // Target wire angle (deg).
  int16_t joint_deg{round_to_i16(kDefaultGripperOpenWireDeg)};
  // Execution duration sent to servo controller (ms).
  int16_t time_ms{kDefaultGripperMoveTimeMs};
};

/**
 *  Estimated or measured parallel-jaw gripper state and aperture metrics.
 */
struct GripperFeedback {
  // Wire angle (deg) where larger values represent closed jaws.
  double wire_deg{kDefaultGripperOpenWireDeg};
  // Mapped URDF rlink1_Joint angle (rad) for RobotModel/TF visualization.
  double urdf_rad{0.0};
  // Normalized jaw closure fraction in [0.0 (open), 1.0 (closed)].
  double normalized_closure{0.0};
  // Estimated outer jaw opening aperture (m).
  double aperture_m{kDefaultGripperMaxApertureM};
  // True while feedforward slew duration for gripper motion has not yet elapsed.
  bool is_moving{false};
  // True when optical jaw occupancy verification detected a grasped object.
  bool object_detected_in_jaws{false};
};

/**
 *  Complete timestamped state snapshot of the M3 Pro arm, gripper, EE TCP, and camera optical pose.
 */
struct ArmConfigurationSnapshot {
  // Current arm joint angles in kinematic degrees [j1..j5].
  JointArray5 kin_deg{kDefaultInitKinDeg};
  // Current arm joint angles in URDF radians [j1..j5].
  JointArray5 urdf_rad{kin_deg_to_urdf_rad(kDefaultInitKinDeg)};
  // Estimated instantaneous joint angular velocities (deg/s).
  JointArray5 vel_deg_s{};
  // Last wire command dispatched or observed on the serial bridge.
  ServoWireCommand last_wire{};
  // Current gripper feedback state and jaw aperture.
  GripperFeedback gripper{};
  // Forward-kinematic pose of Gripping_tcp in base_link frame.
  SE3Pose ee_pose_base{};
  // Forward-kinematic pose of camera_color_optical_frame in base_link frame.
  SE3Pose cam_optical_pose_base{};
  // World position of the midpoint between jaws in base_link frame (m).
  Eigen::Vector3d jaw_center_base{Eigen::Vector3d::Zero()};
  // Unit vector aligned with jaw closing direction in base_link frame.
  Eigen::Vector3d jaw_axis_base{Eigen::Vector3d::UnitY()};
  // True while either the arm or gripper is actively slewing.
  bool is_moving{false};
  // True once direct MCU servo readback has synchronized initial angles.
  bool has_hardware_readback{false};
  // Monotonic snapshot timestamp (ns).
  uint64_t stamp_ns{0};
};

/**
 *  Encode kinematic arm degrees and gripper wire angle into hardware wire format (mirrors j1).
 *  @param  kin_deg      Kinematic arm joint angles [j1..j5] (deg).
 *  @param  gripper_deg  Target gripper servo angle on wire (deg).
 *  @param  time_ms      Hardware interpolation duration (ms).
 *  @return Wire-ready ServoWireCommand packet.
 */
constexpr ServoWireCommand kin_to_wire(
    const JointArray5& kin_deg, const double gripper_deg, const int16_t time_ms) noexcept {
  ServoWireCommand cmd;
  // Hardware wire convention mirrors base servo 1 relative to 180 deg.
  cmd.joints_deg[0] = round_to_i16(kHalfTurnDeg - kin_deg[0]);
  for (std::size_t i = 1; i < kNumArmJoints; ++i) {
    cmd.joints_deg[i] = round_to_i16(kin_deg[i]);
  }
  cmd.joints_deg[kGripperWireIndex] = round_to_i16(gripper_deg);
  cmd.time_ms = time_ms;
  return cmd;
}

/**
 *  Decode hardware wire servo angles back into kinematic joint degrees [j1..j5].
 *  @param  wire  Received wire packet from /arm6_joints.
 *  @return Arm joint angles in kinematic degrees (un-mirroring j1).
 */
constexpr JointArray5 wire_to_kin_deg(const ServoWireCommand& wire) noexcept {
  JointArray5 out{};
  out[0] = kHalfTurnDeg - static_cast<double>(wire.joints_deg[0]);
  for (std::size_t i = 1; i < kNumArmJoints; ++i) {
    out[i] = static_cast<double>(wire.joints_deg[i]);
  }
  return out;
}

}  // namespace m3pro::core

#endif  // M3PRO_CORE_TYPES_HPP_
