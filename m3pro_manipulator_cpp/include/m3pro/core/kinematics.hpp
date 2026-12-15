#ifndef M3PRO_CORE_KINEMATICS_HPP_
#define M3PRO_CORE_KINEMATICS_HPP_

#include <Eigen/Core>
#include <array>
#include <string>
#include <string_view>

#include "m3pro/core/calibration.hpp"
#include "m3pro/core/types.hpp"

namespace m3pro::core {

struct SegmentTransform {
  bool is_revolute{false};
  Eigen::Vector3d joint_origin{Eigen::Vector3d::Zero()};
  Eigen::Vector3d joint_axis{Eigen::Vector3d::UnitZ()};
  SE3Pose frame_to_tip{};
  double lower_rad{-kPi * 0.5};
  double upper_rad{kPi * 0.5};
};

struct ArmFkResult {
  std::array<SE3Pose, kNumArmJoints> link_poses_base{};
  SE3Pose gripping_base{};
  SE3Pose cam_optical_base{};
  SE3Pose dcw2_link_base{};
  Eigen::Vector3d rlink1_base{Eigen::Vector3d::Zero()};
  Eigen::Vector3d llink1_base{Eigen::Vector3d::Zero()};
  Eigen::Vector3d jaw_center_base{Eigen::Vector3d::Zero()};
  Eigen::Vector3d jaw_axis_base{Eigen::Vector3d::UnitY()};
};

class M3ProKinematics {
 public:
  static constexpr std::size_t kNumGripperMimicJoints = 5;
  // Matches M3Pro.urdf joint names verbatim (note upstream "arm4_Joiint" double-i typo).
  static constexpr std::array<std::string_view, kNumUrdfJoints> kUrdfNonFixedJointNames{
      "arm1_Joint",  "arm2_Joint",  "arm3_Joint",  "arm4_Joiint", "arm5_Joint",
      "rlink1_Joint", "rlink2_Joint", "llink1_Joint", "llink2_Joint", "rlink3_Joint",
      "llink3_Joint", "Camera_Joint", "lwheel1_Joint", "lwheel2_Joint", "rwheel1_Joint",
      "rwheel2_Joint",
  };

  // URDF mimic multipliers mapping rlink1_Joint to rlink2, llink1, llink2, rlink3, llink3.
  static constexpr std::array<double, kNumGripperMimicJoints> kGripperMimicMult{
      1.0, 1.0, -1.0, -1.0, 1.0};

  M3ProKinematics() = default;

  // Startup initialization: parses URDF once via kdl_parser (not hotpath).
  Status init_from_urdf(const std::string& urdf_path, const CalibrationConfig& calib);

  bool initialized() const noexcept { return initialized_; }
  const CalibrationConfig& calibration() const noexcept { return calib_; }
  const SE3Pose& arm4_to_cam_optical() const noexcept { return t_arm4_cam_optical_; }
  const std::array<SegmentTransform, kNumArmJoints>& arm_segments() const noexcept {
    return arm_segments_;
  }
  const Eigen::Vector3d& arm1_origin_base() const noexcept { return arm1_origin_base_; }
  double shoulder_r_offset() const noexcept { return shoulder_r_offset_; }
  double shoulder_z() const noexcept { return shoulder_z_; }
  double l2() const noexcept { return l2_; }
  double l3() const noexcept { return l3_; }
  double l4_tcp() const noexcept { return l4_tcp_; }

  GripperFeedback gripper_deg_to_feedback(
      const double wire_deg, const bool is_moving, const bool object_in_jaws) const noexcept;
  double width_to_contact_deg(const double width_m) const noexcept;
  double width_to_gripper_close_deg(const double width_m) const noexcept;

  static void fill_all_urdf_joint_positions(
      const JointArray5& urdf_rad,
      const double rlink1_rad,
      std::array<double, kNumUrdfJoints>& out) noexcept;

  bool forward_kinematics(const JointArray5& urdf_rad, ArmFkResult& out) const noexcept;

  Eigen::Vector3d camera_optical_to_base(
      const Eigen::Vector3d& p_cam_optical,
      const SE3Pose& cam_optical_pose_base) const noexcept;

 private:
  static Eigen::Matrix3d rodrigues(
      const Eigen::Vector3d& unit_axis, const double angle_rad) noexcept;
  static SE3Pose eval_segment(const SegmentTransform& seg, const double q_rad) noexcept;

  bool initialized_{false};
  CalibrationConfig calib_{CalibrationConfig::defaults()};

  std::array<SegmentTransform, kNumArmJoints> arm_segments_{};
  SE3Pose t_arm5_gripping_{};
  SE3Pose t_arm4_dcw2_{};
  SE3Pose t_arm4_cam_optical_{};
  // Fallback M3Pro.urdf link geometry overwritten during startup by init_from_urdf().
  Eigen::Vector3d p_arm5_rlink1_{Eigen::Vector3d(-0.0047503, -0.012625, 0.029275)};
  Eigen::Vector3d p_arm5_llink1_{Eigen::Vector3d(-0.0044997, 0.012375, 0.029275)};

  Eigen::Vector3d arm1_origin_base_{Eigen::Vector3d(0.033617, 0.0, 0.185)};
  double shoulder_r_offset_{0.0};
  double shoulder_z_{0.218};
  double l2_{0.08285};
  double l3_{0.08285};
  double l4_tcp_{0.16805};
};

}  // namespace m3pro::core

#endif  // M3PRO_CORE_KINEMATICS_HPP_
