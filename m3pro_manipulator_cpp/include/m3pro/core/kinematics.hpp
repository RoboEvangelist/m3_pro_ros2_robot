#ifndef M3PRO_CORE_KINEMATICS_HPP_
#define M3PRO_CORE_KINEMATICS_HPP_

#include <Eigen/Core>
#include <array>
#include <string>
#include <string_view>

#include "m3pro/core/calibration.hpp"
#include "m3pro/core/types.hpp"

namespace m3pro::core {

/**
 *  Cached revolute joint and fixed tip-frame kinematics for a single URDF arm segment.
 */
struct SegmentTransform {
  // True when this segment articulates via a revolute joint around joint_axis.
  bool is_revolute{false};
  // Joint rotation pivot offset relative to parent link origin (m).
  Eigen::Vector3d joint_origin{Eigen::Vector3d::Zero()};
  // Unit joint rotation axis expressed in local joint frame.
  Eigen::Vector3d joint_axis{Eigen::Vector3d::UnitZ()};
  // Rigid link transform from joint output frame to child link tip frame.
  SE3Pose frame_to_tip{};
  // Lower URDF revolute joint bound (rad).
  double lower_rad{-kPi * 0.5};
  // Upper URDF revolute joint bound (rad).
  double upper_rad{kPi * 0.5};
};

/**
 *  Complete forward-kinematic output in base_link frame for joints, TCP, jaws, and camera.
 */
struct ArmFkResult {
  // Rigid transforms of distal arm links 1..5 in base_link frame.
  std::array<SE3Pose, kNumArmJoints> link_poses_base{};
  // Grasp tool center point (Gripping_tcp) pose in base_link frame.
  SE3Pose gripping_base{};
  // Eye-in-hand camera_color_optical_frame pose in base_link frame.
  SE3Pose cam_optical_base{};
  // Physical DaBai DCW2 camera enclosure origin pose in base_link frame.
  SE3Pose dcw2_link_base{};
  // World position of the right jaw finger pivot (rlink1) in base_link (m).
  Eigen::Vector3d rlink1_base{Eigen::Vector3d::Zero()};
  // World position of the left jaw finger pivot (llink1) in base_link (m).
  Eigen::Vector3d llink1_base{Eigen::Vector3d::Zero()};
  // Midpoint between left and right jaw finger pivots in base_link (m).
  Eigen::Vector3d jaw_center_base{Eigen::Vector3d::Zero()};
  // Unit vector pointing across the parallel jaws (rlink1 -> llink1) in base_link.
  Eigen::Vector3d jaw_axis_base{Eigen::Vector3d::UnitY()};
};

/**
 *  Zero-allocation forward kinematics, gripper stroke mapping, and eye-in-hand transform engine.
 */
class M3ProKinematics {
 public:
  // Number of coupled mimic joints driven by rlink1_Joint in M3Pro.urdf.
  static constexpr std::size_t kNumGripperMimicJoints = 5;
  // Ordered URDF joint names matching M3Pro.urdf verbatim (note upstream "arm4_Joiint" spelling).
  static constexpr std::array<std::string_view, kNumUrdfJoints> kUrdfNonFixedJointNames{
      "arm1_Joint",  "arm2_Joint",  "arm3_Joint",  "arm4_Joiint", "arm5_Joint",
      "rlink1_Joint", "rlink2_Joint", "llink1_Joint", "llink2_Joint", "rlink3_Joint",
      "llink3_Joint", "Camera_Joint", "lwheel1_Joint", "lwheel2_Joint", "rwheel1_Joint",
      "rwheel2_Joint",
  };

  // Mimic multipliers mapping rlink1_Joint angle (rad) to rlink2, llink1, llink2, rlink3, llink3.
  static constexpr std::array<double, kNumGripperMimicJoints> kGripperMimicMult{
      1.0, 1.0, -1.0, -1.0, 1.0};

  /** Construct an uninitialized kinematics solver until init_from_urdf() succeeds. */
  M3ProKinematics() = default;

  /**
   *  Parse URDF chain and compose rigid wrist-to-camera hand-eye extrinsics (startup only).
   *  @param  urdf_path  Filesystem path to M3Pro.urdf.
   *  @param  calib      Validated CalibrationConfig supplying hand-eye & gripper calibration.
   *  @return Status::success() when URDF tree parses cleanly, or FileNotFound/ParseError.
   */
  Status init_from_urdf(const std::string& urdf_path, const CalibrationConfig& calib);

  /// Accessors for initialization flag, calibration bundle, and extracted link geometry (m).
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

  /**
   *  Map hardware wire gripper angle (deg) to normalized closure, aperture (m), and URDF angle.
   *  @param  wire_deg        Current gripper wire angle (deg).
   *  @param  is_moving       True if gripper motion is in progress.
   *  @param  object_in_jaws  True if jaw verification detected an enclosed object.
   *  @return Populated GripperFeedback structure.
   */
  GripperFeedback gripper_deg_to_feedback(
      const double wire_deg, const bool is_moving, const bool object_in_jaws) const noexcept;

  /**
   *  Map measured object width (m) onto the wire angle (deg) where jaws first touch the object.
   *  @param  width_m  Effective object span across jaws in meters.
   *  @return Estimated surface-contact servo wire angle in degrees.
   */
  double width_to_contact_deg(const double width_m) const noexcept;

  /**
   *  Map measured object width (m) minus squeeze_margin_m to an adaptive preload close angle (deg).
   *  @param  width_m  Effective object span across jaws in meters.
   *  @return Clamped target close servo wire angle in degrees.
   */
  double width_to_gripper_close_deg(const double width_m) const noexcept;

  /**
   *  Populate the full URDF joint array for sensor_msgs/JointState visualization.
   *  @param  urdf_rad    Arm joints 1..5 in URDF radians.
   *  @param  rlink1_rad  Master right gripper link angle in URDF radians.
   *  @param  out         Output kNumUrdfJoints-element joint position array ordered like kUrdfNonFixedJointNames.
   */
  static void fill_all_urdf_joint_positions(
      const JointArray5& urdf_rad,
      const double rlink1_rad,
      std::array<double, kNumUrdfJoints>& out) noexcept;

  /**
   *  Compute exact closed-chain FK for all 5 arm links, Gripping_tcp, DCW2, and jaw pivots.
   *  @param  urdf_rad  Input arm joint angles [q1..q5] in URDF radians.
   *  @param  out       Populated ArmFkResult in base_link frame.
   *  @return True if initialized and finite FK succeeded, false otherwise.
   */
  bool forward_kinematics(const JointArray5& urdf_rad, ArmFkResult& out) const noexcept;

  /**
   *  Project a 3D point from camera_color_optical_frame into calibrated base_link coordinates.
   *  @param  p_cam_optical          Point coordinates [x, y, z] in camera optical frame (m).
   *  @param  cam_optical_pose_base  Camera optical SE3Pose in base_link at capture instant.
   *  @return Calibrated point [x, y, z] in base_link frame (m).
   */
  Eigen::Vector3d camera_optical_to_base(
      const Eigen::Vector3d& p_cam_optical,
      const SE3Pose& cam_optical_pose_base) const noexcept;

 private:
  /** Compute 3x3 SO(3) rotation matrix around unit_axis via Rodrigues' formula. */
  static Eigen::Matrix3d rodrigues(
      const Eigen::Vector3d& unit_axis, const double angle_rad) noexcept;

  /** Evaluate single kinematic segment transform Trans/Rot(q_rad) * frame_to_tip. */
  static SE3Pose eval_segment(const SegmentTransform& seg, const double q_rad) noexcept;

  // Initialization status and cached calibration parameters.
  bool initialized_{false};
  CalibrationConfig calib_{CalibrationConfig::defaults()};

  // Extracted URDF arm chain segments [1..5] and rigid wrist/sensor tip transforms.
  std::array<SegmentTransform, kNumArmJoints> arm_segments_{};
  SE3Pose t_arm5_gripping_{};
  SE3Pose t_arm4_dcw2_{};
  // Rigidly mounted on arm4 (upstream of wrist roll j5), so camera pose is invariant to j5.
  SE3Pose t_arm4_cam_optical_{};
  // Local jaw finger pivot coordinates relative to arm5_Link (m), overwritten from URDF.
  Eigen::Vector3d p_arm5_rlink1_{Eigen::Vector3d(-0.0047503, -0.012625, 0.029275)};
  Eigen::Vector3d p_arm5_llink1_{Eigen::Vector3d(-0.0044997, 0.012375, 0.029275)};

  // Planar 3R analytical seed dimensions extracted from URDF during init_from_urdf() (m).
  Eigen::Vector3d arm1_origin_base_{Eigen::Vector3d(0.033617, 0.0, 0.185)};
  double shoulder_r_offset_{0.0};
  double shoulder_z_{0.218};
  double l2_{0.08285};
  double l3_{0.08285};
  double l4_tcp_{0.16805};
};

}  // namespace m3pro::core

#endif  // M3PRO_CORE_KINEMATICS_HPP_
