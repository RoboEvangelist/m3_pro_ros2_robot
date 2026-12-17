#ifndef M3PRO_CORE_CALIBRATION_HPP_
#define M3PRO_CORE_CALIBRATION_HPP_

#include <Eigen/Core>
#include <array>
#include <cstdint>

#include "m3pro/core/fixed_containers.hpp"
#include "m3pro/core/perception_types.hpp"
#include "m3pro/core/types.hpp"

namespace m3pro::core {

inline constexpr std::size_t kCartesianAxes = 3;
// Red hue wraps across 0/179 in OpenCV HSV, requiring up to two disjoint bands per color.
inline constexpr std::size_t kMaxColorSubBands = 2;

struct ColorBandTable {
  std::array<FixedVec<HsvBand, kMaxColorSubBands>, static_cast<std::size_t>(ColorId::kCount)>
      bands{};

  static constexpr ColorBandTable defaults() noexcept {
    ColorBandTable table;
    table.bands[static_cast<std::size_t>(ColorId::kGreen)].try_push(
        HsvBand{40, 50, 40, 100, kUint8Max, kUint8Max});
    table.bands[static_cast<std::size_t>(ColorId::kYellow)].try_push(
        HsvBand{20, 80, 80, 34, kUint8Max, kUint8Max});
    table.bands[static_cast<std::size_t>(ColorId::kRed)].try_push(
        HsvBand{0, 90, 60, 10, kUint8Max, kUint8Max});
    table.bands[static_cast<std::size_t>(ColorId::kRed)].try_push(
        HsvBand{170, 90, 60, kOpenCvHueMax, kUint8Max, kUint8Max});
    table.bands[static_cast<std::size_t>(ColorId::kBlue)].try_push(
        HsvBand{100, 90, 40, 130, kUint8Max, kUint8Max});
    table.bands[static_cast<std::size_t>(ColorId::kOrange)].try_push(
        HsvBand{10, 100, 90, 20, kUint8Max, kUint8Max});
    return table;
  }
};

struct Aabb3D {
  std::array<double, kCartesianAxes> min_pt{};
  std::array<double, kCartesianAxes> max_pt{};

  constexpr bool valid() const noexcept {
    for (std::size_t i = 0; i < kCartesianAxes; ++i) {
      if (!(min_pt[i] < max_pt[i])) {
        return false;
      }
    }
    return true;
  }
};

// Keepout AABBs and floor heights derived from M3Pro.urdf so arm links/camera avoid self-hits.
struct SafetyEnvelopeParams {
  Aabb3D rear_screen_guard{{-0.175, -0.105, 0.175}, {-0.062, 0.105, 0.380}};
  Aabb3D chassis_lower_wheels_guard{{-0.155, -0.130, 0.000}, {0.118, 0.130, 0.088}};
  Aabb3D chassis_mid_camera_guard{{-0.150, -0.114, 0.088}, {0.102, 0.114, 0.130}};
  Aabb3D chassis_upper_deck_guard{{-0.155, -0.095, 0.130}, {0.074, 0.095, 0.185}};
  Aabb3D front_right_lidar_guard{{0.078, -0.118, 0.095}, {0.134, -0.062, 0.158}};
  Aabb3D rear_left_lidar_guard{{-0.146, 0.062, 0.095}, {-0.086, 0.118, 0.158}};

  double floor_link_min_z_m{0.045};
  double floor_dcw2_min_z_m{0.048};
  double floor_wrist5_min_z_m{0.040};
  double floor_gripper_body_min_z_m{0.025};
  double floor_gripper_tcp_min_z_m{0.012};

  double link_sphere_radius_m{0.020};
  double wrist4_sphere_radius_m{0.022};
  double dcw2_sphere_radius_m{0.036};
  double wrist5_sphere_radius_m{0.024};
  int trajectory_interp_steps{10};

  static constexpr SafetyEnvelopeParams defaults() noexcept { return SafetyEnvelopeParams{}; }
};

struct ArmCalibrationParams {
  JointArray5 init_kin_deg{kDefaultInitKinDeg};
  JointArray5 approach_observe_kin_deg{90.0, 120.0, 0.0, 0.0, 90.0};
  bool use_approach_observe_posture{true};
  double approach_observe_max_x_m{0.34};
  JointArray5 lift_kin_deg{90.0, 135.0, 15.0, 20.0, 90.0};
  JointArray5 kin_min_deg{};
  JointArray5 kin_max_deg{kHalfTurnDeg, kHalfTurnDeg, kHalfTurnDeg, kHalfTurnDeg, kHalfTurnDeg};
  double max_slew_deg_per_sec{90.0};
  // Hardware servo center PWM pulses from calibrated offset_value.yaml (read-only ref).
  std::array<int16_t, kNumWireServos> servo_mid_pulses{2000, 2000, 2000, 2000, 1486, 3100};
  int16_t move_time_ms{1800};
  int16_t gripper_time_ms{kDefaultGripperMoveTimeMs};
  int64_t settle_margin_ms{250};
};

struct GripperCalibrationParams {
  double open_deg{kDefaultGripperOpenWireDeg};
  double close_deg{122.0};
  double min_deg{kDefaultGripperOpenWireDeg};
  double max_deg{kHalfTurnDeg};
  double min_close_deg{114.0};
  double max_close_deg{155.0};
  double max_aperture_m{kDefaultGripperMaxApertureM};
  double max_graspable_width_m{0.060};
  double min_graspable_width_m{0.005};
  // Target slightly narrower than measured block width to ensure firm jaw compliance grip.
  double squeeze_margin_m{0.006};
  double urdf_rlink1_open_rad{0.0};
  double urdf_rlink1_close_rad{-0.95};
  // DaBai DCW2 minimum stereo baseline range is ~0.06-0.20 m; depth in jaws may drop out.
  bool verify_enabled{false};
  double verify_min_depth_m{0.07};
  double verify_max_depth_m{0.20};
  double verify_min_valid_ratio{0.15};
  double verify_jaw_radius_m{0.038};
  uint32_t verify_min_points{6};
};

struct WorkspaceParams {
  double min_reach_r_m{0.13};
  double max_reach_r_m{0.252};
  double sweet_spot_x_m{0.200};
  double sweet_spot_y_tol_m{0.035};
  double min_grasp_z_m{0.012};
  double max_grasp_z_m{0.28};
  double min_link_z_m{0.045};
  double pregrasp_z_offset_m{0.055};
  double grasp_x_offset_m{0.0};
  double grasp_y_offset_m{0.0};
  double grasp_z_offset_m{0.0};
};

struct BaseApproachParams {
  double kp_x{0.45};
  double kp_y{0.45};
  double kp_yaw{0.70};
  double max_vx_mps{0.12};
  double max_vy_mps{0.10};
  double max_wz_rps{0.35};
  double max_accel_linear_mps2{0.25};
  double max_accel_angular_rps2{0.80};
  double x_tol_m{0.018};
  double y_tol_m{0.022};
  double yaw_tol_rad{0.12};
  int64_t target_lost_timeout_ms{1500};
  int64_t approach_timeout_ms{20000};
};

struct DetectorParams {
  FixedString<32> backend{"hsv"};
  uint32_t min_area_px{600};
  uint32_t conf_area_px{3000};
  // Below this XY major/minor ratio (or length/height ratio for tall upright objects),
  // align wrist radially so parallel jaws grasp left-and-right rather than front-and-back.
  double isotropic_aspect_ratio_max{1.65};
  double upright_len_to_height_max{1.25};
  ColorBandTable color_bands{ColorBandTable::defaults()};
};

struct CompliantGripperParams {
  bool enabled{true};
  bool require_fresh_telemetry{false};
  // Degrees outside geometric object surface where fast pre-close switches to slow stepping.
  double pre_contact_clearance_deg{6.0};
  // Virtual-spring compliance cap: max squeeze degrees past surface contact (F_max / k_jaw).
  double max_compliance_squeeze_deg{22.0};
  double nominal_step_deg{3.0};
  double min_step_deg{1.0};
  // Elastic relief degrees backed off upon reaching target grip current or hard stall.
  double hold_relief_deg{1.5};
  double stall_backoff_deg{3.0};
  int64_t pre_close_time_ms{400};
  int64_t step_period_ms{160};
  int64_t step_settle_ms{150};
  // Target steady-state servo load current (A) where closing stops (object gripped).
  double target_grip_current_a{0.085};
  // Hard stall over-current threshold (A) triggering immediate stall_backoff_deg relief.
  double max_stall_current_a{0.30};
  // Effective 3S battery + harness DC resistance (Ohm) converting compensated sag to Amps.
  double rail_internal_resistance_ohm{0.14};
  double load_ema_alpha{0.45};
  uint32_t contact_confirm_samples{2};
  int64_t telemetry_stale_ms{600};
  // Indirect shared-rail current/lag limits protecting arm servos & lifted targets (ASSUMPTION / TO VERIFY).
  double max_lift_current_a{0.34};
  double max_lift_tracking_err_deg{18.0};
  double max_hold_tug_current_a{0.32};
};

struct SupervisorParams {
  uint32_t required_consistent_samples{3};
  double sample_spread_tol_m{0.025};
  int64_t settle_hold_ms{400};
  int64_t arm_step_timeout_ms{6000};
  int max_approach_retries{2};
  int max_grasp_angle_retries{1};
  int64_t min_arm_motion_observe_ms{100};
  bool auto_place_after_lift{false};
  int64_t place_hold_ms{800};
  Eigen::Vector3d place_target_base_m{0.210, -0.075, 0.028};
  int64_t max_elevated_hold_ms{15000};
  int64_t abandoned_cooldown_ms{15000};
  double abandoned_cooldown_radius_m{0.060};
};

// Floor-plane removal and 3D Euclidean cluster segmentation parameters in base_link.
struct PointCloudParams {
  FixedString<32> backend{"grid_euclidean"};
  bool enabled{true};
  uint32_t sample_stride{2};
  uint32_t min_cluster_points{12};
  double grid_cell_size_m{0.012};
  double cluster_radius_m{0.028};
  double min_x_base_m{0.10};
  double max_x_base_m{0.86};
  double max_abs_y_base_m{0.38};
  double min_object_height_m{0.020};
  double max_object_height_m{0.160};
  double max_cluster_extent_m{0.220};
  double bbox_margin_px{18.0};
  double track_jump_gate_m{0.18};
  bool human_guard_enabled{false};
  double workspace_border_margin_m{0.025};
  double skin_veto_ratio_max{0.45};
  double max_close_target_drift_m{0.028};
};

struct CalibrationConfig {
  // Hand-eye cartesian residual offset in arm base_link from offset_value.yaml calibration.
  Eigen::Vector3d cartesian_offset_base{0.0015198645076754946, 0.012559921068597654,
                                        -0.007798918843360335};
  // Extrinsic transform from end-effector frame to wrist camera optical frame.
  SE3Pose end_to_cam_optical{};
  // DaBai DCW2 RGB-to-depth baseline offset when depth is not aligned to color.
  Eigen::Vector3d color_to_depth_translation_m{0.0121417, 0.0000073, 0.0016732};
  double min_depth_m{0.08};
  double max_depth_m{2.50};
  double floor_z_m{0.00};
  double floor_margin_m{0.008};
  ArmCalibrationParams arm{};
  GripperCalibrationParams gripper{};
  WorkspaceParams workspace{};
  SafetyEnvelopeParams safety{SafetyEnvelopeParams::defaults()};
  BaseApproachParams base_approach{};
  DetectorParams detector{};
  PointCloudParams pointcloud{};
  CompliantGripperParams compliant_gripper{};
  SupervisorParams supervisor{};

  static CalibrationConfig defaults() noexcept;
  Status validate() const noexcept;
};

}  // namespace m3pro::core

#endif  // M3PRO_CORE_CALIBRATION_HPP_
