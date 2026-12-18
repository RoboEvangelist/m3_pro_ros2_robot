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

/** Lookup table mapping ColorId enums to disjoint OpenCV HSV threshold sub-bands. */
struct ColorBandTable {
  // Per-color list of HSV intervals (up to kMaxColorSubBands, e.g., red wraparound).
  std::array<FixedVec<HsvBand, kMaxColorSubBands>, static_cast<std::size_t>(ColorId::kCount)>
      bands{};

  /** Build default OpenCV HSV intervals calibrated for standard toy block colors. */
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

/** Axis-aligned 3D bounding box expressed in base_link frame (m). */
struct Aabb3D {
  // Minimum [x, y, z] corner (m) and maximum [x, y, z] corner (m).
  std::array<double, kCartesianAxes> min_pt{};
  std::array<double, kCartesianAxes> max_pt{};

  /** Return true when min_pt < max_pt on all three Cartesian axes. */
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
  // Self-collision keep-out boxes in base_link (m) for rear display, chassis, and LiDARs.
  Aabb3D rear_screen_guard{{-0.175, -0.105, 0.175}, {-0.062, 0.105, 0.380}};
  Aabb3D chassis_lower_wheels_guard{{-0.155, -0.130, 0.000}, {0.118, 0.130, 0.088}};
  Aabb3D chassis_mid_camera_guard{{-0.150, -0.114, 0.088}, {0.102, 0.114, 0.130}};
  Aabb3D chassis_upper_deck_guard{{-0.155, -0.095, 0.130}, {0.074, 0.095, 0.185}};
  Aabb3D front_right_lidar_guard{{0.078, -0.118, 0.095}, {0.134, -0.062, 0.158}};
  Aabb3D rear_left_lidar_guard{{-0.146, 0.062, 0.095}, {-0.086, 0.118, 0.158}};

  // Minimum permitted Z clearance above floor plane for links, camera, wrist, and TCP (m).
  double floor_link_min_z_m{0.045};
  double floor_dcw2_min_z_m{0.048};
  double floor_wrist5_min_z_m{0.040};
  double floor_gripper_body_min_z_m{0.025};
  double floor_gripper_tcp_min_z_m{0.012};

  // Bounding sphere radii (m) and swept trajectory interpolation subdivisions.
  double link_sphere_radius_m{0.020};
  double wrist4_sphere_radius_m{0.022};
  double dcw2_sphere_radius_m{0.036};
  double wrist5_sphere_radius_m{0.024};
  int trajectory_interp_steps{10};

  /** Return default URDF-derived safety envelope bounds. */
  static constexpr SafetyEnvelopeParams defaults() noexcept { return SafetyEnvelopeParams{}; }
};

/** 5-DOF arm joint reference postures, servo PWM centers, slew rate, and wire timing (deg, ms). */
struct ArmCalibrationParams {
  // Home observation posture, steeper close-range observation posture, and lifted carry pose (deg).
  JointArray5 init_kin_deg{kDefaultInitKinDeg};
  JointArray5 approach_observe_kin_deg{90.0, 120.0, 0.0, 0.0, 90.0};
  bool use_approach_observe_posture{true};
  double approach_observe_max_x_m{0.34};
  JointArray5 lift_kin_deg{90.0, 135.0, 15.0, 20.0, 90.0};
  // Mechanical lower/upper kinematic angle bounds (deg) and max slew rate (deg/s).
  JointArray5 kin_min_deg{};
  JointArray5 kin_max_deg{kHalfTurnDeg, kHalfTurnDeg, kHalfTurnDeg, kHalfTurnDeg, kHalfTurnDeg};
  double max_slew_deg_per_sec{90.0};
  // Hardware servo center PWM pulses from calibrated offset_value.yaml (read-only ref).
  std::array<int16_t, kNumWireServos> servo_mid_pulses{2000, 2000, 2000, 2000, 1486, 3100};
  // Default motion duration for arm (ms), gripper (ms), and settle guard margin (ms).
  int16_t move_time_ms{1800};
  int16_t gripper_time_ms{kDefaultGripperMoveTimeMs};
  int64_t settle_margin_ms{250};
};

/** Parallel-jaw gripper stroke calibration, aperture bounds, and post-lift depth verification. */
struct GripperCalibrationParams {
  // Open/nominal close wire angles (deg), mechanical bounds (deg), and adaptive close span (deg).
  double open_deg{kDefaultGripperOpenWireDeg};
  double close_deg{122.0};
  double min_deg{kDefaultGripperOpenWireDeg};
  double max_deg{kHalfTurnDeg};
  double min_close_deg{114.0};
  double max_close_deg{155.0};
  // Max jaw aperture (m) and graspable width acceptance interval (m).
  double max_aperture_m{kDefaultGripperMaxApertureM};
  double max_graspable_width_m{0.060};
  double min_graspable_width_m{0.005};
  // Target slightly narrower than measured block width to ensure firm jaw compliance grip.
  double squeeze_margin_m{0.006};
  // URDF rlink1_Joint angle (rad) at open and closed limits for visualization.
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

/** Reachable grasp annulus, standoff geometry, and Cartesian offsets in base_link frame (m). */
struct WorkspaceParams {
  double min_reach_r_m{0.13};             // Min radial distance from shoulder axis (m).
  double max_reach_r_m{0.252};            // Max radial distance from shoulder axis (m).
  double sweet_spot_x_m{0.200};           // Nominal forward approach standoff X in base_link (m).
  double sweet_spot_y_tol_m{0.035};       // Lateral Y alignment window at standoff (m).
  double min_grasp_z_m{0.012};            // Minimum graspable TCP Z height (m).
  double max_grasp_z_m{0.28};             // Maximum graspable TCP Z height (m).
  double min_link_z_m{0.045};             // Structural link minimum floor height (m).
  double pregrasp_z_offset_m{0.055};      // Vertical hover offset above grasp pose (m).
  double grasp_x_offset_m{0.0};           // Tunable Cartesian grasp X bias (m).
  double grasp_y_offset_m{0.0};           // Tunable Cartesian grasp Y bias (m).
  double grasp_z_offset_m{0.0};           // Tunable Cartesian grasp Z bias (m).
};

/** Proportional mobile-base visual-servo approach gains, slew limits, and tolerances. */
struct BaseApproachParams {
  double kp_x{0.45};                      // Forward X proportional gain (1/s).
  double kp_y{0.45};                      // Lateral Y proportional gain (1/s).
  double kp_yaw{0.70};                    // Heading yaw proportional gain (1/s).
  double max_vx_mps{0.12};                // Max forward linear speed (m/s).
  double max_vy_mps{0.10};                // Max lateral strafe speed (m/s).
  double max_wz_rps{0.35};                // Max yaw rate (rad/s).
  double max_accel_linear_mps2{0.25};     // Linear cmd_vel slew acceleration limit (m/s^2).
  double max_accel_angular_rps2{0.80};    // Angular cmd_vel slew acceleration limit (rad/s^2).
  double x_tol_m{0.018};                  // Terminal X error band at sweet_spot_x_m (m).
  double y_tol_m{0.022};                  // Terminal Y alignment deadband (m).
  double yaw_tol_rad{0.12};               // Heading bearing deadband (rad).
  int64_t target_lost_timeout_ms{1500};   // Target dropout abort threshold during approach (ms).
  int64_t approach_timeout_ms{20000};     // Total base approach timeout budget (ms).
};

/** 2D detector backend selection, blob filtering thresholds, and radial grasp heuristics. */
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

/** Admittance + virtual-spring compliant gripper parameters driven by rail sag or current. */
struct CompliantGripperParams {
  bool enabled{true};                     // Enable closed-loop incremental squeeze when true.
  bool require_fresh_telemetry{false};    // Reject close completion if telemetry goes stale.
  // Degrees outside geometric object surface where fast pre-close switches to slow stepping.
  double pre_contact_clearance_deg{6.0};
  // Virtual-spring compliance cap: max squeeze degrees past surface contact (F_max / k_jaw).
  double max_compliance_squeeze_deg{22.0};
  double nominal_step_deg{3.0};           // Nominal squeeze increment per control step (deg).
  double min_step_deg{1.0};               // Admittance-reduced minimum step near load target (deg).
  // Elastic relief degrees backed off upon reaching target grip current or hard stall.
  double hold_relief_deg{1.5};
  double stall_backoff_deg{3.0};
  int64_t pre_close_time_ms{400};         // Duration of fast pre-contact closing move (ms).
  int64_t step_period_ms{160};            // Interval between incremental closing steps (ms).
  int64_t step_settle_ms{150};            // Relief/hold dwell time before lifting (ms).
  // Target steady-state servo load current (A) where closing stops (object gripped).
  double target_grip_current_a{0.085};
  // Hard stall over-current threshold (A) triggering immediate stall_backoff_deg relief.
  double max_stall_current_a{0.30};
  // Effective 3S battery + harness DC resistance (Ohm) converting compensated sag to Amps.
  double rail_internal_resistance_ohm{0.14};
  double load_ema_alpha{0.45};            // Exponential moving average smoothing factor in [0,1].
  uint32_t contact_confirm_samples{2};    // Consecutive samples >= target before latching grip.
  int64_t telemetry_stale_ms{600};        // Maximum telemetry age before stale veto (ms).
  // Indirect shared-rail current/lag limits protecting arm servos & lifted targets (ASSUMPTION / TO VERIFY).
  double max_lift_current_a{0.34};
  double max_lift_tracking_err_deg{18.0};
  double max_hold_tug_current_a{0.32};
};

/** Finite-state supervisor consensus, retry, placement, and safety cooldown configuration. */
struct SupervisorParams {
  uint32_t required_consistent_samples{3};    // Required consistent 3D samples before locking IK.
  double sample_spread_tol_m{0.025};          // Max Euclidean spread across sample buffer (m).
  int64_t settle_hold_ms{400};                // Post-approach dwell allowing stereo depth settle (ms).
  int64_t arm_step_timeout_ms{6000};          // Per-phase arm motion completion timeout (ms).
  int max_approach_retries{2};                // Re-approach retry budget if settle IK unreachable.
  int max_grasp_angle_retries{1};             // Orthogonal wrist-roll retry budget on stall.
  int64_t min_arm_motion_observe_ms{100};     // Min wait after dispatch before settle check (ms).
  bool auto_place_after_lift{false};          // Automatically transit to place pose after lift.
  int64_t place_hold_ms{800};                 // Hold duration before lowering/releasing (ms).
  Eigen::Vector3d place_target_base_m{0.210, -0.075, 0.028};  // Default flank place pose (m).
  int64_t max_elevated_hold_ms{15000};        // Timeout auto-lowering idle lifted object (ms).
  int64_t abandoned_cooldown_ms{15000};       // Cooldown suppressing re-picks of failed target (ms).
  double abandoned_cooldown_radius_m{0.060};  // Spatial radius of abandoned cooldown disk (m).
};

// Floor-plane removal and 3D Euclidean cluster segmentation parameters in base_link.
struct PointCloudParams {
  FixedString<32> backend{"grid_euclidean"};
  bool enabled{true};                     // Enable PointCloud2 clustering when true.
  uint32_t sample_stride{2};              // Pixel decimation stride reading organized cloud.
  uint32_t min_cluster_points{12};        // Minimum 3D points to accept an object cluster.
  double grid_cell_size_m{0.012};         // BEV 2D occupancy cell resolution (m).
  double cluster_radius_m{0.028};         // 3D Euclidean region-growing link radius (m).
  double min_x_base_m{0.10};              // Near X workspace crop limit in base_link (m).
  double max_x_base_m{0.86};              // Far X workspace crop limit in base_link (m).
  double max_abs_y_base_m{0.38};          // Symmetric lateral Y crop |y| <= bound (m).
  double min_object_height_m{0.020};      // Minimum height above fitted floor plane (m).
  double max_object_height_m{0.160};      // Maximum tabletop toy height above floor (m).
  double max_cluster_extent_m{0.220};     // Max horizontal cluster span rejecting tabletops (m).
  double bbox_margin_px{18.0};            // Optical 2D ROI frustum dilation margin (px).
  double track_jump_gate_m{0.18};         // Frame-to-frame XY target association radius (m).
  bool human_guard_enabled{false};        // Enable workspace-border and skin human veto.
  double workspace_border_margin_m{0.025};
  double skin_veto_ratio_max{0.45};       // Max HSV skin pixel fraction before human veto.
  double max_close_target_drift_m{0.028}; // Max target motion permitted during close (m).
};

/** Top-level immutable system calibration and control configuration loaded at startup. */
struct CalibrationConfig {
  // Hand-eye cartesian residual offset in arm base_link from offset_value.yaml calibration.
  Eigen::Vector3d cartesian_offset_base{0.0015198645076754946, 0.012559921068597654,
                                        -0.007798918843360335};
  // Extrinsic transform from end-effector frame to wrist camera optical frame.
  SE3Pose end_to_cam_optical{};
  // DaBai DCW2 RGB-to-depth baseline offset when depth is not aligned to color.
  Eigen::Vector3d color_to_depth_translation_m{0.0121417, 0.0000073, 0.0016732};
  double min_depth_m{0.08};               // Minimum valid stereo depth (m).
  double max_depth_m{2.50};               // Maximum valid stereo depth (m).
  double floor_z_m{0.00};                 // Nominal floor surface Z height in base_link (m).
  double floor_margin_m{0.008};           // Above-floor clearance threshold for segmentation (m).
  ArmCalibrationParams arm{};
  GripperCalibrationParams gripper{};
  WorkspaceParams workspace{};
  SafetyEnvelopeParams safety{SafetyEnvelopeParams::defaults()};
  BaseApproachParams base_approach{};
  DetectorParams detector{};
  PointCloudParams pointcloud{};
  CompliantGripperParams compliant_gripper{};
  SupervisorParams supervisor{};

  /** Return compile-time default CalibrationConfig with DaBai DCW2 hand-eye extrinsics. */
  static CalibrationConfig defaults() noexcept;
  /** Validate positivity, SO(3) orthogonality, joint limits, and threshold invariants. */
  Status validate() const noexcept;
};

}  // namespace m3pro::core

#endif  // M3PRO_CORE_CALIBRATION_HPP_
