#include "m3pro/core/calibration.hpp"

#include <cmath>

namespace m3pro::core {

CalibrationConfig CalibrationConfig::defaults() noexcept {
  CalibrationConfig cfg;
  // Optical frame convention (+Z forward, +X right, +Y down) relative to M3Pro.urdf wrist link.
  cfg.end_to_cam_optical.rot << 0.0, 0.0, 1.0,
                               -1.0, 0.0, 0.0,
                                0.0, -1.0, 0.0;
  cfg.end_to_cam_optical.pos = Eigen::Vector3d(-0.100, 0.000, 0.0482);
  return cfg;
}

Status CalibrationConfig::validate() const noexcept {
  constexpr double kMaxCartesianOffsetNormM = 0.20;
  constexpr double kHandEyeSo3Tol = 1e-4;
  // Check global hand-eye residual magnitude and strict SO(3) camera rotation orthogonality.
  if (!cartesian_offset_base.allFinite() ||
      cartesian_offset_base.norm() > kMaxCartesianOffsetNormM) {
    return Status::error(
        StatusCode::kValidationFailed, "Invalid or excessive cartesian_offset_base");
  }
  if (!end_to_cam_optical.is_valid(kHandEyeSo3Tol)) {
    return Status::error(
        StatusCode::kValidationFailed, "end_to_cam_optical rotation is non-SO3");
  }
  if (!color_to_depth_translation_m.allFinite()) {
    return Status::error(
        StatusCode::kValidationFailed, "Non-finite color_to_depth_translation_m");
  }
  if (!std::isfinite(min_depth_m) || !std::isfinite(max_depth_m) || min_depth_m <= 0.0 ||
      min_depth_m >= max_depth_m) {
    return Status::error(StatusCode::kValidationFailed, "Invalid camera depth range");
  }
  // Verify every configured kinematic posture sits within [kin_min_deg, kin_max_deg] (deg).
  for (std::size_t i = 0; i < kNumArmJoints; ++i) {
    if (!std::isfinite(arm.kin_min_deg[i]) || !std::isfinite(arm.kin_max_deg[i]) ||
        arm.kin_min_deg[i] >= arm.kin_max_deg[i]) {
      return Status::error(StatusCode::kValidationFailed, "Invalid arm joint limits");
    }
    if (arm.init_kin_deg[i] < arm.kin_min_deg[i] || arm.init_kin_deg[i] > arm.kin_max_deg[i] ||
        arm.approach_observe_kin_deg[i] < arm.kin_min_deg[i] ||
        arm.approach_observe_kin_deg[i] > arm.kin_max_deg[i] ||
        arm.lift_kin_deg[i] < arm.kin_min_deg[i] || arm.lift_kin_deg[i] > arm.kin_max_deg[i]) {
      return Status::error(
          StatusCode::kValidationFailed, "Configured posture outside joint limits");
    }
  }
  if (arm.max_slew_deg_per_sec <= 0.0 || arm.move_time_ms <= 0 || arm.gripper_time_ms <= 0 ||
      !std::isfinite(arm.approach_observe_max_x_m) || arm.approach_observe_max_x_m <= 0.0) {
    return Status::error(StatusCode::kValidationFailed, "Invalid arm timing or slew rate");
  }
  // Enforce physical gripper mechanical stops, aperture span, and lift-check bounds.
  if (gripper.min_deg >= gripper.max_deg || gripper.open_deg < gripper.min_deg ||
      gripper.close_deg > gripper.max_deg || gripper.max_aperture_m <= 0.0 ||
      gripper.min_graspable_width_m <= 0.0 || gripper.squeeze_margin_m < 0.0 ||
      gripper.max_graspable_width_m <= gripper.min_graspable_width_m ||
      gripper.max_graspable_width_m > gripper.max_aperture_m ||
      gripper.verify_min_depth_m <= 0.0 ||
      gripper.verify_min_depth_m >= gripper.verify_max_depth_m ||
      gripper.verify_jaw_radius_m <= 0.0 || gripper.verify_min_points == 0) {
    return Status::error(StatusCode::kValidationFailed, "Invalid gripper limits or aperture");
  }
  // Validate base_link reach annulus, floor keep-out AABBs, and approach speed caps.
  if (workspace.min_reach_r_m <= 0.0 || workspace.min_reach_r_m >= workspace.max_reach_r_m ||
      workspace.min_grasp_z_m >= workspace.max_grasp_z_m ||
      workspace.min_grasp_z_m < 0.0) {
    return Status::error(StatusCode::kValidationFailed, "Invalid workspace bounds");
  }
  if (!safety.rear_screen_guard.valid() || !safety.chassis_lower_wheels_guard.valid() ||
      !safety.chassis_mid_camera_guard.valid() || !safety.chassis_upper_deck_guard.valid() ||
      !safety.front_right_lidar_guard.valid() || !safety.rear_left_lidar_guard.valid() ||
      safety.trajectory_interp_steps <= 0 || safety.floor_gripper_tcp_min_z_m <= 0.0) {
    return Status::error(StatusCode::kValidationFailed, "Invalid safety envelope parameters");
  }
  if (base_approach.max_vx_mps <= 0.0 || base_approach.max_vy_mps <= 0.0 ||
      base_approach.max_wz_rps <= 0.0) {
    return Status::error(StatusCode::kValidationFailed, "Invalid base velocity limits");
  }
  // Validate 2D detector thresholds and 3D pointcloud IRLS/clustering/skin-veto bounds.
  if (detector.backend.empty() || detector.min_area_px == 0 ||
      detector.conf_area_px < detector.min_area_px ||
      detector.isotropic_aspect_ratio_max < 1.0 || detector.upright_len_to_height_max <= 0.0) {
    return Status::error(StatusCode::kValidationFailed, "Invalid detector area thresholds");
  }
  const auto& pc = pointcloud;
  if (pc.backend.empty() || pc.sample_stride == 0 || pc.min_cluster_points < 3 ||
      pc.grid_cell_size_m <= 0.0 || pc.cluster_radius_m < 0.005 || pc.cluster_radius_m > 0.25 ||
      pc.min_x_base_m >= pc.max_x_base_m || pc.max_abs_y_base_m <= 0.0 ||
      pc.min_object_height_m <= 0.0 || pc.min_object_height_m >= pc.max_object_height_m ||
      pc.max_cluster_extent_m <= 0.0 || pc.bbox_margin_px < 0.0 || pc.track_jump_gate_m <= 0.0 ||
      pc.workspace_border_margin_m < 0.0 || pc.skin_veto_ratio_max <= 0.0 ||
      pc.skin_veto_ratio_max > 1.0 || pc.max_close_target_drift_m <= 0.0) {
    return Status::error(StatusCode::kValidationFailed, "Invalid pointcloud cluster parameters");
  }
  // Enforce supervisor consensus count, timeout, place target, and compliant current bounds.
  if (supervisor.required_consistent_samples == 0 || supervisor.sample_spread_tol_m <= 0.0 ||
      supervisor.arm_step_timeout_ms <= 0 || supervisor.min_arm_motion_observe_ms < 0 ||
      supervisor.max_grasp_angle_retries < 0 ||
      supervisor.place_hold_ms < 0 || !supervisor.place_target_base_m.allFinite() ||
      supervisor.place_target_base_m.z() < workspace.min_grasp_z_m ||
      supervisor.max_elevated_hold_ms < 0 || supervisor.abandoned_cooldown_ms < 0 ||
      supervisor.abandoned_cooldown_radius_m < 0.0 ||
      (supervisor.abandoned_cooldown_ms > 0 && supervisor.abandoned_cooldown_radius_m <= 0.0)) {
    return Status::error(StatusCode::kValidationFailed, "Invalid supervisor parameters");
  }
  const auto& cg = compliant_gripper;
  if (cg.pre_contact_clearance_deg < 0.0 || cg.max_compliance_squeeze_deg <= 0.0 ||
      cg.min_step_deg <= 0.0 || cg.nominal_step_deg < cg.min_step_deg ||
      cg.hold_relief_deg < 0.0 || cg.stall_backoff_deg < 0.0 || cg.pre_close_time_ms <= 0 ||
      cg.step_period_ms <= 0 || cg.step_settle_ms < 0 || cg.telemetry_stale_ms <= 0 ||
      cg.target_grip_current_a <= 0.0 || cg.max_stall_current_a <= cg.target_grip_current_a ||
      cg.rail_internal_resistance_ohm <= 0.0 || cg.load_ema_alpha <= 0.0 ||
      cg.load_ema_alpha > 1.0 || cg.contact_confirm_samples == 0 ||
      cg.max_lift_current_a <= cg.target_grip_current_a || cg.max_lift_tracking_err_deg <= 0.0 ||
      cg.max_hold_tug_current_a <= cg.target_grip_current_a) {
    return Status::error(StatusCode::kValidationFailed, "Invalid compliant_gripper parameters");
  }
  return Status::success();
}

}  // namespace m3pro::core
