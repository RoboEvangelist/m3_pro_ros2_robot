#include "m3pro/core/config_loader.hpp"

#include <yaml-cpp/yaml.h>

#include <array>
#include <cmath>
#include <fstream>
#include <initializer_list>
#include <utility>

namespace m3pro::core {

namespace {

/// Return true if file at path can be opened for reading.
bool file_exists(const std::string& path) { return std::ifstream(path).good(); }

/// Read optional scalar key from YAML mapping into dst when present.
template <typename T>
void read_opt(const YAML::Node& node, const char* key, T& dst) {
  if (const YAML::Node child = node[key]) {
    dst = child.as<T>();
  }
}

/// Batch-read optional double fields listed in (key, pointer) pairs.
void read_doubles(const YAML::Node& node, std::initializer_list<std::pair<const char*, double*>> fields) {
  for (const auto& [k, ptr] : fields) {
    read_opt(node, k, *ptr);
  }
}

/// Parse fixed-length finite YAML float sequence of size n into dst.
bool parse_double_seq(const YAML::Node& node, double* dst, const std::size_t n) {
  if (!node || !node.IsSequence() || node.size() != n) {
    return false;
  }
  for (std::size_t i = 0; i < n; ++i) {
    dst[i] = node[i].as<double>();
    if (!std::isfinite(dst[i])) {
      return false;
    }
  }
  return true;
}

constexpr std::size_t kHsvBandElements = 6;
constexpr std::size_t kNumConfiguredColors = 5;

/// Parse 3x3 finite rotation matrix from YAML row sequences into Eigen::Matrix3d.
bool parse_mat3(const YAML::Node& node, Eigen::Matrix3d& out) {
  if (!node || !node.IsSequence() || node.size() != kCartesianAxes) {
    return false;
  }
  Eigen::Vector3d row_v;
  for (std::size_t r = 0; r < kCartesianAxes; ++r) {
    if (!parse_double_seq(node[r], row_v.data(), kCartesianAxes)) {
      return false;
    }
    out.row(static_cast<Eigen::Index>(r)) = row_v.transpose();
  }
  return out.allFinite();
}

/// Parse 1-or-2 OpenCV HSV sub-bands [h_lo, s_lo, v_lo, h_hi, s_hi, v_hi] for one color.
bool parse_color_bands_for(
    const YAML::Node& parent, const char* key, const ColorId cid, ColorBandTable& table) {
  if (!parent[key]) {
    return true;
  }
  const YAML::Node seq = parent[key];
  // Red spans across OpenCV's 0/179 hue wrap boundary and may specify up to 2 sub-bands.
  if (!seq.IsSequence() || seq.size() == 0 || seq.size() > kMaxColorSubBands) {
    return false;
  }
  auto& dst = table.bands[static_cast<std::size_t>(cid)];
  dst.clear();
  for (std::size_t i = 0; i < seq.size(); ++i) {
    const YAML::Node b = seq[i];
    // Each HSV band tuple encodes [h_lo, s_lo, v_lo, h_hi, s_hi, v_hi].
    if (!b.IsSequence() || b.size() != kHsvBandElements) {
      return false;
    }
    std::array<uint8_t, kHsvBandElements> h{};
    for (std::size_t k = 0; k < kHsvBandElements; ++k) {
      h[k] = static_cast<uint8_t>(b[k].as<int>());
    }
    const HsvBand band{h[0], h[1], h[2], h[3], h[4], h[5]};
    if (!band.valid()) {
      return false;
    }
    dst.try_push(band);
  }
  return true;
}

/// Parse joint postures, limits, servo center pulses, and timing from 'arm' YAML section.
bool load_arm_section(const YAML::Node& arm, ArmCalibrationParams& out) {
  if ((arm["init_kin_deg"] &&
       !parse_double_seq(arm["init_kin_deg"], out.init_kin_deg.data(), kNumArmJoints)) ||
      (arm["approach_observe_kin_deg"] &&
       !parse_double_seq(
           arm["approach_observe_kin_deg"], out.approach_observe_kin_deg.data(), kNumArmJoints)) ||
      (arm["lift_kin_deg"] &&
       !parse_double_seq(arm["lift_kin_deg"], out.lift_kin_deg.data(), kNumArmJoints)) ||
      (arm["kin_min_deg"] &&
       !parse_double_seq(arm["kin_min_deg"], out.kin_min_deg.data(), kNumArmJoints)) ||
      (arm["kin_max_deg"] &&
       !parse_double_seq(arm["kin_max_deg"], out.kin_max_deg.data(), kNumArmJoints))) {
    return false;
  }
  read_opt(arm, "use_approach_observe_posture", out.use_approach_observe_posture);
  read_opt(arm, "approach_observe_max_x_m", out.approach_observe_max_x_m);
  read_opt(arm, "max_slew_deg_per_sec", out.max_slew_deg_per_sec);
  if (const YAML::Node mids = arm["servo_mid_pulses"]) {
    if (!mids.IsSequence() || mids.size() != kNumWireServos) return false;
    for (std::size_t i = 0; i < kNumWireServos; ++i) {
      out.servo_mid_pulses[i] = static_cast<int16_t>(mids[i].as<int>());
    }
  }
  read_opt(arm, "move_time_ms", out.move_time_ms);
  read_opt(arm, "gripper_time_ms", out.gripper_time_ms);
  read_opt(arm, "settle_margin_ms", out.settle_margin_ms);
  return true;
}

/// Load 'gripper', 'workspace', and 'base_approach' sections into cfg.
void load_gripper_and_workspace(const YAML::Node& root, CalibrationConfig& cfg) {
  if (const YAML::Node grp = root["gripper"]) {
    read_opt(grp, "verify_enabled", cfg.gripper.verify_enabled);
    read_doubles(grp, {
        {"open_deg", &cfg.gripper.open_deg}, {"close_deg", &cfg.gripper.close_deg}, {"min_deg", &cfg.gripper.min_deg},
        {"max_deg", &cfg.gripper.max_deg}, {"min_close_deg", &cfg.gripper.min_close_deg},
        {"max_close_deg", &cfg.gripper.max_close_deg}, {"max_aperture_m", &cfg.gripper.max_aperture_m},
        {"max_graspable_width_m", &cfg.gripper.max_graspable_width_m},
        {"min_graspable_width_m", &cfg.gripper.min_graspable_width_m},
        {"squeeze_margin_m", &cfg.gripper.squeeze_margin_m},
        {"urdf_rlink1_open_rad", &cfg.gripper.urdf_rlink1_open_rad},
        {"urdf_rlink1_close_rad", &cfg.gripper.urdf_rlink1_close_rad},
        {"verify_min_depth_m", &cfg.gripper.verify_min_depth_m},
        {"verify_max_depth_m", &cfg.gripper.verify_max_depth_m},
        {"verify_min_valid_ratio", &cfg.gripper.verify_min_valid_ratio},
        {"verify_jaw_radius_m", &cfg.gripper.verify_jaw_radius_m}});
    read_opt(grp, "verify_min_points", cfg.gripper.verify_min_points);
  }
  if (const YAML::Node ws = root["workspace"]) {
    read_doubles(ws, {
        {"min_reach_r_m", &cfg.workspace.min_reach_r_m}, {"max_reach_r_m", &cfg.workspace.max_reach_r_m},
        {"sweet_spot_x_m", &cfg.workspace.sweet_spot_x_m}, {"sweet_spot_y_tol_m", &cfg.workspace.sweet_spot_y_tol_m},
        {"min_grasp_z_m", &cfg.workspace.min_grasp_z_m}, {"max_grasp_z_m", &cfg.workspace.max_grasp_z_m},
        {"min_link_z_m", &cfg.workspace.min_link_z_m}, {"pregrasp_z_offset_m", &cfg.workspace.pregrasp_z_offset_m},
        {"grasp_x_offset_m", &cfg.workspace.grasp_x_offset_m},
        {"grasp_y_offset_m", &cfg.workspace.grasp_y_offset_m},
        {"grasp_z_offset_m", &cfg.workspace.grasp_z_offset_m}});
  }
  if (const YAML::Node ba = root["base_approach"]) {
    read_doubles(ba, {
        {"kp_x", &cfg.base_approach.kp_x}, {"kp_y", &cfg.base_approach.kp_y}, {"kp_yaw", &cfg.base_approach.kp_yaw},
        {"max_vx_mps", &cfg.base_approach.max_vx_mps}, {"max_vy_mps", &cfg.base_approach.max_vy_mps},
        {"max_wz_rps", &cfg.base_approach.max_wz_rps}, {"max_accel_linear_mps2", &cfg.base_approach.max_accel_linear_mps2},
        {"max_accel_angular_rps2", &cfg.base_approach.max_accel_angular_rps2}, {"x_tol_m", &cfg.base_approach.x_tol_m},
        {"y_tol_m", &cfg.base_approach.y_tol_m}, {"yaw_tol_rad", &cfg.base_approach.yaw_tol_rad}});
    read_opt(ba, "target_lost_timeout_ms", cfg.base_approach.target_lost_timeout_ms);
    read_opt(ba, "approach_timeout_ms", cfg.base_approach.approach_timeout_ms);
  }
}

/// Load 'safety', 'supervisor', and 'pointcloud' parameters and validate vector sizes.
bool load_safety_and_supervisor(const YAML::Node& root, CalibrationConfig& cfg) {
  if (const YAML::Node sf = root["safety"]) {
    read_doubles(sf, {
        {"floor_link_min_z_m", &cfg.safety.floor_link_min_z_m},
        {"floor_dcw2_min_z_m", &cfg.safety.floor_dcw2_min_z_m},
        {"floor_wrist5_min_z_m", &cfg.safety.floor_wrist5_min_z_m},
        {"floor_gripper_body_min_z_m", &cfg.safety.floor_gripper_body_min_z_m},
        {"floor_gripper_tcp_min_z_m", &cfg.safety.floor_gripper_tcp_min_z_m},
        {"link_sphere_radius_m", &cfg.safety.link_sphere_radius_m},
        {"wrist4_sphere_radius_m", &cfg.safety.wrist4_sphere_radius_m},
        {"dcw2_sphere_radius_m", &cfg.safety.dcw2_sphere_radius_m},
        {"wrist5_sphere_radius_m", &cfg.safety.wrist5_sphere_radius_m}});
    read_opt(sf, "trajectory_interp_steps", cfg.safety.trajectory_interp_steps);
  }
  if (const YAML::Node sup = root["supervisor"]) {
    read_opt(sup, "required_consistent_samples", cfg.supervisor.required_consistent_samples);
    read_opt(sup, "sample_spread_tol_m", cfg.supervisor.sample_spread_tol_m);
    read_opt(sup, "settle_hold_ms", cfg.supervisor.settle_hold_ms);
    read_opt(sup, "arm_step_timeout_ms", cfg.supervisor.arm_step_timeout_ms);
    read_opt(sup, "max_approach_retries", cfg.supervisor.max_approach_retries);
    read_opt(sup, "max_grasp_angle_retries", cfg.supervisor.max_grasp_angle_retries);
    read_opt(sup, "min_arm_motion_observe_ms", cfg.supervisor.min_arm_motion_observe_ms);
    read_opt(sup, "auto_place_after_lift", cfg.supervisor.auto_place_after_lift);
    read_opt(sup, "place_hold_ms", cfg.supervisor.place_hold_ms);
    read_opt(sup, "max_elevated_hold_ms", cfg.supervisor.max_elevated_hold_ms);
    read_opt(sup, "abandoned_cooldown_ms", cfg.supervisor.abandoned_cooldown_ms);
    read_opt(sup, "abandoned_cooldown_radius_m", cfg.supervisor.abandoned_cooldown_radius_m);
    if (sup["place_target_base_m"] &&
        !parse_double_seq(
            sup["place_target_base_m"], cfg.supervisor.place_target_base_m.data(),
            kCartesianAxes)) {
      return false;
    }
  }
  if (const YAML::Node pc = root["pointcloud"]) {
    if (pc["backend"]) {
      cfg.pointcloud.backend.set(pc["backend"].as<std::string>());
    }
    read_opt(pc, "enabled", cfg.pointcloud.enabled);
    read_opt(pc, "sample_stride", cfg.pointcloud.sample_stride);
    read_opt(pc, "min_cluster_points", cfg.pointcloud.min_cluster_points);
    read_opt(pc, "human_guard_enabled", cfg.pointcloud.human_guard_enabled);
    read_doubles(pc, {
        {"grid_cell_size_m", &cfg.pointcloud.grid_cell_size_m},
        {"cluster_radius_m", &cfg.pointcloud.cluster_radius_m},
        {"min_x_base_m", &cfg.pointcloud.min_x_base_m},
        {"max_x_base_m", &cfg.pointcloud.max_x_base_m},
        {"max_abs_y_base_m", &cfg.pointcloud.max_abs_y_base_m},
        {"min_object_height_m", &cfg.pointcloud.min_object_height_m},
        {"max_object_height_m", &cfg.pointcloud.max_object_height_m},
        {"max_cluster_extent_m", &cfg.pointcloud.max_cluster_extent_m},
        {"bbox_margin_px", &cfg.pointcloud.bbox_margin_px},
        {"track_jump_gate_m", &cfg.pointcloud.track_jump_gate_m},
        {"workspace_border_margin_m", &cfg.pointcloud.workspace_border_margin_m},
        {"skin_veto_ratio_max", &cfg.pointcloud.skin_veto_ratio_max},
        {"max_close_target_drift_m", &cfg.pointcloud.max_close_target_drift_m}});
  }
  return true;
}

/// Load admittance/virtual-spring thresholds from 'compliant_gripper' YAML section.
void load_compliant_gripper(const YAML::Node& root, CalibrationConfig& cfg) {
  const YAML::Node cg = root["compliant_gripper"];
  if (!cg) {
    return;
  }
  read_opt(cg, "enabled", cfg.compliant_gripper.enabled);
  read_opt(cg, "require_fresh_telemetry", cfg.compliant_gripper.require_fresh_telemetry);
  read_doubles(cg, {
      {"pre_contact_clearance_deg", &cfg.compliant_gripper.pre_contact_clearance_deg},
      {"max_compliance_squeeze_deg", &cfg.compliant_gripper.max_compliance_squeeze_deg},
      {"nominal_step_deg", &cfg.compliant_gripper.nominal_step_deg},
      {"min_step_deg", &cfg.compliant_gripper.min_step_deg},
      {"hold_relief_deg", &cfg.compliant_gripper.hold_relief_deg},
      {"stall_backoff_deg", &cfg.compliant_gripper.stall_backoff_deg},
      {"target_grip_current_a", &cfg.compliant_gripper.target_grip_current_a},
      {"max_stall_current_a", &cfg.compliant_gripper.max_stall_current_a},
      {"rail_internal_resistance_ohm", &cfg.compliant_gripper.rail_internal_resistance_ohm},
      {"load_ema_alpha", &cfg.compliant_gripper.load_ema_alpha},
      {"max_lift_current_a", &cfg.compliant_gripper.max_lift_current_a},
      {"max_lift_tracking_err_deg", &cfg.compliant_gripper.max_lift_tracking_err_deg},
      {"max_hold_tug_current_a", &cfg.compliant_gripper.max_hold_tug_current_a}});
  read_opt(cg, "pre_close_time_ms", cfg.compliant_gripper.pre_close_time_ms);
  read_opt(cg, "step_period_ms", cfg.compliant_gripper.step_period_ms);
  read_opt(cg, "step_settle_ms", cfg.compliant_gripper.step_settle_ms);
  read_opt(cg, "contact_confirm_samples", cfg.compliant_gripper.contact_confirm_samples);
  read_opt(cg, "telemetry_stale_ms", cfg.compliant_gripper.telemetry_stale_ms);
}

}  // namespace

Result<CalibrationConfig> load_and_validate_calibration(
    const std::string& urdf_path, const std::string& offset_yaml_path,
    const std::string& config_yaml_path) {
  if (urdf_path.empty() || !file_exists(urdf_path) || offset_yaml_path.empty() ||
      !file_exists(offset_yaml_path) || config_yaml_path.empty() || !file_exists(config_yaml_path)) {
    return Result<CalibrationConfig>::error(StatusCode::kFileNotFound, "Required calibration file missing");
  }
  // Start from compile-time defaults, then layer offset_value.yaml and manipulator_config.yaml.
  CalibrationConfig cfg = CalibrationConfig::defaults();
  try {
    const YAML::Node off = YAML::LoadFile(offset_yaml_path);
    if (!off["x_offset"] || !off["y_offset"] || !off["z_offset"]) {
      return Result<CalibrationConfig>::error(StatusCode::kParseError, "Missing x/y/z_offset");
    }
    cfg.cartesian_offset_base = {off["x_offset"].as<double>(), off["y_offset"].as<double>(), off["z_offset"].as<double>()};
  } catch (const std::exception&) {
    return Result<CalibrationConfig>::error(StatusCode::kParseError, "Bad offset_value.yaml");
  }

  try {
    const YAML::Node root = YAML::LoadFile(config_yaml_path);
    if (const YAML::Node he = root["hand_eye"];
        he && ((he["rotation"] && !parse_mat3(he["rotation"], cfg.end_to_cam_optical.rot)) ||
               (he["translation_m"] &&
                !parse_double_seq(he["translation_m"], cfg.end_to_cam_optical.pos.data(),
                                  kCartesianAxes)))) {
      return Result<CalibrationConfig>::error(StatusCode::kParseError, "Invalid hand_eye");
    }
    if (const YAML::Node cam = root["camera"]) {
      if (cam["color_to_depth_translation_m"] &&
          !parse_double_seq(cam["color_to_depth_translation_m"],
                            cfg.color_to_depth_translation_m.data(), kCartesianAxes)) {
        return Result<CalibrationConfig>::error(StatusCode::kParseError, "Invalid color_to_depth_translation_m");
      }
      read_doubles(cam, {{"min_depth_m", &cfg.min_depth_m}, {"max_depth_m", &cfg.max_depth_m},
                         {"floor_z_m", &cfg.floor_z_m}, {"floor_margin_m", &cfg.floor_margin_m}});
    }
    if (const YAML::Node arm = root["arm"]; arm && !load_arm_section(arm, cfg.arm)) {
      return Result<CalibrationConfig>::error(StatusCode::kParseError, "Invalid arm section");
    }
    load_gripper_and_workspace(root, cfg);
    if (!load_safety_and_supervisor(root, cfg)) {
      return Result<CalibrationConfig>::error(StatusCode::kParseError, "Invalid supervisor section");
    }
    load_compliant_gripper(root, cfg);
    if (const YAML::Node det = root["detector"]) {
      if (det["backend"]) {
        cfg.detector.backend.set(det["backend"].as<std::string>());
      }
      read_opt(det, "min_area_px", cfg.detector.min_area_px);
      read_opt(det, "conf_area_px", cfg.detector.conf_area_px);
      read_opt(det, "isotropic_aspect_ratio_max", cfg.detector.isotropic_aspect_ratio_max);
      read_opt(det, "upright_len_to_height_max", cfg.detector.upright_len_to_height_max);
      if (const YAML::Node cb = det["color_bands"]) {
        for (const auto& [name, cid] : std::array<std::pair<const char*, ColorId>, kNumConfiguredColors>{{
                 {"green", ColorId::kGreen}, {"yellow", ColorId::kYellow}, {"red", ColorId::kRed},
                 {"blue", ColorId::kBlue}, {"orange", ColorId::kOrange}}}) {
          if (!parse_color_bands_for(cb, name, cid, cfg.detector.color_bands))
            return Result<CalibrationConfig>::error(StatusCode::kParseError, "Invalid color_bands");
        }
      }
    }
  } catch (const std::exception&) {
    return Result<CalibrationConfig>::error(StatusCode::kParseError, "Bad manipulator YAML");
  }
  const Status v = cfg.validate();
  return v.ok ? Result<CalibrationConfig>::success(cfg) : Result<CalibrationConfig>::error(v.code, v.detail.view());
}

}  // namespace m3pro::core
