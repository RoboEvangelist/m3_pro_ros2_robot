#include "m3pro/core/grasp_controller.hpp"
#include "m3pro/core/ik_solver.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace m3pro::core {

// Align jaw closing axis perpendicular to block long axis using finite-difference Newton steps.
void GraspIkSolver::solve_wrist_roll(
    const double object_yaw_base_rad, JointArray5& q_io, double& jaw_ortho_err_out) const noexcept {
  constexpr std::size_t kWristRollJointIdx = 4;
  constexpr double kHalfPi = 0.5 * kPi;
  constexpr double kMinJawXyNorm = 1e-6;
  constexpr double kInitialPerturbRad = 0.02;
  constexpr double kMinSignDeriv = 1e-3;
  constexpr int kMaxRollNewtonIters = 3;
  constexpr double kRollConvergedTolRad = 1e-4;
  constexpr double kNewtonFdStepRad = 0.01;
  constexpr double kMinNewtonDeriv = 0.05;

  ArmFkResult fk0;
  ArmFkResult fk_step;
  const auto& segs = kin_->arm_segments();
  q_io[kWristRollJointIdx] = 0.0;
  kin_->forward_kinematics(q_io, fk0);

  const Eigen::Vector2d obj_long_xy(std::cos(object_yaw_base_rad), std::sin(object_yaw_base_rad));
  // Parallel jaws grip across the narrow width, so the jaw vector leads object yaw by 90 deg.
  const double desired_jaw_angle = object_yaw_base_rad + kHalfPi;
  const auto jaw_xy_angle = [&](const ArmFkResult& fk) noexcept -> double {
    const Eigen::Vector2d v(fk.jaw_axis_base.x(), fk.jaw_axis_base.y());
    return (v.norm() < kMinJawXyNorm) ? 0.0 : std::atan2(v.y(), v.x());
  };

  const double psi0 = jaw_xy_angle(fk0);
  JointArray5 q_pert = q_io;
  q_pert[kWristRollJointIdx] = kInitialPerturbRad;
  kin_->forward_kinematics(q_pert, fk_step);
  const double dpsi_dq5 = wrap_angle_pi(jaw_xy_angle(fk_step) - psi0) / kInitialPerturbRad;
  const double sign =
      (std::fabs(dpsi_dq5) > kMinSignDeriv) ? ((dpsi_dq5 > 0.0) ? 1.0 : -1.0) : -1.0;

  double q5 = std::clamp(
      sign * wrap_angle_half_pi(desired_jaw_angle - psi0),
      segs[kWristRollJointIdx].lower_rad, segs[kWristRollJointIdx].upper_rad);
  for (int iter = 0; iter < kMaxRollNewtonIters; ++iter) {
    q_io[kWristRollJointIdx] = q5;
    kin_->forward_kinematics(q_io, fk0);
    const double psi = jaw_xy_angle(fk0);
    const double err = wrap_angle_half_pi(desired_jaw_angle - psi);
    if (std::fabs(err) < kRollConvergedTolRad) {
      break;
    }
    q_pert = q_io;
    const double dq = (q5 + kNewtonFdStepRad <= segs[kWristRollJointIdx].upper_rad)
                          ? kNewtonFdStepRad
                          : -kNewtonFdStepRad;
    q_pert[kWristRollJointIdx] = q5 + dq;
    kin_->forward_kinematics(q_pert, fk_step);
    const double deriv = wrap_angle_pi(jaw_xy_angle(fk_step) - psi) / dq;
    if (std::fabs(deriv) < kMinNewtonDeriv) {
      break;
    }
    q5 = std::clamp(
        q5 + err / deriv, segs[kWristRollJointIdx].lower_rad, segs[kWristRollJointIdx].upper_rad);
  }

  q_io[kWristRollJointIdx] = q5;
  kin_->forward_kinematics(q_io, fk0);
  const Eigen::Vector2d jaw_xy(fk0.jaw_axis_base.x(), fk0.jaw_axis_base.y());
  const double jn = jaw_xy.norm();
  jaw_ortho_err_out = (jn > kMinJawXyNorm)
                          ? std::asin(std::clamp(std::fabs(jaw_xy.dot(obj_long_xy)) / jn, 0.0, 1.0))
                          : 0.0;
}

bool GraspIkSolver::plan_safe_grasp(
    const JointArray5& current_kin_deg,
    const Eigen::Vector3d& target_base,
    const double object_yaw_base_rad,
    const double open_gripper_deg,
    const double close_gripper_deg,
    GraspIkSolution& pregrasp_out,
    GraspIkSolution& grasp_out) const noexcept {
  pregrasp_out = GraspIkSolution{};
  grasp_out = GraspIkSolution{};
  if (kin_ == nullptr || !kin_->initialized()) {
    return false;
  }
  const WorkspaceParams& ws = kin_->calibration().workspace;
  // Apply YAML-tunable X/Y offsets (e.g. front-surface depth bias on vertical cylinders).
  const double gx = target_base.x() + ws.grasp_x_offset_m;
  const double gy = target_base.y() + ws.grasp_y_offset_m;
  const double r_xy = std::hypot(gx, gy);
  if (r_xy < ws.min_reach_r_m || r_xy > ws.max_reach_r_m) {
    return false;
  }

  const GraspIkOptions opts;
  const Eigen::Vector3d grasp_pt(gx, gy, target_base.z() + ws.grasp_z_offset_m);
  if (!solve_grasp_ik(grasp_pt, object_yaw_base_rad, opts, grasp_out)) {
    return false;
  }

  // Match pre-grasp approach pitch to the grasp pitch first for near-vertical descent.
  const Eigen::Vector3d pregrasp_pt(gx, gy, target_base.z() + ws.pregrasp_z_offset_m);
  GraspIkOptions pre_opts = opts;
  pre_opts.use_fixed_pitch = true;
  pre_opts.fixed_pitch_rad = grasp_out.solved_pitch_rad;
  if (!solve_grasp_ik(pregrasp_pt, object_yaw_base_rad, pre_opts, pregrasp_out)) {
    pre_opts.use_fixed_pitch = false;
    if (!solve_grasp_ik(pregrasp_pt, object_yaw_base_rad, pre_opts, pregrasp_out)) {
      return false;
    }
  }

  // Sweep collision safety across approach, descent, and post-grasp lift transitions.
  if (guard_ != nullptr) {
    const ArmCalibrationParams& arm = kin_->calibration().arm;
    const bool traj_ok =
        guard_->check_trajectory(*kin_, current_kin_deg, open_gripper_deg, pregrasp_out.kin_deg,
                                 open_gripper_deg).safe &&
        guard_->check_trajectory(*kin_, pregrasp_out.kin_deg, open_gripper_deg,
                                 grasp_out.kin_deg, open_gripper_deg).safe &&
        guard_->check_trajectory(*kin_, grasp_out.kin_deg, close_gripper_deg, arm.lift_kin_deg,
                                 close_gripper_deg).safe;
    if (!traj_ok) {
      pregrasp_out = GraspIkSolution{};
      grasp_out = GraspIkSolution{};
      return false;
    }
  }
  return true;
}

bool GraspIkSolver::plan_safe_grasp_for_shape(
    const JointArray5& current_kin_deg, const Eigen::Vector3d& target_base,
    const double object_yaw_base_rad, const double object_length_m, const double object_width_m,
    const double open_gripper_deg, const std::size_t start_angle_index,
    GraspIkSolution& pregrasp_out, GraspIkSolution& grasp_out, double& effective_width_m_out,
    double& close_gripper_deg_out, std::size_t& chosen_angle_index_out,
    StatusCode& status_out) const noexcept {
  constexpr double kHalfPi = 0.5 * kPi, kQuarterPi = 0.25 * kPi, kMinJawNorm = 1e-6;
  static constexpr std::array<double, 4> kAngleOffsetsRad{0.0, kHalfPi, kQuarterPi, -kQuarterPi};
  pregrasp_out = GraspIkSolution{}; grasp_out = GraspIkSolution{};
  if (kin_ == nullptr || !kin_->initialized()) {
    status_out = StatusCode::kNotInitialized;
    return false;
  }
  const double wid = (std::isfinite(object_width_m) && object_width_m > 0.0) ? object_width_m : 0.0;
  const double len = (std::isfinite(object_length_m) && object_length_m > 0.0) ? object_length_m : wid;
  const double max_w = kin_->calibration().gripper.max_graspable_width_m;
  if (wid > 0.0 && std::min(wid, len) > max_w) {
    status_out = StatusCode::kObjectTooWide;
    return false;
  }
  const Eigen::Vector2d u_long(std::cos(object_yaw_base_rad), std::sin(object_yaw_base_rad));
  const Eigen::Vector2d u_short(-u_long.y(), u_long.x());
  for (std::size_t idx = start_angle_index; idx < kAngleOffsetsRad.size(); ++idx) {
    const double cand_yaw = wrap_angle_half_pi(object_yaw_base_rad + kAngleOffsetsRad[idx]);
    const Eigen::Vector2d j_nom(-std::sin(cand_yaw), std::cos(cand_yaw));
    const double w_nom = (wid > 0.0) ? std::hypot(len * j_nom.dot(u_long), wid * j_nom.dot(u_short)) : 0.0;
    if ((wid > 0.0 && w_nom > max_w) ||
        !plan_safe_grasp(current_kin_deg, target_base, cand_yaw, open_gripper_deg,
                         kin_->width_to_gripper_close_deg(w_nom), pregrasp_out, grasp_out)) {
      continue;
    }
    ArmFkResult fk;
    kin_->forward_kinematics(grasp_out.urdf_rad, fk);
    const Eigen::Vector2d jaw_xy(fk.jaw_axis_base.x(), fk.jaw_axis_base.y());
    const double jn = jaw_xy.norm();
    const double w_eff = (wid > 0.0 && jn > kMinJawNorm)
                             ? std::hypot(len * (jaw_xy.dot(u_long) / jn), wid * (jaw_xy.dot(u_short) / jn))
                             : wid;
    if (wid > 0.0 && w_eff > max_w) {
      pregrasp_out = GraspIkSolution{}; grasp_out = GraspIkSolution{}; continue;
    }
    effective_width_m_out = w_eff;
    close_gripper_deg_out = kin_->width_to_gripper_close_deg(w_eff);
    chosen_angle_index_out = idx;
    status_out = StatusCode::kOk;
    return true;
  }
  status_out = StatusCode::kUnreachable;
  return false;
}

bool GraspSupervisor::start_place_at(
    const Eigen::Vector3d& target_base_m, const uint64_t now_ns) noexcept {
  if (!target_base_m.allFinite() || !start_place_only(now_ns)) {
    return false;
  }
  custom_place_target_base_m_ = target_base_m;
  has_custom_place_target_ = true;
  return true;
}

void GraspSupervisor::tick_hold_lifted(
    const uint64_t now_ns, const uint64_t state_elapsed_ms,
    const ArmConfigurationSnapshot& arm_snapshot) noexcept {
  constexpr double kMinBearingDenomM = 0.05;
  const CalibrationConfig& calib = kin_->calibration();
  const int64_t hold_ms = place_only_ ? 0LL : calib.supervisor.place_hold_ms;
  if (static_cast<int64_t>(state_elapsed_ms) < hold_ms) {
    return;
  }
  if (place_only_) {
    const double cand_deg = holding_elevated_
                                ? std::max(active_grip_hold_deg_, arm_snapshot.gripper.wire_deg)
                                : arm_snapshot.gripper.wire_deg;
    active_grip_hold_deg_ = std::clamp(cand_deg, calib.gripper.min_deg, calib.gripper.max_deg);
  }
  const Eigen::Vector3d& def_tgt = calib.supervisor.place_target_base_m;
  const Eigen::Vector3d& tgt = has_custom_place_target_ ? custom_place_target_base_m_ : def_tgt;
  const double place_yaw = std::atan2(tgt.y(), std::max(kMinBearingDenomM, tgt.x()));
  bool ok = ik_solver_->plan_safe_grasp(
      arm_snapshot.kin_deg, tgt, place_yaw, active_grip_hold_deg_, active_grip_hold_deg_,
      pregrasp_ik_, grasp_ik_);
  if (!ok && has_custom_place_target_) {
    const double def_yaw = std::atan2(def_tgt.y(), std::max(kMinBearingDenomM, def_tgt.x()));
    ok = ik_solver_->plan_safe_grasp(
        arm_snapshot.kin_deg, def_tgt, def_yaw, active_grip_hold_deg_, active_grip_hold_deg_,
        pregrasp_ik_, grasp_ik_);
  }
  if (!ok) {
    fail(StatusCode::kUnreachable, now_ns);
    return;
  }
  enter_state(GraspSupervisorState::kPlacePregrasp, now_ns);
}

void GraspSupervisor::record_target_cooldown(const uint64_t now_ns) noexcept {
  if (kin_ == nullptr || !kin_->initialized() || !locked_target_.valid) return;
  const int64_t cd_ms = kin_->calibration().supervisor.abandoned_cooldown_ms;
  if (cd_ms <= 0) return;
  const uint64_t exp_ns = now_ns + static_cast<uint64_t>(cd_ms) * kMsToNs;
  cooldowns_[cooldown_write_idx_ & (kMaxTargetCooldowns - 1U)] =
      TargetCooldownEntry{locked_target_.centroid_base, exp_ns, last_error_, true};
  ++cooldown_write_idx_;
}

bool GraspSupervisor::is_target_in_cooldown(
    const Eigen::Vector3d& pos_base, const uint64_t now_ns) const noexcept {
  if (kin_ == nullptr || !kin_->initialized()) return false;
  const double rad = kin_->calibration().supervisor.abandoned_cooldown_radius_m;
  const double rad_sq = rad * rad;
  for (const auto& e : cooldowns_) {
    if (!e.active || now_ns >= e.expire_ns) continue;
    const double dx = pos_base.x() - e.pos_base.x();
    const double dy = pos_base.y() - e.pos_base.y();
    if ((dx * dx + dy * dy) <= rad_sq) return true;
  }
  return false;
}

}  // namespace m3pro::core
