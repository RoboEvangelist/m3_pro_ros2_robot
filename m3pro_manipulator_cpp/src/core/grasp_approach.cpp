#include "m3pro/core/grasp_controller.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace m3pro::core {

bool GraspSupervisor::collect_consistent_sample(
    const BlockMeasurement3D* meas, BlockMeasurement3D& avg_out) noexcept {
  if (meas == nullptr || !meas->valid ||
      (meas->stamp_ns != 0 && meas->stamp_ns == last_sample_stamp_ns_)) {
    return false;
  }
  last_sample_stamp_ns_ = meas->stamp_ns;
  for (std::size_t i = 0; i < sample_buf_.size(); ++i) {  // Reset buffer on spatial jitter jump.
    if ((sample_buf_[i].centroid_base - meas->centroid_base).norm() > cfg_.sample_spread_tol_m) {
      sample_buf_.clear();
      break;
    }
  }
  sample_buf_.try_push(*meas);
  const uint32_t needed = std::max<uint32_t>(1, cfg_.required_consistent_samples);
  if (sample_buf_.size() < needed) {
    return false;
  }

  avg_out = sample_buf_[sample_buf_.size() - 1];
  Eigen::Vector3d c_base = Eigen::Vector3d::Zero(), c_cam = Eigen::Vector3d::Zero();
  double sin2 = 0.0, cos2 = 0.0, len = 0.0, wid = 0.0, hgt = 0.0, top_z = 0.0;
  const double inv_n = 1.0 / static_cast<double>(sample_buf_.size());
  // Circular mean via double-angle (2 * yaw) avoids +/-90 deg discontinuity on symmetric blocks.
  for (std::size_t i = 0; i < sample_buf_.size(); ++i) {
    c_base += sample_buf_[i].centroid_base;
    c_cam += sample_buf_[i].centroid_cam;
    sin2 += std::sin(2.0 * sample_buf_[i].yaw_base_rad);
    cos2 += std::cos(2.0 * sample_buf_[i].yaw_base_rad);
    len += sample_buf_[i].length_m; wid += sample_buf_[i].width_m;
    hgt += sample_buf_[i].height_m; top_z += sample_buf_[i].top_z_base_m;
  }
  avg_out.centroid_base = c_base * inv_n; avg_out.centroid_cam = c_cam * inv_n;
  avg_out.euclidean_distance_m = avg_out.centroid_cam.norm();
  avg_out.horizontal_range_m = std::hypot(avg_out.centroid_base.x(), avg_out.centroid_base.y());
  avg_out.yaw_base_rad = wrap_angle_half_pi(0.5 * std::atan2(sin2, cos2));  // Project circular mean yaw.
  avg_out.length_m = len * inv_n; avg_out.width_m = wid * inv_n;
  avg_out.height_m = hgt * inv_n; avg_out.top_z_base_m = top_z * inv_n;
  double spread_sum = 0.0;
  for (std::size_t i = 0; i < sample_buf_.size(); ++i) spread_sum += (sample_buf_[i].centroid_base - avg_out.centroid_base).norm();
  last_spread_mm_ = spread_sum * inv_n * kMToMm;
  return true;
}

bool GraspSupervisor::try_lock_and_plan(
    const uint64_t now_ns, const ArmConfigurationSnapshot& arm_snapshot,
    const BlockMeasurement3D* latest_measurement, bool& reachable_out) noexcept {
  const auto t_plan0 = std::chrono::steady_clock::now();
  BlockMeasurement3D avg;
  if (!collect_consistent_sample(latest_measurement, avg)) {
    return false;
  }
  locked_target_ = avg;
  if (veto_human_locked_target(now_ns)) return false;
  if (metrics_ != nullptr) metrics_->ik_queries.fetch_add(1, std::memory_order_relaxed);
  double cand_close = kin_->calibration().gripper.close_deg;
  StatusCode plan_status = StatusCode::kOk;
  reachable_out = ik_solver_->plan_safe_grasp_for_shape(  // Reject oversize or solve wrist-roll IK.
      arm_snapshot.kin_deg, locked_target_.centroid_base, locked_target_.yaw_base_rad,
      locked_target_.length_m, locked_target_.width_m, kin_->calibration().gripper.open_deg, 0U,
      pregrasp_ik_, grasp_ik_, effective_grasp_width_m_, cand_close, active_angle_idx_, plan_status);
  last_plan_us_ = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_plan0).count();
  ++plan_seq_;
  if (!reachable_out && plan_status == StatusCode::kObjectTooWide) {
    if (metrics_ != nullptr) metrics_->safety_rejections.fetch_add(1, std::memory_order_relaxed);
    emit_trace(now_ns, StageId::kSafetyReject, StatusCode::kObjectTooWide, locked_target_.width_m,
               locked_target_.length_m, kin_->calibration().gripper.max_graspable_width_m);
    abandon(StatusCode::kObjectTooWide, now_ns);
    return false;
  }
  if (reachable_out) {
    adaptive_close_deg_ = cand_close;
    if (metrics_ != nullptr) {
      metrics_->ik_successes.fetch_add(1, std::memory_order_relaxed);
    }
  }
  emit_trace(now_ns, StageId::kSolveIk, reachable_out ? StatusCode::kOk : StatusCode::kUnreachable,
             locked_target_.centroid_base.x(), locked_target_.centroid_base.y(),
             locked_target_.centroid_base.z(), locked_target_.yaw_base_rad);
  return true;
}

Twist2D GraspSupervisor::compute_approach_twist(
    const BlockMeasurement3D& meas, const double dt_s) const noexcept {
  constexpr double kMinBearingDenomM = 0.05;
  constexpr double kMinControlDtS = 0.005;
  constexpr double kMaxControlDtS = 0.25;

  const BaseApproachParams& bp = kin_->calibration().base_approach;
  const double err_x = meas.centroid_base.x() - kin_->calibration().workspace.sweet_spot_x_m;
  const double err_y = meas.centroid_base.y();
  // Guard bearing denominator near x <= 0 so atan2 does not flip behind the robot.
  const double err_yaw = std::atan2(meas.centroid_base.y(), std::max(kMinBearingDenomM, meas.centroid_base.x()));

  const double des_vx = std::clamp(
      (std::fabs(err_x) > bp.x_tol_m) ? (bp.kp_x * err_x) : 0.0, -bp.max_vx_mps, bp.max_vx_mps);
  const double des_vy = std::clamp(
      (std::fabs(err_y) > bp.y_tol_m) ? (bp.kp_y * err_y) : 0.0, -bp.max_vy_mps, bp.max_vy_mps);
  const double des_wz = std::clamp(
      (std::fabs(err_yaw) > bp.yaw_tol_rad) ? (bp.kp_yaw * err_yaw) : 0.0,
      -bp.max_wz_rps, bp.max_wz_rps);

  // Clamp dt across tick jitter so acceleration slew limits stay bounded and predictable.
  const double clamped_dt = std::clamp(dt_s, kMinControlDtS, kMaxControlDtS);
  const double max_dv = bp.max_accel_linear_mps2 * clamped_dt;
  const double max_dw = bp.max_accel_angular_rps2 * clamped_dt;  // Trapezoidal velocity slew clamp.
  return Twist2D{
      last_twist_.vx + std::clamp(des_vx - last_twist_.vx, -max_dv, max_dv),
      last_twist_.vy + std::clamp(des_vy - last_twist_.vy, -max_dv, max_dv),
      last_twist_.wz + std::clamp(des_wz - last_twist_.wz, -max_dw, max_dw),
  };
}

void GraspSupervisor::tick_acquire_target(
    const uint64_t now_ns, const uint64_t state_elapsed_ms, const double dt_s,
    const ArmConfigurationSnapshot& arm_snapshot,
    const BlockMeasurement3D* latest_measurement) noexcept {
  // Initial lock and post-settle detection allow 3x/2x tracking-lost windows before failing.
  constexpr int64_t kAcquireLostTimeoutMult = 3;
  constexpr int64_t kPostPitchTimeoutMult = 2;
  constexpr int16_t kMaxObservePitchMoveMs = 1000;
  const CalibrationConfig& calib = kin_->calibration();
  if (approach_observe_sent_ && arm_snapshot.is_moving) {
    last_valid_meas_ns_ = now_ns;
    return;
  }
  if (latest_measurement != nullptr && latest_measurement->valid) {
    last_valid_meas_ns_ = now_ns;
  } else {
    const uint64_t lost_ms =
        (now_ns >= last_valid_meas_ns_) ? ((now_ns - last_valid_meas_ns_) / kMsToNs) : 0ULL;
    if (!approach_observe_sent_ && !cfg_.dry_run && calib.arm.use_approach_observe_posture &&
        static_cast<int64_t>(lost_ms) >= calib.base_approach.target_lost_timeout_ms) {
      const bool safe =
          (guard_ == nullptr) ||
          guard_->check_trajectory(*kin_, arm_snapshot.kin_deg, arm_snapshot.gripper.wire_deg,
                                   calib.arm.approach_observe_kin_deg, calib.gripper.open_deg).safe;
      if (safe && arm_sink_ != nullptr) {
        const int16_t obs_ms = std::min<int16_t>(calib.arm.move_time_ms, kMaxObservePitchMoveMs);
        arm_sink_->send_arm6_wire(
            kin_to_wire(calib.arm.approach_observe_kin_deg, calib.gripper.open_deg, obs_ms));
      }
      approach_observe_sent_ = true;
      last_valid_meas_ns_ = now_ns;
      return;
    }
    const int64_t acquire_timeout_ms =
        calib.base_approach.target_lost_timeout_ms *
        (approach_observe_sent_ ? kPostPitchTimeoutMult : kAcquireLostTimeoutMult);
    if (static_cast<int64_t>(lost_ms) > acquire_timeout_ms ||
        static_cast<int64_t>(state_elapsed_ms) > calib.base_approach.approach_timeout_ms) {
      fail(StatusCode::kNoDetection, now_ns);
      return;
    }
  }
  bool reachable = false;
  if (!try_lock_and_plan(now_ns, arm_snapshot, latest_measurement, reachable)) {
    return;
  }
  // In dry_run mode, record planned twist/IK diagnostics and return to idle without actuating.
  if (cfg_.dry_run) {
    if (!reachable) {
      last_twist_ = compute_approach_twist(locked_target_, dt_s);
      emit_trace(now_ns, StageId::kBaseApproach, StatusCode::kOk, last_twist_.vx,
                 last_twist_.vy, last_twist_.wz, locked_target_.horizontal_range_m);
    }
    emit_trace(now_ns, StageId::kDone, StatusCode::kOk, reachable ? 1.0 : 0.0,
               grasp_ik_.pos_error_m, grasp_ik_.solved_pitch_rad);
    enter_state(GraspSupervisorState::kIdle, now_ns);
    return;
  }
  enter_state(reachable ? GraspSupervisorState::kMovePregrasp : GraspSupervisorState::kApproachBase, now_ns);
}

void GraspSupervisor::tick_approach_base(
    const uint64_t now_ns, const uint64_t state_elapsed_ms, const double dt_s,
    const ArmConfigurationSnapshot& arm_snapshot,
    const BlockMeasurement3D* latest_measurement) noexcept {
  constexpr int16_t kMaxObservePitchMoveMs = 1000;
  const CalibrationConfig& calib = kin_->calibration();
  if (static_cast<int64_t>(state_elapsed_ms) > calib.base_approach.approach_timeout_ms) {
    fail(StatusCode::kTimeout, now_ns);
    return;
  }
  // Pause base drive and lost-target timer while wrist camera pitches to close-range posture.
  if (approach_observe_sent_ && arm_snapshot.is_moving) {
    last_valid_meas_ns_ = now_ns;
    stop_base();
    return;
  }
  if (latest_measurement == nullptr || !latest_measurement->valid) {
    const uint64_t lost_ms =
        (now_ns >= last_valid_meas_ns_) ? ((now_ns - last_valid_meas_ns_) / kMsToNs) : 0ULL;
    if (static_cast<int64_t>(lost_ms) > calib.base_approach.target_lost_timeout_ms) {
      fail(StatusCode::kNoDetection, now_ns);
      return;
    }
    stop_base();
    return;
  }
  last_valid_meas_ns_ = now_ns;
  const double err_x = std::fabs(latest_measurement->centroid_base.x() - calib.workspace.sweet_spot_x_m);
  const double err_y = std::fabs(latest_measurement->centroid_base.y());
  if (err_x <= calib.base_approach.x_tol_m && err_y <= calib.base_approach.y_tol_m) {
    stop_base();
    emit_trace(now_ns, StageId::kSettleRemeasure, StatusCode::kOk,
               latest_measurement->centroid_base.x(), latest_measurement->centroid_base.y(),
               latest_measurement->centroid_base.z(), latest_measurement->horizontal_range_m);
    enter_state(GraspSupervisorState::kSettleRemeasure, now_ns);
    return;
  }
  if (!approach_observe_sent_ && !cfg_.dry_run && calib.arm.use_approach_observe_posture &&
      latest_measurement->centroid_base.x() <= calib.arm.approach_observe_max_x_m) {
    const bool safe = (guard_ == nullptr) ||
                      guard_->check_trajectory(*kin_, arm_snapshot.kin_deg, arm_snapshot.gripper.wire_deg,
                                               calib.arm.approach_observe_kin_deg, calib.gripper.open_deg).safe;
    if (safe && arm_sink_ != nullptr) {
      const int16_t obs_ms = std::min<int16_t>(calib.arm.move_time_ms, kMaxObservePitchMoveMs);
      arm_sink_->send_arm6_wire(
          kin_to_wire(calib.arm.approach_observe_kin_deg, calib.gripper.open_deg, obs_ms));
    }
    approach_observe_sent_ = true;
    stop_base();
    return;
  }
  last_twist_ = compute_approach_twist(*latest_measurement, dt_s);
  if (base_sink_ != nullptr) base_sink_->send_cmd_vel(last_twist_);
  emit_trace(now_ns, StageId::kBaseApproach, StatusCode::kOk, last_twist_.vx, last_twist_.vy,
             last_twist_.wz, latest_measurement->horizontal_range_m);
}

void GraspSupervisor::tick_settle_remeasure(
    const uint64_t now_ns, const uint64_t state_elapsed_ms,
    const ArmConfigurationSnapshot& arm_snapshot, const BlockMeasurement3D* latest_measurement) noexcept {
  constexpr int64_t kSettleLostTimeoutMult = 3;
  stop_base();
  const CalibrationConfig& calib = kin_->calibration();
  if (static_cast<int64_t>(state_elapsed_ms) < cfg_.settle_hold_ms || arm_snapshot.is_moving) {
    return;
  }
  if (static_cast<int64_t>(state_elapsed_ms) >
      cfg_.settle_hold_ms + calib.base_approach.target_lost_timeout_ms * kSettleLostTimeoutMult) {
    fail(StatusCode::kNoDetection, now_ns);
    return;
  }
  bool reachable = false;
  if (!try_lock_and_plan(now_ns, arm_snapshot, latest_measurement, reachable)) {
    return;
  }
  if (reachable) {
    enter_state(GraspSupervisorState::kMovePregrasp, now_ns);
  } else if (approach_retries_ < cfg_.max_approach_retries) {
    ++approach_retries_;
    last_valid_meas_ns_ = now_ns;
    enter_state(GraspSupervisorState::kApproachBase, now_ns);
  } else {
    fail(StatusCode::kUnreachable, now_ns);
  }
}

void GraspSupervisor::on_load_current_amps(const double amps, const uint64_t now_ns) noexcept {
  if (kin_ != nullptr && kin_->initialized()) {
    compliant_gripper_.on_direct_load_amps(amps, now_ns, kin_->calibration().compliant_gripper);
  }
}

void GraspSupervisor::on_rail_power_sample(
    const double rail_v, const double soc_a, const uint64_t now_ns) noexcept {
  if (kin_ != nullptr && kin_->initialized()) {
    compliant_gripper_.on_rail_power(rail_v, soc_a, now_ns, kin_->calibration().compliant_gripper);
  }
}

void GraspSupervisor::restore_init_if_observing() noexcept {
  if (cfg_.dry_run || !approach_observe_sent_ ||
      (state_ != GraspSupervisorState::kAcquireTarget &&
       state_ != GraspSupervisorState::kApproachBase &&
       state_ != GraspSupervisorState::kSettleRemeasure) ||
      kin_ == nullptr || !kin_->initialized() || arm_sink_ == nullptr) {
    return;
  }
  const auto& cal = kin_->calibration();
  const bool safe =  // Only restore if linear joint sweep stays collision-free.
      (guard_ == nullptr) ||
      guard_->check_trajectory(
          *kin_, cal.arm.approach_observe_kin_deg, cal.gripper.open_deg,
          cal.arm.init_kin_deg, cal.gripper.open_deg).safe;
  if (safe) {
    arm_sink_->send_arm6_wire(
        kin_to_wire(cal.arm.init_kin_deg, cal.gripper.open_deg, cal.arm.move_time_ms));
  }
  approach_observe_sent_ = false;
}

void GraspSupervisor::tick_release_abandon(
    const uint64_t now_ns, const uint64_t state_elapsed_ms,
    const ArmConfigurationSnapshot& arm_snapshot) noexcept {
  const CalibrationConfig& calib = kin_->calibration();
  if (state_ == GraspSupervisorState::kLowerAbandon) {
    step_arm_phase(now_ns, state_elapsed_ms, arm_snapshot, grasp_ik_.kin_deg,
                   active_grip_hold_deg_, calib.arm.move_time_ms,
                   StageId::kLowerAbandon, GraspSupervisorState::kReleaseAbandon);
    return;
  }
  if (state_ == GraspSupervisorState::kReleaseAbandon) {
    step_arm_phase(now_ns, state_elapsed_ms, arm_snapshot, release_pose_kin_deg_,
                   calib.gripper.open_deg, calib.arm.gripper_time_ms,
                   StageId::kReleaseAbandon, GraspSupervisorState::kReleaseRetract);
    return;
  }
  step_arm_phase(now_ns, state_elapsed_ms, arm_snapshot, calib.arm.init_kin_deg,
                 calib.gripper.open_deg, calib.arm.move_time_ms,
                 StageId::kReturnHome, GraspSupervisorState::kAbandoned);
  if (state_ == GraspSupervisorState::kAbandoned) {  // On stall, retry alternate orthogonal wrist roll.
    StatusCode retry_st = StatusCode::kOk;
    const auto t_retry0 = std::chrono::steady_clock::now();
    if (last_error_ == StatusCode::kStallAbandon &&
        grasp_angle_attempt_ < cfg_.max_grasp_angle_retries &&
        ik_solver_->plan_safe_grasp_for_shape(
            arm_snapshot.kin_deg, locked_target_.centroid_base, locked_target_.yaw_base_rad,
            locked_target_.length_m, locked_target_.width_m, calib.gripper.open_deg,
            active_angle_idx_ + 1U, pregrasp_ik_, grasp_ik_, effective_grasp_width_m_,
            adaptive_close_deg_, active_angle_idx_, retry_st)) {
      last_plan_us_ = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_retry0).count();
      ++plan_seq_; ++grasp_angle_attempt_;
      last_error_ = StatusCode::kOk;
      if (metrics_ != nullptr) metrics_->ik_successes.fetch_add(1, std::memory_order_relaxed);
      emit_trace(now_ns, StageId::kSolveIk, StatusCode::kOk,
                 static_cast<double>(active_angle_idx_), effective_grasp_width_m_);
      enter_state(GraspSupervisorState::kMovePregrasp, now_ns);
      return;
    }
    if (metrics_ != nullptr) metrics_->grasp_failures.fetch_add(1, std::memory_order_relaxed);
    record_target_cooldown(now_ns);
    emit_trace(now_ns, StageId::kReleaseAbandon, last_error_);
  }
}

}  // namespace m3pro::core
