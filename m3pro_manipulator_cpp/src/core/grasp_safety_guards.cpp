#include "m3pro/core/grasp_controller.hpp"
#include <algorithm>
#include <cmath>

namespace m3pro::core {

/// Reset lift overload debounce counters and latch abandon release posture on safety entry.
void GraspSupervisor::on_enter_safety_guard_state(const GraspSupervisorState next) noexcept {
  lift_overload_count_ = 0; last_guard_token_ = 0;
  if (next == GraspSupervisorState::kLowerAbandon || next == GraspSupervisorState::kReleaseAbandon)
    release_pose_kin_deg_ = grasp_ik_.kin_deg;
}

/// Abandon target with kHumanPartVeto when human guard is active and target looks human.
bool GraspSupervisor::veto_human_locked_target(const uint64_t now_ns) noexcept {
  if (kin_ == nullptr || !kin_->calibration().pointcloud.human_guard_enabled || !locked_target_.human_part_suspected) return false;
  if (metrics_ != nullptr) metrics_->safety_rejections.fetch_add(1, std::memory_order_relaxed);
  emit_trace(now_ns, StageId::kSafetyReject, StatusCode::kHumanPartVeto,
             locked_target_.centroid_base.x(), locked_target_.centroid_base.y(), locked_target_.centroid_base.z());
  abandon(StatusCode::kHumanPartVeto, now_ns); return true;
}

/// Halt base motion and release jaws in place (or abandon pre-grasp) on external human veto.
void GraspSupervisor::on_external_human_veto(
    const uint64_t now_ns, const ArmConfigurationSnapshot& arm_snapshot) noexcept {
  if (kin_ == nullptr || !kin_->initialized()) return;
  if ((state_ == GraspSupervisorState::kIdle && !holding_elevated_) || state_ == GraspSupervisorState::kAbandoned ||
      state_ == GraspSupervisorState::kFailed || state_ == GraspSupervisorState::kReleaseAbandon ||
      state_ == GraspSupervisorState::kReleaseRetract) return;
  if (metrics_ != nullptr) metrics_->safety_rejections.fetch_add(1, std::memory_order_relaxed);
  if (state_ == GraspSupervisorState::kAcquireTarget || state_ == GraspSupervisorState::kApproachBase ||
      state_ == GraspSupervisorState::kSettleRemeasure) {
    emit_trace(now_ns, StageId::kSafetyReject, StatusCode::kHumanPartVeto); abandon(StatusCode::kHumanPartVeto, now_ns); return;
  }
  stop_base(); last_error_ = StatusCode::kHumanPartVeto;
  emit_trace(now_ns, StageId::kSafetyReject, StatusCode::kHumanPartVeto, arm_snapshot.kin_deg[1], arm_snapshot.gripper.wire_deg);
  enter_state(GraspSupervisorState::kReleaseAbandon, now_ns); release_pose_kin_deg_ = arm_snapshot.kin_deg;
}

/// Check active payload overload, close-range target drift, and lifted hold human-tug guards.
bool GraspSupervisor::check_active_safety_guards(
    const uint64_t now_ns, const uint64_t elapsed_ms, const ArmConfigurationSnapshot& arm_snapshot,
    const BlockMeasurement3D* const latest_measurement) noexcept {
  const CalibrationConfig& calib = kin_->calibration();
  const CompliantGripperParams& cg = calib.compliant_gripper;
  const PointCloudParams& pc = calib.pointcloud;
  // Detect excessive lift load via compensated rail-current samples or persistent joint lag.
  if (state_ == GraspSupervisorState::kLift && arm_command_sent_) {
    double raw_a = 0.0; uint64_t tok = 0; bool fresh = false;
    const double load_a = compliant_gripper_.live_load_amps(now_ns, cg, raw_a, tok, fresh);
    bool overload = false;
    if (fresh && load_a >= cg.max_lift_current_a) {
      if (tok != last_guard_token_) { ++lift_overload_count_; last_guard_token_ = tok; }
      overload = (lift_overload_count_ >= cg.contact_confirm_samples);
    }
    if (!overload && arm_snapshot.has_hardware_readback && static_cast<int64_t>(elapsed_ms) >= calib.arm.move_time_ms)
      for (std::size_t j = 1; j <= 3; ++j)
        if (std::fabs(arm_snapshot.kin_deg[j] - calib.arm.lift_kin_deg[j]) > cg.max_lift_tracking_err_deg) { overload = true; break; }
    if (overload) {
      if (metrics_ != nullptr) metrics_->safety_rejections.fetch_add(1, std::memory_order_relaxed);
      last_error_ = StatusCode::kLiftOverload;
      emit_trace(now_ns, StageId::kSafetyReject, StatusCode::kLiftOverload, load_a, arm_snapshot.kin_deg[2]);
      enter_state(GraspSupervisorState::kLowerAbandon, now_ns); return true;
    }
  }
  if (!pc.human_guard_enabled) return false;
  // Veto and open jaws if target shifts unexpectedly during close or flags human skin/border.
  if ((state_ == GraspSupervisorState::kMovePregrasp || state_ == GraspSupervisorState::kDescendGrasp ||
       state_ == GraspSupervisorState::kCloseGripper) && latest_measurement != nullptr && latest_measurement->valid &&
      locked_target_.valid && latest_measurement->stamp_ns >= state_enter_ns_) {
    const double drift_m = (latest_measurement->centroid_base - locked_target_.centroid_base).norm();
    const bool moving_in_grasp = (state_ == GraspSupervisorState::kDescendGrasp || state_ == GraspSupervisorState::kCloseGripper) &&
                                 (drift_m > pc.max_close_target_drift_m && drift_m <= pc.track_jump_gate_m);
    if ((latest_measurement->human_part_suspected && drift_m <= pc.track_jump_gate_m) || moving_in_grasp) {
      on_external_human_veto(now_ns, arm_snapshot); return true;
    }
  }
  // Monitor shared-rail current spikes while holding lifted objects to detect human tugging.
  if (state_ == GraspSupervisorState::kHoldLifted || (state_ == GraspSupervisorState::kSucceeded && holding_elevated_)) {
    double raw_a = 0.0; uint64_t tok = 0; bool fresh = false;
    const double load_a = compliant_gripper_.live_load_amps(now_ns, cg, raw_a, tok, fresh);
    if (fresh && std::max(load_a, raw_a) >= cg.max_hold_tug_current_a) { on_external_human_veto(now_ns, arm_snapshot); return true; }
  }
  return false;
}

}  // namespace m3pro::core
