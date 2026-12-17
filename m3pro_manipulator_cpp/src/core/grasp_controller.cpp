#include "m3pro/core/grasp_controller.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace m3pro::core {

void GraspSupervisor::init(
    std::shared_ptr<const M3ProKinematics> kinematics,
    std::shared_ptr<const GraspIkSolver> ik_solver,
    std::shared_ptr<const CollisionGuard> collision_guard,
    std::shared_ptr<IArmCommandSink> arm_sink,
    std::shared_ptr<IBaseCommandSink> base_sink,
    std::shared_ptr<ITracer> tracer,
    std::shared_ptr<PipelineMetrics> metrics,
    const GraspSupervisorConfig& cfg) noexcept {
  kin_ = std::move(kinematics);
  ik_solver_ = std::move(ik_solver);
  guard_ = std::move(collision_guard);
  arm_sink_ = std::move(arm_sink);
  base_sink_ = std::move(base_sink);
  tracer_ = std::move(tracer);
  metrics_ = std::move(metrics);
  cfg_ = cfg;
  state_ = GraspSupervisorState::kIdle;
  last_error_ = StatusCode::kOk;
  holding_elevated_ = false;
  cooldown_write_idx_ = 0; cooldowns_.fill(TargetCooldownEntry{});
  sample_buf_.clear();
  last_twist_ = Twist2D{};
}

void GraspSupervisor::emit_trace(
    const uint64_t now_ns, const StageId stage, const StatusCode status,
    const double v0, const double v1, const double v2, const double v3) noexcept {
  if (tracer_ != nullptr) {
    tracer_->record(TraceEvent{trace_id_, trace_seq_++, now_ns, stage, status, {v0, v1, v2, v3}});
  }
}

void GraspSupervisor::enter_state(const GraspSupervisorState next, const uint64_t now_ns) noexcept {
  state_ = next;
  state_enter_ns_ = now_ns;
  arm_command_sent_ = false;
  if (next == GraspSupervisorState::kLift) { holding_elevated_ = true; }
  else if (next == GraspSupervisorState::kIdle || next == GraspSupervisorState::kAcquireTarget ||
           next == GraspSupervisorState::kPlaceRelease || next == GraspSupervisorState::kReleaseAbandon ||
           next == GraspSupervisorState::kAbandoned || next == GraspSupervisorState::kFailed) { holding_elevated_ = false; }
  if (next == GraspSupervisorState::kIdle || next == GraspSupervisorState::kAcquireTarget) {
    approach_observe_sent_ = false;
  }
  if (next == GraspSupervisorState::kAcquireTarget || next == GraspSupervisorState::kSettleRemeasure) {
    sample_buf_.clear();
    last_sample_stamp_ns_ = 0;
  }
  on_enter_safety_guard_state(next);
  if (next == GraspSupervisorState::kCloseGripper && kin_ != nullptr && kin_->initialized()) {
    compliant_gripper_.begin(*kin_, effective_grasp_width_m_, adaptive_close_deg_, now_ns);
    active_grip_hold_deg_ = compliant_gripper_.hold_deg();
  }
}

void GraspSupervisor::stop_base() noexcept {
  last_twist_ = Twist2D{0.0, 0.0, 0.0};
  if (!cfg_.dry_run && base_sink_ != nullptr) {
    base_sink_->send_cmd_vel(last_twist_);
  }
}

void GraspSupervisor::abandon(const StatusCode code, const uint64_t now_ns) noexcept {
  stop_base();
  restore_init_if_observing();
  last_error_ = code;
  record_target_cooldown(now_ns);
  state_ = GraspSupervisorState::kAbandoned;
  state_enter_ns_ = now_ns;
  if (metrics_ != nullptr) metrics_->grasp_failures.fetch_add(1, std::memory_order_relaxed);
  emit_trace(now_ns, StageId::kReleaseAbandon, code);
}

void GraspSupervisor::fail(const StatusCode code, const uint64_t now_ns) noexcept {
  stop_base();
  restore_init_if_observing();
  last_error_ = code;
  record_target_cooldown(now_ns);
  state_ = GraspSupervisorState::kFailed;
  state_enter_ns_ = now_ns;
  if (metrics_ != nullptr) metrics_->grasp_failures.fetch_add(1, std::memory_order_relaxed);
  emit_trace(now_ns, StageId::kFailed, code);
}

void GraspSupervisor::start_grasp(const ColorId target_color, const uint64_t now_ns) noexcept {
  ++trace_id_;
  trace_seq_ = 0;
  target_color_ = target_color;
  place_only_ = false;
  last_error_ = StatusCode::kOk;
  approach_retries_ = 0;
  effective_grasp_width_m_ = 0.035;
  active_angle_idx_ = 0;
  grasp_angle_attempt_ = 0;
  last_valid_meas_ns_ = now_ns;
  last_tick_ns_ = now_ns;
  locked_target_ = BlockMeasurement3D{};
  pregrasp_ik_ = GraspIkSolution{};
  grasp_ik_ = GraspIkSolution{};
  if (metrics_ != nullptr) {
    metrics_->grasp_attempts.fetch_add(1, std::memory_order_relaxed);
  }
  emit_trace(now_ns, StageId::kAcquireTarget, StatusCode::kOk,
             static_cast<double>(target_color), cfg_.dry_run ? 1.0 : 0.0);
  enter_state(GraspSupervisorState::kAcquireTarget, now_ns);
}

void GraspSupervisor::abort(const uint64_t now_ns, const StatusCode reason) noexcept {
  stop_base();
  restore_init_if_observing();
  place_only_ = false;
  last_error_ = reason;
  emit_trace(now_ns, StageId::kAbort, reason);
  enter_state(GraspSupervisorState::kIdle, now_ns);
}

bool GraspSupervisor::start_place_only(const uint64_t now_ns) noexcept {
  if (kin_ == nullptr || !kin_->initialized() || ik_solver_ == nullptr) {
    return false;
  }
  ++trace_id_;
  trace_seq_ = 0;
  last_error_ = StatusCode::kOk;
  place_only_ = true;
  last_tick_ns_ = now_ns;
  emit_trace(now_ns, StageId::kHoldLifted, StatusCode::kOk);
  enter_state(GraspSupervisorState::kHoldLifted, now_ns);
  return true;
}

void GraspSupervisor::step_arm_phase(
    const uint64_t now_ns, const uint64_t state_elapsed_ms,
    const ArmConfigurationSnapshot& arm_snapshot, const JointArray5& target_kin_deg,
    const double target_grip_deg, const int16_t move_time_ms, const StageId trace_stage,
    const GraspSupervisorState next_state) noexcept {
  if (!arm_command_sent_) {
    if (guard_ != nullptr) {
      const CollisionReport safety = guard_->check_trajectory(
          *kin_, arm_snapshot.kin_deg, arm_snapshot.gripper.wire_deg, target_kin_deg, target_grip_deg);
      if (!safety.safe) {
        if (metrics_ != nullptr) metrics_->safety_rejections.fetch_add(1, std::memory_order_relaxed);
        emit_trace(now_ns, StageId::kSafetyReject, StatusCode::kSelfCollision,
                   static_cast<double>(safety.zone), safety.min_clearance_m);
        fail(StatusCode::kSelfCollision, now_ns);
        return;
      }
    }
    if (arm_sink_ != nullptr) {
      arm_sink_->send_arm6_wire(kin_to_wire(target_kin_deg, target_grip_deg, move_time_ms));
    }
    arm_command_sent_ = true;
    emit_trace(now_ns, trace_stage, StatusCode::kOk,
               target_kin_deg[0], target_kin_deg[1], target_kin_deg[2], target_grip_deg);
    return;
  }
  // Wait briefly after publishing servo command so state estimator / telemetry can mark motion.
  if (static_cast<int64_t>(state_elapsed_ms) >= cfg_.min_arm_motion_observe_ms &&
      !arm_snapshot.is_moving) {
    enter_state(next_state, now_ns);
  } else if (static_cast<int64_t>(state_elapsed_ms) > cfg_.arm_step_timeout_ms) {
    fail(StatusCode::kTimeout, now_ns);
  }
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
    active_grip_hold_deg_ =
        std::clamp(arm_snapshot.gripper.wire_deg, calib.gripper.min_deg, calib.gripper.max_deg);
  }
  const Eigen::Vector3d& tgt = calib.supervisor.place_target_base_m;
  const double place_yaw = std::atan2(tgt.y(), std::max(kMinBearingDenomM, tgt.x()));
  if (!ik_solver_->plan_safe_grasp(
          arm_snapshot.kin_deg, tgt, place_yaw, active_grip_hold_deg_, active_grip_hold_deg_,
          pregrasp_ik_, grasp_ik_)) {
    fail(StatusCode::kUnreachable, now_ns);
    return;
  }
  enter_state(GraspSupervisorState::kPlacePregrasp, now_ns);
}

void GraspSupervisor::tick(
    const uint64_t now_ns, const ArmConfigurationSnapshot& arm_snapshot,
    const BlockMeasurement3D* latest_measurement, const bool jaws_occupied) noexcept {
  constexpr double kDefaultDtS = 0.02;
  if (kin_ == nullptr || !kin_->initialized() || ik_solver_ == nullptr) {
    return;
  }
  const double dt_s =
      (now_ns > last_tick_ns_) ? static_cast<double>(now_ns - last_tick_ns_) * kNsToSec : kDefaultDtS;
  last_tick_ns_ = now_ns;
  const CalibrationConfig& calib = kin_->calibration();
  const uint64_t elapsed_ms =
      (now_ns >= state_enter_ns_) ? ((now_ns - state_enter_ns_) / kMsToNs) : 0ULL;
  if (check_active_safety_guards(now_ns, elapsed_ms, arm_snapshot, latest_measurement)) return;

  switch (state_) {
    case GraspSupervisorState::kIdle:
    case GraspSupervisorState::kAbandoned:
    case GraspSupervisorState::kFailed:
      return;
    case GraspSupervisorState::kSucceeded:
      if (holding_elevated_ && calib.supervisor.max_elevated_hold_ms > 0 &&
          static_cast<int64_t>(elapsed_ms) >= calib.supervisor.max_elevated_hold_ms) {
        holding_elevated_ = false; enter_state(GraspSupervisorState::kPlacePregrasp, now_ns);
      }
      return;
    case GraspSupervisorState::kAcquireTarget:
      tick_acquire_target(now_ns, elapsed_ms, dt_s, arm_snapshot, latest_measurement);
      return;
    case GraspSupervisorState::kApproachBase:
      tick_approach_base(now_ns, elapsed_ms, dt_s, arm_snapshot, latest_measurement);
      return;
    case GraspSupervisorState::kSettleRemeasure:
      tick_settle_remeasure(now_ns, elapsed_ms, arm_snapshot, latest_measurement);
      return;
    case GraspSupervisorState::kMovePregrasp:
      step_arm_phase(now_ns, elapsed_ms, arm_snapshot, pregrasp_ik_.kin_deg,
                     calib.gripper.open_deg, calib.arm.move_time_ms, StageId::kPregrasp,
                     GraspSupervisorState::kDescendGrasp);
      return;
    case GraspSupervisorState::kDescendGrasp:
      step_arm_phase(now_ns, elapsed_ms, arm_snapshot, grasp_ik_.kin_deg, calib.gripper.open_deg,
                     calib.arm.move_time_ms, StageId::kDescendGrasp, GraspSupervisorState::kCloseGripper);
      return;
    case GraspSupervisorState::kCloseGripper: {
      double cmd_grip_deg = adaptive_close_deg_;
      int16_t cmd_time_ms = static_cast<int16_t>(calib.arm.gripper_time_ms);
      const GripStepAction action = compliant_gripper_.step(
          now_ns, arm_snapshot.is_moving, *kin_, cmd_grip_deg, cmd_time_ms);
      if (action == GripStepAction::kCommandGripper) {
        if (guard_ != nullptr) {
          const CollisionReport safety = guard_->check_trajectory(
              *kin_, arm_snapshot.kin_deg, arm_snapshot.gripper.wire_deg, grasp_ik_.kin_deg,
              cmd_grip_deg);
          if (!safety.safe) {
            if (metrics_ != nullptr) metrics_->safety_rejections.fetch_add(1, std::memory_order_relaxed);
            emit_trace(now_ns, StageId::kSafetyReject, StatusCode::kSelfCollision,
                       static_cast<double>(safety.zone), safety.min_clearance_m);
            fail(StatusCode::kSelfCollision, now_ns);
            return;
          }
        }
        if (arm_sink_ != nullptr) {
          arm_sink_->send_arm6_wire(kin_to_wire(grasp_ik_.kin_deg, cmd_grip_deg, cmd_time_ms));
        }
        emit_trace(now_ns, StageId::kCloseGripper, StatusCode::kOk, cmd_grip_deg,
                   compliant_gripper_.last_load_amps(),
                   static_cast<double>(compliant_gripper_.stop_reason()));
      } else if (action == GripStepAction::kFinished) {
        active_grip_hold_deg_ = compliant_gripper_.hold_deg();
        const GripCloseStopReason rsn = compliant_gripper_.stop_reason();
        if (metrics_ != nullptr &&
            (rsn == GripCloseStopReason::kTargetEffort || rsn == GripCloseStopReason::kStallBackoff)) {
          metrics_->compliant_load_stops.fetch_add(1, std::memory_order_relaxed);
        }
        emit_trace(now_ns, StageId::kCompliantGrip, StatusCode::kOk, active_grip_hold_deg_,
                   compliant_gripper_.contact_deg(), compliant_gripper_.last_load_amps(),
                   static_cast<double>(rsn));
        if (rsn == GripCloseStopReason::kStallBackoff ||
            rsn == GripCloseStopReason::kTelemetryStale) {
          last_error_ = (rsn == GripCloseStopReason::kTelemetryStale)
                            ? StatusCode::kTelemetryStale
                            : StatusCode::kStallAbandon;
          enter_state(GraspSupervisorState::kReleaseAbandon, now_ns);
          return;
        }
        enter_state(GraspSupervisorState::kLift, now_ns);
      } else if (static_cast<int64_t>(elapsed_ms) > cfg_.arm_step_timeout_ms) {
        last_error_ = StatusCode::kTimeout;
        enter_state(GraspSupervisorState::kReleaseAbandon, now_ns);
      }
      return;
    }
    case GraspSupervisorState::kLift:
      step_arm_phase(now_ns, elapsed_ms, arm_snapshot, calib.arm.lift_kin_deg, active_grip_hold_deg_,
                     calib.arm.move_time_ms, StageId::kLift, GraspSupervisorState::kVerifyJaws);
      return;
    case GraspSupervisorState::kVerifyJaws: {
      const bool passed = (!calib.gripper.verify_enabled) || jaws_occupied;
      emit_trace(now_ns, StageId::kVerifyJaws, passed ? StatusCode::kOk : StatusCode::kVerifyFailed,
                 jaws_occupied ? 1.0 : 0.0);
      if (passed) {
        if (metrics_ != nullptr) {
          metrics_->grasp_successes.fetch_add(1, std::memory_order_relaxed);
        }
        if (calib.supervisor.auto_place_after_lift) {
          place_only_ = false;
          emit_trace(now_ns, StageId::kHoldLifted, StatusCode::kOk);
          enter_state(GraspSupervisorState::kHoldLifted, now_ns);
        } else {
          emit_trace(now_ns, StageId::kDone, StatusCode::kOk);
          enter_state(GraspSupervisorState::kSucceeded, now_ns);
        }
      } else {
        last_error_ = StatusCode::kVerifyFailed;
        enter_state(GraspSupervisorState::kLowerAbandon, now_ns);
      }
      return;
    }
    case GraspSupervisorState::kHoldLifted:
      tick_hold_lifted(now_ns, elapsed_ms, arm_snapshot);
      return;
    case GraspSupervisorState::kPlacePregrasp:
      step_arm_phase(now_ns, elapsed_ms, arm_snapshot, pregrasp_ik_.kin_deg, active_grip_hold_deg_,
                     calib.arm.move_time_ms, StageId::kPlacePregrasp, GraspSupervisorState::kPlaceDescend);
      return;
    case GraspSupervisorState::kPlaceDescend:
      step_arm_phase(now_ns, elapsed_ms, arm_snapshot, grasp_ik_.kin_deg, active_grip_hold_deg_,
                     calib.arm.move_time_ms, StageId::kPlaceDescend, GraspSupervisorState::kPlaceRelease);
      return;
    case GraspSupervisorState::kPlaceRelease:
      step_arm_phase(now_ns, elapsed_ms, arm_snapshot, grasp_ik_.kin_deg, calib.gripper.open_deg,
                     calib.arm.gripper_time_ms, StageId::kPlaceRelease, GraspSupervisorState::kReturnHome);
      return;
    case GraspSupervisorState::kReturnHome:
      step_arm_phase(now_ns, elapsed_ms, arm_snapshot, calib.arm.init_kin_deg, calib.gripper.open_deg,
                     calib.arm.move_time_ms, StageId::kReturnHome, GraspSupervisorState::kSucceeded);
      if (state_ == GraspSupervisorState::kSucceeded) {
        emit_trace(now_ns, StageId::kDone, StatusCode::kOk);
      }
      return;
    case GraspSupervisorState::kLowerAbandon:
    case GraspSupervisorState::kReleaseAbandon:
    case GraspSupervisorState::kReleaseRetract:
      tick_release_abandon(now_ns, elapsed_ms, arm_snapshot);
      return;
  }
}

}  // namespace m3pro::core
