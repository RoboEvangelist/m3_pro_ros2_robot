#include "m3pro/core/compliant_gripper.hpp"

#include <algorithm>
#include <cmath>

namespace m3pro::core {

namespace {
constexpr double kMinCommandDeltaDeg = 0.5;
constexpr double kSpringCapEpsDeg = 1e-3;
constexpr double kEffortResetRatio = 0.7;
}  // namespace

void CompliantGripperController::on_direct_load_amps(
    const double amps, const uint64_t now_ns, const CompliantGripperParams& p) noexcept {
  if (!std::isfinite(amps)) return;
  const double clean = std::max(0.0, amps);
  direct_raw_a_ = clean;
  const uint64_t stale_ns = static_cast<uint64_t>(std::max<int64_t>(1, p.telemetry_stale_ms)) * kMsToNs;
  if (last_direct_ns_ == 0 || now_ns < last_direct_ns_ || (now_ns - last_direct_ns_) > stale_ns) {
    direct_load_a_ = clean;
  } else {
    direct_load_a_ = p.load_ema_alpha * clean + (1.0 - p.load_ema_alpha) * direct_load_a_;
  }
  last_direct_ns_ = now_ns;
  ++direct_sample_seq_;
  if (phase_ == Phase::kDone) last_load_a_ = std::max(0.0, direct_load_a_ - direct_tare_a_);
}

void CompliantGripperController::on_rail_power(
    const double rail_voltage_v, const double soc_current_a, const uint64_t now_ns,
    const CompliantGripperParams& p) noexcept {
  if (!std::isfinite(rail_voltage_v) || rail_voltage_v <= 0.0 || p.rail_internal_resistance_ohm <= 0.0) {
    return;
  }
  constexpr double kPreRefVAlpha = 0.30;
  const double clean_soc = (std::isfinite(soc_current_a) && soc_current_a > 0.0) ? soc_current_a : 0.0;
  // Add resistive voltage drop R_rail * I_soc to isolate servo rail sag from compute bursts.
  const double v_comp = rail_voltage_v + p.rail_internal_resistance_ohm * clean_soc;
  const uint64_t stale_ns = static_cast<uint64_t>(std::max<int64_t>(1, p.telemetry_stale_ms)) * kMsToNs;
  if (!has_rail_ref_ && last_rail_ns_ > 0 && now_ns >= last_rail_ns_ && (now_ns - last_rail_ns_) <= stale_ns) {
    latest_comp_v_ = kPreRefVAlpha * v_comp + (1.0 - kPreRefVAlpha) * latest_comp_v_;
  } else {
    latest_comp_v_ = v_comp;
  }
  if (has_rail_ref_) {
    // Convert SoC-compensated voltage droop relative to latched pre-contact voltage into Amps.
    const double inst_a = std::max(0.0, (rail_ref_v_ - v_comp) / p.rail_internal_resistance_ohm);
    sag_raw_a_ = inst_a;
    if (!has_sag_ema_ || now_ns < last_rail_ns_ || (now_ns - last_rail_ns_) > stale_ns) {
      sag_load_a_ = inst_a;
      has_sag_ema_ = true;
    } else {
      sag_load_a_ = p.load_ema_alpha * inst_a + (1.0 - p.load_ema_alpha) * sag_load_a_;
    }
  }
  last_rail_ns_ = now_ns;
  ++rail_sample_seq_;
  if (has_rail_ref_ && phase_ == Phase::kDone) {
    last_load_a_ = std::max(sag_load_a_, std::max(0.0, direct_load_a_ - direct_tare_a_));
  }
}

double CompliantGripperController::live_load_amps(
    const uint64_t now_ns, const CompliantGripperParams& p, double& raw_load_out,
    uint64_t& token_out, bool& fresh_out) const noexcept {
  return active_load_amps(now_ns, p, token_out, raw_load_out, fresh_out);
}

double CompliantGripperController::active_load_amps(
    const uint64_t now_ns, const CompliantGripperParams& p,
    uint64_t& sample_token_out, double& raw_load_out, bool& fresh_out) const noexcept {
  const uint64_t stale_ns = static_cast<uint64_t>(std::max<int64_t>(1, p.telemetry_stale_ms)) * kMsToNs;
  const bool direct_ok = (last_direct_ns_ > 0 && now_ns >= last_direct_ns_ && (now_ns - last_direct_ns_) <= stale_ns);
  const bool sag_ok = (has_rail_ref_ && last_rail_ns_ > 0 && now_ns >= last_rail_ns_ && (now_ns - last_rail_ns_) <= stale_ns);
  fresh_out = direct_ok || sag_ok;
  if (!fresh_out) {
    sample_token_out = 0;
    raw_load_out = 0.0;
    return 0.0;
  }
  const double net_direct_ema = std::max(0.0, direct_load_a_ - direct_tare_a_);
  const double net_direct_raw = std::max(0.0, direct_raw_a_ - direct_tare_a_);
  if (direct_ok && (!sag_ok || net_direct_ema >= sag_load_a_)) {
    sample_token_out = (direct_sample_seq_ << 1U) | 1ULL;
    raw_load_out = net_direct_raw;
    return net_direct_ema;
  }
  sample_token_out = (rail_sample_seq_ << 1U);
  raw_load_out = sag_raw_a_;
  return sag_load_a_;
}

GripTelemetryStatus CompliantGripperController::telemetry_status(
    const uint64_t now_ns, const CompliantGripperParams& p) const noexcept {
  const uint64_t stale_ns =
      static_cast<uint64_t>(std::max<int64_t>(1, p.telemetry_stale_ms)) * kMsToNs;
  const bool d_ok =
      (last_direct_ns_ > 0 && now_ns >= last_direct_ns_ && (now_ns - last_direct_ns_) <= stale_ns);
  const bool r_ok =
      (last_rail_ns_ > 0 && now_ns >= last_rail_ns_ && (now_ns - last_rail_ns_) <= stale_ns);
  if (d_ok && (!r_ok || direct_load_a_ >= sag_load_a_ || last_direct_ns_ >= last_rail_ns_)) {
    return {GripTelemetrySource::kDirectAmps, (now_ns - last_direct_ns_) / kMsToNs, true};
  }
  if (r_ok) {
    return {GripTelemetrySource::kRailSag, (now_ns - last_rail_ns_) / kMsToNs, true};
  }
  if (last_direct_ns_ == 0 && last_rail_ns_ == 0) {
    return GripTelemetryStatus{};
  }
  const bool pick_direct = (last_direct_ns_ >= last_rail_ns_);
  const uint64_t ts = pick_direct ? last_direct_ns_ : last_rail_ns_;
  const uint64_t age = (now_ns >= ts) ? ((now_ns - ts) / kMsToNs) : 0ULL;
  return {pick_direct ? GripTelemetrySource::kDirectAmps : GripTelemetrySource::kRailSag, age, false};
}

GripStepAction CompliantGripperController::apply_relief_stop(
    const uint64_t now_ns, const CompliantGripperParams& p, const double backoff_deg,
    const GripCloseStopReason reason, double& target_grip_deg_out,
    int16_t& move_time_ms_out) noexcept {
  hold_deg_ = std::max(pre_close_deg_, current_deg_ - backoff_deg);
  stop_reason_ = reason;
  phase_ = Phase::kHoldSettle;
  phase_enter_ns_ = now_ns;
  if (std::fabs(hold_deg_ - current_deg_) >= kMinCommandDeltaDeg) {
    current_deg_ = hold_deg_;
    target_grip_deg_out = hold_deg_;
    move_time_ms_out = static_cast<int16_t>(p.step_period_ms);
    return GripStepAction::kCommandGripper;
  }
  return GripStepAction::kWait;
}

void CompliantGripperController::begin(
    const M3ProKinematics& kin, const double measured_width_m,
    const double fallback_close_deg, const uint64_t now_ns) noexcept {
  const CalibrationConfig& cal = kin.calibration();
  const CompliantGripperParams& p = cal.compliant_gripper;
  // Compute fast pre-contact clearance angle and virtual-spring overload limit around target.
  fallback_deg_ = std::clamp(fallback_close_deg, cal.gripper.open_deg, cal.gripper.max_deg);
  contact_deg_ = kin.width_to_contact_deg(measured_width_m);
  pre_close_deg_ = std::clamp(contact_deg_ - p.pre_contact_clearance_deg, cal.gripper.open_deg, fallback_deg_);
  max_target_deg_ = std::max(
      pre_close_deg_,
      std::clamp(contact_deg_ + p.max_compliance_squeeze_deg,
                 cal.gripper.open_deg, cal.gripper.max_close_deg));
  phase_enter_ns_ = now_ns;
  last_step_ns_ = now_ns;
  pre_close_sent_ = false;
  has_rail_ref_ = false;
  has_sag_ema_ = false;
  direct_tare_a_ = 0.0;
  sag_load_a_ = 0.0;
  sag_raw_a_ = 0.0;
  last_load_a_ = 0.0;
  confirm_count_ = 0;
  last_confirm_token_ = 0;
  stop_reason_ = GripCloseStopReason::kNone;
  telemetry_armed_ = p.require_fresh_telemetry;
  current_deg_ = p.enabled ? pre_close_deg_ : fallback_deg_;
  hold_deg_ = current_deg_;
  phase_ = p.enabled ? Phase::kPreClose : Phase::kFallbackWait;
}

GripStepAction CompliantGripperController::step(
    const uint64_t now_ns, const bool arm_or_grip_moving, const M3ProKinematics& kin,
    double& target_grip_deg_out, int16_t& move_time_ms_out) noexcept {
  const CalibrationConfig& cal = kin.calibration();
  const CompliantGripperParams& p = cal.compliant_gripper;
  const uint64_t elapsed_ms = (now_ns >= phase_enter_ns_) ? ((now_ns - phase_enter_ns_) / kMsToNs) : 0ULL;

  switch (phase_) {
    case Phase::kIdle:
    case Phase::kDone:
      return GripStepAction::kFinished;
    case Phase::kFallbackWait:
      if (!pre_close_sent_) {
        pre_close_sent_ = true;
        target_grip_deg_out = fallback_deg_;
        move_time_ms_out = static_cast<int16_t>(cal.arm.gripper_time_ms);
        return GripStepAction::kCommandGripper;
      }
      if (static_cast<int64_t>(elapsed_ms) >= cal.supervisor.min_arm_motion_observe_ms && !arm_or_grip_moving) {
        stop_reason_ = GripCloseStopReason::kDisabledFallback;
        phase_ = Phase::kDone;
        return GripStepAction::kFinished;
      }
      return GripStepAction::kWait;
    case Phase::kPreClose:
      if (!pre_close_sent_) {
        pre_close_sent_ = true;
        target_grip_deg_out = pre_close_deg_;
        move_time_ms_out = static_cast<int16_t>(p.pre_close_time_ms);
        return GripStepAction::kCommandGripper;
      }
      if (static_cast<int64_t>(elapsed_ms) >= (p.pre_close_time_ms + p.step_settle_ms)) {
        constexpr double kMaxTareStallFrac = 0.5;
        const uint64_t stale_ns =
            static_cast<uint64_t>(std::max<int64_t>(1, p.telemetry_stale_ms)) * kMsToNs;
        const bool direct_fresh =
            (last_direct_ns_ > 0 && now_ns >= last_direct_ns_ && (now_ns - last_direct_ns_) <= stale_ns);
        const bool rail_fresh =
            (last_rail_ns_ > 0 && now_ns >= last_rail_ns_ && (now_ns - last_rail_ns_) <= stale_ns);
        direct_tare_a_ =
            direct_fresh ? std::clamp(direct_load_a_, 0.0, kMaxTareStallFrac * p.max_stall_current_a) : 0.0;
        rail_ref_v_ = latest_comp_v_;
        has_rail_ref_ = rail_fresh;
        telemetry_armed_ = p.require_fresh_telemetry || direct_fresh || rail_fresh;
        has_sag_ema_ = false; sag_load_a_ = 0.0; sag_raw_a_ = 0.0; confirm_count_ = 0; last_confirm_token_ = 0;
        last_step_ns_ = now_ns;
        phase_ = Phase::kStepping;
      }
      return GripStepAction::kWait;
    case Phase::kStepping: {
      bool fresh = false;
      uint64_t token = 0;
      double raw_load = 0.0;
      const double load_a = active_load_amps(now_ns, p, token, raw_load, fresh);
      last_load_a_ = fresh ? load_a : 0.0;
      if (fresh) {
        telemetry_armed_ = true;
      } else if (telemetry_armed_) {
        return apply_relief_stop(now_ns, p, p.stall_backoff_deg, GripCloseStopReason::kTelemetryStale,
                                 target_grip_deg_out, move_time_ms_out);
      }
      if (fresh && std::max(load_a, raw_load) >= p.max_stall_current_a) {
        return apply_relief_stop(now_ns, p, p.stall_backoff_deg, GripCloseStopReason::kStallBackoff,
                                 target_grip_deg_out, move_time_ms_out);
      }
      if (fresh && load_a >= p.target_grip_current_a) {
        if (token != last_confirm_token_) { ++confirm_count_; last_confirm_token_ = token; }
        if (confirm_count_ >= p.contact_confirm_samples) {
          return apply_relief_stop(now_ns, p, p.hold_relief_deg, GripCloseStopReason::kTargetEffort,
                                   target_grip_deg_out, move_time_ms_out);
        }
      } else if (fresh && load_a < kEffortResetRatio * p.target_grip_current_a) {
        confirm_count_ = 0;
      }
      const uint64_t step_ms = (now_ns >= last_step_ns_) ? ((now_ns - last_step_ns_) / kMsToNs) : 0ULL;
      if (static_cast<int64_t>(step_ms) >= p.step_period_ms) {
        if (current_deg_ >= max_target_deg_ - kSpringCapEpsDeg) {
          return apply_relief_stop(now_ns, p, p.hold_relief_deg, GripCloseStopReason::kSpringCap,
                                   target_grip_deg_out, move_time_ms_out);
        }
        // Proportional admittance step shrinks smoothly as EMA current nears target_grip_current_a.
        const double ratio = fresh ? std::clamp(load_a / p.target_grip_current_a, 0.0, 1.0) : 0.0;
        const double d_deg = p.min_step_deg + (1.0 - ratio) * (p.nominal_step_deg - p.min_step_deg);
        current_deg_ = std::min(max_target_deg_, current_deg_ + d_deg);
        hold_deg_ = current_deg_;
        last_step_ns_ = now_ns;
        target_grip_deg_out = current_deg_;
        move_time_ms_out = static_cast<int16_t>(p.step_period_ms);
        return GripStepAction::kCommandGripper;
      }
      return GripStepAction::kWait;
    }
    case Phase::kHoldSettle:
      if (static_cast<int64_t>(elapsed_ms) >= p.step_settle_ms && !arm_or_grip_moving) {
        phase_ = Phase::kDone;
        return GripStepAction::kFinished;
      }
      return GripStepAction::kWait;
  }
  return GripStepAction::kWait;
}

}  // namespace m3pro::core
