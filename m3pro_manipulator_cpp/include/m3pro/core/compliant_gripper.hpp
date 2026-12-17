#ifndef M3PRO_CORE_COMPLIANT_GRIPPER_HPP_
#define M3PRO_CORE_COMPLIANT_GRIPPER_HPP_

#include <cstdint>
#include <string_view>

#include "m3pro/core/calibration.hpp"
#include "m3pro/core/kinematics.hpp"

namespace m3pro::core {

enum class GripCloseStopReason : uint8_t {
  kNone = 0,
  kDisabledFallback,
  kSpringCap,
  kTargetEffort,
  kStallBackoff,
  kTelemetryStale,
};

enum class GripTelemetrySource : uint8_t {
  kNone = 0,
  kDirectAmps,
  kRailSag,
};

constexpr std::string_view grip_telemetry_source_name(const GripTelemetrySource s) noexcept {
  switch (s) {
    case GripTelemetrySource::kNone: return "none";
    case GripTelemetrySource::kDirectAmps: return "direct_amps";
    case GripTelemetrySource::kRailSag: return "ina3221_sag";
  }
  return "none";
}

struct GripTelemetryStatus {
  GripTelemetrySource source{GripTelemetrySource::kNone};
  uint64_t age_ms{0};
  bool fresh{false};
};

constexpr std::string_view grip_stop_reason_name(const GripCloseStopReason r) noexcept {
  switch (r) {
    case GripCloseStopReason::kNone:
      return "NONE";
    case GripCloseStopReason::kDisabledFallback:
      return "FALLBACK";
    case GripCloseStopReason::kSpringCap:
      return "SPRING_CAP";
    case GripCloseStopReason::kTargetEffort:
      return "TARGET_EFFORT";
    case GripCloseStopReason::kStallBackoff:
      return "STALL_BACKOFF";
    case GripCloseStopReason::kTelemetryStale:
      return "TELEMETRY_STALE";
  }
  return "UNKNOWN";
}

enum class GripStepAction : uint8_t {
  kWait = 0,
  kCommandGripper,
  kFinished,
};

// Zero-allocation admittance + virtual-spring gripper closer using load current or rail-sag feedback.
class CompliantGripperController {
 public:
  CompliantGripperController() = default;

  void on_direct_load_amps(
      const double amps, const uint64_t now_ns, const CompliantGripperParams& p) noexcept;

  // Cancels SoC current draw (V_comp = V_rail + R_rail * I_soc) to isolate servo load sag.
  void on_rail_power(
      const double rail_voltage_v, const double soc_current_a, const uint64_t now_ns,
      const CompliantGripperParams& p) noexcept;

  void begin(
      const M3ProKinematics& kin,
      const double measured_width_m,
      const double fallback_close_deg,
      const uint64_t now_ns) noexcept;

  GripStepAction step(
      const uint64_t now_ns,
      const bool arm_or_grip_moving,
      const M3ProKinematics& kin,
      double& target_grip_deg_out,
      int16_t& move_time_ms_out) noexcept;

  double hold_deg() const noexcept { return hold_deg_; }
  double contact_deg() const noexcept { return contact_deg_; }
  double pre_close_deg() const noexcept { return pre_close_deg_; }
  double max_target_deg() const noexcept { return max_target_deg_; }
  double last_load_amps() const noexcept { return last_load_a_; }
  double live_load_amps(
      uint64_t now_ns, const CompliantGripperParams& p, double& raw_load_out,
      uint64_t& token_out, bool& fresh_out) const noexcept;
  GripCloseStopReason stop_reason() const noexcept { return stop_reason_; }
  GripTelemetryStatus telemetry_status(
      uint64_t now_ns, const CompliantGripperParams& p) const noexcept;

 private:
  enum class Phase : uint8_t {
    kIdle = 0,
    kFallbackWait,
    kPreClose,
    kStepping,
    kHoldSettle,
    kDone,
  };

  double active_load_amps(
      const uint64_t now_ns, const CompliantGripperParams& p,
      uint64_t& sample_token_out, double& raw_load_out, bool& fresh_out) const noexcept;
  GripStepAction apply_relief_stop(
      const uint64_t now_ns, const CompliantGripperParams& p, const double backoff_deg,
      const GripCloseStopReason reason, double& target_grip_deg_out,
      int16_t& move_time_ms_out) noexcept;

  Phase phase_{Phase::kIdle};
  GripCloseStopReason stop_reason_{GripCloseStopReason::kNone};
  double contact_deg_{142.0};
  double pre_close_deg_{136.0};
  double max_target_deg_{142.0};
  double current_deg_{30.0};
  double hold_deg_{142.0};
  double fallback_deg_{142.0};

  uint64_t phase_enter_ns_{0};
  uint64_t last_step_ns_{0};
  bool pre_close_sent_{false};

  double direct_load_a_{0.0};
  double direct_raw_a_{0.0};
  double direct_tare_a_{0.0};
  uint64_t last_direct_ns_{0};
  uint64_t direct_sample_seq_{0};

  double latest_comp_v_{0.0};
  double rail_ref_v_{0.0};
  double sag_load_a_{0.0};
  double sag_raw_a_{0.0};
  uint64_t last_rail_ns_{0};
  uint64_t rail_sample_seq_{0};
  bool has_rail_ref_{false};
  bool has_sag_ema_{false};
  bool telemetry_armed_{false};

  double last_load_a_{0.0};
  uint32_t confirm_count_{0};
  uint64_t last_confirm_token_{0};
};

}  // namespace m3pro::core

#endif  // M3PRO_CORE_COMPLIANT_GRIPPER_HPP_
