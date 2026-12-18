#ifndef M3PRO_CORE_COMPLIANT_GRIPPER_HPP_
#define M3PRO_CORE_COMPLIANT_GRIPPER_HPP_

#include <cstdint>
#include <string_view>

#include "m3pro/core/calibration.hpp"
#include "m3pro/core/kinematics.hpp"

namespace m3pro::core {

/**
 *  Terminal condition explaining why compliant gripper closing stopped squeezing.
 */
enum class GripCloseStopReason : uint8_t {
  kNone = 0,
  kDisabledFallback,
  kSpringCap,
  kTargetEffort,
  kStallBackoff,
  kTelemetryStale,
};

/**
 *  Active physical telemetry path estimating external servo torque/load.
 */
enum class GripTelemetrySource : uint8_t {
  kNone = 0,
  kDirectAmps,
  kRailSag,
};

/**
 *  Convert a GripTelemetrySource enum to its JSON diagnostic string label.
 *  @param  s  Telemetry source enum value.
 *  @return Null-terminated identifier string.
 */
constexpr std::string_view grip_telemetry_source_name(const GripTelemetrySource s) noexcept {
  switch (s) {
    case GripTelemetrySource::kNone: return "none";
    case GripTelemetrySource::kDirectAmps: return "direct_amps";
    case GripTelemetrySource::kRailSag: return "ina3221_sag";
  }
  return "none";
}

/**
 *  Diagnostic summary indicating which current/sag source is active and whether it is fresh.
 */
struct GripTelemetryStatus {
  // Selected telemetry source (direct servo Amps or SoC-compensated rail sag).
  GripTelemetrySource source{GripTelemetrySource::kNone};
  // Elapsed time (ms) since the latest valid telemetry sample.
  uint64_t age_ms{0};
  // True if age_ms is within compliant_gripper.telemetry_stale_ms.
  bool fresh{false};
};

/**
 *  Convert a GripCloseStopReason enum value into an uppercase status string.
 *  @param  r  Stop reason enum value.
 *  @return Null-terminated label string.
 */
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

/**
 *  Command decision returned by CompliantGripperController::step().
 */
enum class GripStepAction : uint8_t {
  kWait = 0,
  kCommandGripper,
  kFinished,
};

/**
 *  Zero-allocation admittance + virtual-spring compliant gripper controller.
 *  Prevents crushing delicate objects or gear-clacking stalls by stepping closure smoothly
 *  and halting (with optional relief) once SoC-compensated load current confirms firm contact.
 */
class CompliantGripperController {
 public:
  /** Construct idle compliant gripper controller. */
  CompliantGripperController() = default;

  /**
   *  Ingest a direct servo current reading (A) and update tare/EMA estimates.
   *  @param  amps    Measured gripper servo current in amperes.
   *  @param  now_ns  Sample arrival monotonic timestamp in nanoseconds.
   *  @param  p       Compliant gripper tuning thresholds.
   */
  void on_direct_load_amps(
      const double amps, const uint64_t now_ns, const CompliantGripperParams& p) noexcept;

  /**
   *  Cancel compute SoC current draw (V_comp = V_rail + R_rail * I_soc) to isolate servo
   *  current sag on the shared DC power bus.
   *  @param  rail_voltage_v  Measured DC bus voltage in volts.
   *  @param  soc_current_a   Measured Jetson SoC current draw in amperes.
   *  @param  now_ns          Sample arrival monotonic timestamp in nanoseconds.
   *  @param  p               Compliant gripper tuning thresholds including rail resistance (Ohm).
   */
  void on_rail_power(
      const double rail_voltage_v, const double soc_current_a, const uint64_t now_ns,
      const CompliantGripperParams& p) noexcept;

  /**
   *  Initialize compliant closing sweep from measured target width and fallback angle.
   *  @param  kin                  Initialized kinematics mapping object width (m) to wire deg.
   *  @param  measured_width_m     Estimated span across jaws in meters.
   *  @param  fallback_close_deg   Nominal close angle (deg) used if compliant control is off.
   *  @param  now_ns               Mission transition monotonic timestamp in nanoseconds.
   */
  void begin(
      const M3ProKinematics& kin,
      const double measured_width_m,
      const double fallback_close_deg,
      const uint64_t now_ns) noexcept;

  /**
   *  Advance compliant closing state machine and emit the next incremental gripper command.
   *  @param  now_ns               Current monotonic timestamp in nanoseconds.
   *  @param  arm_or_grip_moving   True when state estimator indicates servo motion is active.
   *  @param  kin                  Initialized kinematics supplying gripper calibration.
   *  @param  target_grip_deg_out  Output servo wire angle target (deg) when kCommandGripper.
   *  @param  move_time_ms_out     Output wire duration (ms) when kCommandGripper.
   *  @return kWait, kCommandGripper (publish wire frame), or kFinished (lift/abandon decision).
   */
  GripStepAction step(
      const uint64_t now_ns,
      const bool arm_or_grip_moving,
      const M3ProKinematics& kin,
      double& target_grip_deg_out,
      int16_t& move_time_ms_out) noexcept;

  /// Accessors for latched hold angle (deg), contact geometry, EMA load (A), and stop reason.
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
  /** Internal stepping phases from fast pre-close to incremental virtual-spring contact. */
  enum class Phase : uint8_t {
    kIdle = 0,
    kFallbackWait,
    kPreClose,
    kStepping,
    kHoldSettle,
    kDone,
  };

  /** Resolve freshest direct or rail-sag current estimate in amperes. */
  double active_load_amps(
      const uint64_t now_ns, const CompliantGripperParams& p,
      uint64_t& sample_token_out, double& raw_load_out, bool& fresh_out) const noexcept;

  /** Latch relieved/backed-off hold angle and enter kHoldSettle before declaring kFinished. */
  GripStepAction apply_relief_stop(
      const uint64_t now_ns, const CompliantGripperParams& p, const double backoff_deg,
      const GripCloseStopReason reason, double& target_grip_deg_out,
      int16_t& move_time_ms_out) noexcept;

  // Active phase, terminal reason, and geometric sweep targets (deg).
  Phase phase_{Phase::kIdle};
  GripCloseStopReason stop_reason_{GripCloseStopReason::kNone};
  double contact_deg_{142.0};
  double pre_close_deg_{136.0};
  double max_target_deg_{142.0};
  double current_deg_{30.0};
  double hold_deg_{142.0};
  double fallback_deg_{142.0};

  // Phase entry timing and pre-close completion state (ns).
  uint64_t phase_enter_ns_{0};
  uint64_t last_step_ns_{0};
  bool pre_close_sent_{false};

  // Direct servo current estimator state (Amps, ns).
  double direct_load_a_{0.0};
  double direct_raw_a_{0.0};
  double direct_tare_a_{0.0};
  uint64_t last_direct_ns_{0};
  uint64_t direct_sample_seq_{0};

  // Shared-rail INA3221 SoC-compensated sag estimator state (Volts, Amps, ns).
  double latest_comp_v_{0.0};
  double rail_ref_v_{0.0};
  double sag_load_a_{0.0};
  double sag_raw_a_{0.0};
  uint64_t last_rail_ns_{0};
  uint64_t rail_sample_seq_{0};
  bool has_rail_ref_{false};
  bool has_sag_ema_{false};
  bool telemetry_armed_{false};

  // Latest active load reading (A) and debounced threshold confirmation counter.
  double last_load_a_{0.0};
  uint32_t confirm_count_{0};
  uint64_t last_confirm_token_{0};
};

}  // namespace m3pro::core

#endif  // M3PRO_CORE_COMPLIANT_GRIPPER_HPP_
