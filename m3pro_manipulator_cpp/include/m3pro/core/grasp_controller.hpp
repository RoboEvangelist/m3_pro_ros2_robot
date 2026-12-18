#ifndef M3PRO_CORE_GRASP_CONTROLLER_HPP_
#define M3PRO_CORE_GRASP_CONTROLLER_HPP_

#include <array>
#include <cstdint>
#include <memory>
#include <string_view>

#include "m3pro/core/collision_guard.hpp"
#include "m3pro/core/compliant_gripper.hpp"
#include "m3pro/core/fixed_containers.hpp"
#include "m3pro/core/ik_solver.hpp"
#include "m3pro/core/kinematics.hpp"
#include "m3pro/core/observability.hpp"
#include "m3pro/core/perception_types.hpp"
#include "m3pro/core/types.hpp"

namespace m3pro::core {

/// Command sink port publishing wire-format 6-servo frames.
class IArmCommandSink {
 public:
  virtual ~IArmCommandSink() = default;
  virtual void send_arm6_wire(const ServoWireCommand& cmd) noexcept = 0;
};

/// Command sink port publishing base_link planar velocity twists.
class IBaseCommandSink {
 public:
  virtual ~IBaseCommandSink() = default;
  virtual void send_cmd_vel(const Twist2D& twist) noexcept = 0;
};

/// Finite states driving visual target lock, approach, compliant grip, lift, and placement.
enum class GraspSupervisorState : uint8_t {
  kIdle = 0,
  kAcquireTarget,
  kApproachBase,
  kSettleRemeasure,
  kMovePregrasp,
  kDescendGrasp,
  kCloseGripper,
  kLift,
  kVerifyJaws,
  kHoldLifted,
  kPlacePregrasp,
  kPlaceDescend,
  kPlaceRelease,
  kReturnHome,
  kLowerAbandon,
  kReleaseAbandon,
  kReleaseRetract,
  kAbandoned,
  kSucceeded,
  kFailed,
};

/// Convert a GraspSupervisorState enum value to its uppercase diagnostic string.
constexpr std::string_view grasp_state_name(const GraspSupervisorState st) noexcept {
  switch (st) {
    case GraspSupervisorState::kIdle:
      return "IDLE";
    case GraspSupervisorState::kAcquireTarget:
      return "ACQUIRE_TARGET";
    case GraspSupervisorState::kApproachBase:
      return "APPROACH_BASE";
    case GraspSupervisorState::kSettleRemeasure:
      return "SETTLE_REMEASURE";
    case GraspSupervisorState::kMovePregrasp:
      return "MOVE_PREGRASP";
    case GraspSupervisorState::kDescendGrasp:
      return "DESCEND_GRASP";
    case GraspSupervisorState::kCloseGripper:
      return "CLOSE_GRIPPER";
    case GraspSupervisorState::kLift:
      return "LIFT";
    case GraspSupervisorState::kVerifyJaws:
      return "VERIFY_JAWS";
    case GraspSupervisorState::kHoldLifted:
      return "HOLD_LIFTED";
    case GraspSupervisorState::kPlacePregrasp:
      return "PLACE_PREGRASP";
    case GraspSupervisorState::kPlaceDescend:
      return "PLACE_DESCEND";
    case GraspSupervisorState::kPlaceRelease:
      return "PLACE_RELEASE";
    case GraspSupervisorState::kReturnHome:
      return "RETURN_HOME";
    case GraspSupervisorState::kLowerAbandon:
      return "LOWER_ABANDON";
    case GraspSupervisorState::kReleaseAbandon:
      return "RELEASE_ABANDON";
    case GraspSupervisorState::kReleaseRetract:
      return "RELEASE_RETRACT";
    case GraspSupervisorState::kAbandoned:
      return "ABANDONED";
    case GraspSupervisorState::kSucceeded:
      return "SUCCEEDED";
    case GraspSupervisorState::kFailed:
      return "FAILED";
  }
  return "UNKNOWN";
}

/// Map terminal supervisor state and error code to high-level orchestrator outcome.
constexpr std::string_view grasp_outcome_name(
    const GraspSupervisorState st, const StatusCode err) noexcept {
  if (st == GraspSupervisorState::kSucceeded) return "PICKED";
  if (st == GraspSupervisorState::kAbandoned) return "SKIPPED";
  if (st == GraspSupervisorState::kFailed) return "FAULT_HOLD";
  if (st == GraspSupervisorState::kIdle &&
      (err == StatusCode::kAborted || err == StatusCode::kCommandConflict)) return "ESTOP";
  return (st == GraspSupervisorState::kIdle) ? "IDLE" : "ACTIVE";
}

/// Return true when perception and cluster tracking callbacks should search for targets.
constexpr bool grasp_state_uses_target_search(const GraspSupervisorState st) noexcept {
  return st == GraspSupervisorState::kIdle || st == GraspSupervisorState::kAcquireTarget ||
         st == GraspSupervisorState::kApproachBase || st == GraspSupervisorState::kSettleRemeasure ||
         st == GraspSupervisorState::kAbandoned || st == GraspSupervisorState::kSucceeded ||
         st == GraspSupervisorState::kFailed;
}

inline constexpr std::size_t kMaxTargetCooldowns = 8U;  // Ring capacity for abandoned targets.

/// Spatial exclusion entry suppressing re-picks of recently abandoned coordinates.
struct TargetCooldownEntry {
  Eigen::Vector3d pos_base{Eigen::Vector3d::Zero()};  // Abandoned centroid in base_link (m).
  uint64_t expire_ns{0};                              // Monotonic expiry timestamp (ns).
  StatusCode reason{StatusCode::kOk};                 // Failure code causing cooldown.
  bool active{false};
};

/// Runtime supervisor timing, consensus, and retry parameters derived from YAML.
struct GraspSupervisorConfig {
  bool dry_run{true};                         // True suppresses all physical arm/base actuation.
  uint32_t required_consistent_samples{3};    // 3D cluster consensus count before locking IK.
  double sample_spread_tol_m{0.025};          // Max centroid spread across samples (m).
  int64_t settle_hold_ms{400};                // Post-approach dwell time (ms).
  int64_t arm_step_timeout_ms{6000};          // Per-phase arm settle timeout (ms).
  int max_approach_retries{2};                // Re-approach attempts on unreachable settle IK.
  int max_grasp_angle_retries{1};             // Orthogonal wrist-roll retries after stall.
  int64_t min_arm_motion_observe_ms{100};     // Min wait after dispatch before settle check (ms).

  static constexpr GraspSupervisorConfig from_supervisor_params(
      const SupervisorParams& p, const bool is_dry_run) noexcept {
    return GraspSupervisorConfig{
        is_dry_run,
        p.required_consistent_samples,
        p.sample_spread_tol_m,
        p.settle_hold_ms,
        p.arm_step_timeout_ms,
        p.max_approach_retries,
        p.max_grasp_angle_retries,
        p.min_arm_motion_observe_ms,
    };
  }
};

/// Zero-allocation finite-state supervisor orchestrating target lock, approach, grip, and place.
class GraspSupervisor {
 public:
  GraspSupervisor() = default;

  /// Wire kinematic, collision, actuation, trace, and metric dependencies into the supervisor.
  void init(
      std::shared_ptr<const M3ProKinematics> kinematics,
      std::shared_ptr<const GraspIkSolver> ik_solver,
      std::shared_ptr<const CollisionGuard> collision_guard,
      std::shared_ptr<IArmCommandSink> arm_sink,
      std::shared_ptr<IBaseCommandSink> base_sink,
      std::shared_ptr<ITracer> tracer,
      std::shared_ptr<PipelineMetrics> metrics,
      const GraspSupervisorConfig& cfg) noexcept;

  /// Start a new grasp mission targeting target_color (or kAny for any valid block).
  void start_grasp(const ColorId target_color, const uint64_t now_ns) noexcept;
  /// Start placement of a held object using YAML default place_target_base_m coordinates.
  bool start_place_only(const uint64_t now_ns) noexcept;
  /// Start placement of a held object at explicit base_link coordinates [x, y, z] (m).
  bool start_place_at(const Eigen::Vector3d& target_base_m, const uint64_t now_ns) noexcept;
  /// Immediately halt base motion, restore safe posture if observing, and latch kIdle.
  void abort(uint64_t now_ns, StatusCode reason = StatusCode::kAborted) noexcept;
  /// Feed a direct gripper servo load current measurement (A) into compliant closing control.
  void on_load_current_amps(const double amps, const uint64_t now_ns) noexcept;
  /// Feed shared DC rail voltage (V) and Jetson SoC current (A) for indirect sag sensing.
  void on_rail_power_sample(
      const double rail_v, const double soc_a, const uint64_t now_ns) noexcept;
  /// Trigger immediate human-safety jaw release or target abandon on external vicinity veto.
  void on_external_human_veto(
      uint64_t now_ns, const ArmConfigurationSnapshot& arm_snapshot) noexcept;
  /// Advance the supervisor state machine by one periodic control step at now_ns.
  void tick(
      const uint64_t now_ns,
      const ArmConfigurationSnapshot& arm_snapshot,
      const BlockMeasurement3D* latest_measurement,
      const bool jaws_occupied) noexcept;

  GraspSupervisorState state() const noexcept { return state_; }
  ColorId target_color() const noexcept { return target_color_; }
  uint64_t trace_id() const noexcept { return trace_id_; }
  StatusCode last_error() const noexcept { return last_error_; }
  const BlockMeasurement3D& locked_target() const noexcept { return locked_target_; }
  const GraspIkSolution& planned_grasp_ik() const noexcept { return grasp_ik_; }
  const Twist2D& last_cmd_vel() const noexcept { return last_twist_; }
  double active_grip_hold_deg() const noexcept { return active_grip_hold_deg_; }
  double last_load_amps() const noexcept { return compliant_gripper_.last_load_amps(); }
  GripCloseStopReason grip_stop_reason() const noexcept { return compliant_gripper_.stop_reason(); }
  GripTelemetryStatus grip_telemetry_status(const uint64_t now_ns) const noexcept {
    return (kin_ != nullptr && kin_->initialized())
               ? compliant_gripper_.telemetry_status(now_ns, kin_->calibration().compliant_gripper)
               : GripTelemetryStatus{};
  }
  /// Return true when base_link position falls inside an active spatial cooldown disk.
  bool is_target_in_cooldown(const Eigen::Vector3d& pos_base, uint64_t now_ns) const noexcept;
  bool holding_elevated() const noexcept { return holding_elevated_; }
  std::size_t active_angle_index() const noexcept { return active_angle_idx_; }
  uint64_t plan_seq() const noexcept { return plan_seq_; }
  double last_plan_us() const noexcept { return last_plan_us_; }
  double last_spread_mm() const noexcept { return last_spread_mm_; }
  int angle_retries() const noexcept { return grasp_angle_attempt_; }
  int approach_retries() const noexcept { return approach_retries_; }
  bool is_place_only() const noexcept { return place_only_; }
  bool dry_run() const noexcept { return cfg_.dry_run; }
  void set_dry_run(const bool dry_run) noexcept { cfg_.dry_run = dry_run; }
  /// Return true when dry_run is false and physical arm or base actuation is active.
  bool owns_actuation() const noexcept {
    return !cfg_.dry_run &&
           ((state_ != GraspSupervisorState::kIdle && state_ != GraspSupervisorState::kAbandoned &&
             state_ != GraspSupervisorState::kSucceeded && state_ != GraspSupervisorState::kFailed) ||
            holding_elevated_);
  }

 private:
  void emit_trace(
      const uint64_t now_ns,
      const StageId stage,
      const StatusCode status,
      const double v0 = 0.0,
      const double v1 = 0.0,
      const double v2 = 0.0,
      const double v3 = 0.0) noexcept;
  void enter_state(const GraspSupervisorState next, const uint64_t now_ns) noexcept;
  void record_target_cooldown(const uint64_t now_ns) noexcept;
  void on_enter_safety_guard_state(GraspSupervisorState next) noexcept;
  bool veto_human_locked_target(uint64_t now_ns) noexcept;
  bool check_active_safety_guards(
      uint64_t now_ns, uint64_t elapsed_ms, const ArmConfigurationSnapshot& arm_snapshot,
      const BlockMeasurement3D* latest_measurement) noexcept;
  void fail(const StatusCode code, const uint64_t now_ns) noexcept;
  void abandon(const StatusCode code, const uint64_t now_ns) noexcept;
  void stop_base() noexcept;
  void restore_init_if_observing() noexcept;
  bool collect_consistent_sample(
      const BlockMeasurement3D* meas, BlockMeasurement3D& avg_out) noexcept;
  bool try_lock_and_plan(
      const uint64_t now_ns,
      const ArmConfigurationSnapshot& arm_snapshot,
      const BlockMeasurement3D* latest_measurement,
      bool& reachable_out) noexcept;
  Twist2D compute_approach_twist(
      const BlockMeasurement3D& meas, const double dt_s) const noexcept;
  void tick_acquire_target(
      uint64_t now_ns, uint64_t state_elapsed_ms, double dt_s,
      const ArmConfigurationSnapshot& arm_snapshot,
      const BlockMeasurement3D* latest_measurement) noexcept;
  void tick_approach_base(
      const uint64_t now_ns,
      const uint64_t state_elapsed_ms,
      const double dt_s,
      const ArmConfigurationSnapshot& arm_snapshot,
      const BlockMeasurement3D* latest_measurement) noexcept;
  void tick_hold_lifted(
      const uint64_t now_ns,
      const uint64_t state_elapsed_ms,
      const ArmConfigurationSnapshot& arm_snapshot) noexcept;
  void tick_settle_remeasure(
      const uint64_t now_ns,
      const uint64_t state_elapsed_ms,
      const ArmConfigurationSnapshot& arm_snapshot,
      const BlockMeasurement3D* latest_measurement) noexcept;
  void tick_release_abandon(
      const uint64_t now_ns,
      const uint64_t state_elapsed_ms,
      const ArmConfigurationSnapshot& arm_snapshot) noexcept;
  void step_arm_phase(
      const uint64_t now_ns,
      const uint64_t state_elapsed_ms,
      const ArmConfigurationSnapshot& arm_snapshot,
      const JointArray5& target_kin_deg,
      const double target_grip_deg,
      const int16_t move_time_ms,
      const StageId trace_stage,
      const GraspSupervisorState next_state) noexcept;

  // Injected kinematic, collision, actuation, trace, and metric subsystems.
  std::shared_ptr<const M3ProKinematics> kin_{};
  std::shared_ptr<const GraspIkSolver> ik_solver_{};
  std::shared_ptr<const CollisionGuard> guard_{};
  std::shared_ptr<IArmCommandSink> arm_sink_{};
  std::shared_ptr<IBaseCommandSink> base_sink_{};
  std::shared_ptr<ITracer> tracer_{};
  std::shared_ptr<PipelineMetrics> metrics_{};
  GraspSupervisorConfig cfg_{};

  // Finite-state mission progression, trace correlation, and retry state.
  GraspSupervisorState state_{GraspSupervisorState::kIdle};
  ColorId target_color_{ColorId::kAny};
  uint64_t trace_id_{0};
  uint32_t trace_seq_{0};
  StatusCode last_error_{StatusCode::kOk};
  uint64_t state_enter_ns_{0};
  uint64_t last_tick_ns_{0};
  uint64_t last_valid_meas_ns_{0};
  uint64_t last_sample_stamp_ns_{0};
  int approach_retries_{0};
  bool arm_command_sent_{false};
  bool approach_observe_sent_{false};
  bool place_only_{false};
  bool has_custom_place_target_{false};
  Eigen::Vector3d custom_place_target_base_m_{Eigen::Vector3d::Zero()};
  double adaptive_close_deg_{142.0};
  double active_grip_hold_deg_{142.0};
  double effective_grasp_width_m_{0.035};
  std::size_t active_angle_idx_{0};
  int grasp_angle_attempt_{0};
  uint32_t lift_overload_count_{0};
  uint64_t last_guard_token_{0};
  JointArray5 release_pose_kin_deg_{kDefaultInitKinDeg};
  // Planning telemetry, cooldown ring buffer, compliant grip controller, and locked target.
  uint64_t plan_seq_{0};
  double last_plan_us_{0.0};
  double last_spread_mm_{0.0};
  bool holding_elevated_{false};
  std::size_t cooldown_write_idx_{0};
  std::array<TargetCooldownEntry, kMaxTargetCooldowns> cooldowns_{};
  CompliantGripperController compliant_gripper_{};
  FixedVec<BlockMeasurement3D, 8> sample_buf_{};
  BlockMeasurement3D locked_target_{};
  GraspIkSolution pregrasp_ik_{};
  GraspIkSolution grasp_ik_{};
  Twist2D last_twist_{};
};

}  // namespace m3pro::core

#endif  // M3PRO_CORE_GRASP_CONTROLLER_HPP_
