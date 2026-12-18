#include "m3pro/core/arm_state_estimator.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace m3pro::core {

namespace {

constexpr uint64_t compute_move_ns(
    const double delta_deg, const int16_t cmd_time_ms, const double slew_deg_s) noexcept {
  constexpr double kDeadbandDeltaDeg = 0.25;
  constexpr double kMinCmdDurationMs = 50.0;
  if (delta_deg <= kDeadbandDeltaDeg) {
    return 0ULL;
  }
  // Hardware move finishes at the slower of commanded duration or physical slew rate limit.
  const double cmd_ms = std::max(kMinCmdDurationMs, static_cast<double>(cmd_time_ms));
  return static_cast<uint64_t>(std::max(cmd_ms, (delta_deg / slew_deg_s) * kSecToMs) *
                               static_cast<double>(kMsToNs));
}

void eval_scalar_axis(
    const uint64_t now_ns, const uint64_t start_ns, const uint64_t dur_ns, const uint64_t settle_ns,
    const double start_val, const double target_val, double& out_val, bool& moving) noexcept {
  if (dur_ns == 0 || now_ns <= start_ns) {
    out_val = (dur_ns == 0) ? target_val : start_val;
    moving = (dur_ns > 0);
    return;
  }
  const uint64_t elapsed = now_ns - start_ns;
  if (elapsed >= dur_ns) {
    out_val = target_val;
    moving = (elapsed < dur_ns + settle_ns);
    return;
  }
  const double alpha = static_cast<double>(elapsed) / static_cast<double>(dur_ns);
  out_val = start_val + alpha * (target_val - start_val);
  moving = true;
}

}  // namespace

void ArmStateEstimator::init(
    std::shared_ptr<const M3ProKinematics> kinematics, const uint64_t now_ns) noexcept {
  kin_ = std::move(kinematics);
  if (kin_ != nullptr && kin_->initialized()) {
    start_kin_deg_ = kin_->calibration().arm.init_kin_deg;
    target_kin_deg_ = start_kin_deg_;
    start_gripper_deg_ = kin_->calibration().gripper.open_deg;
    target_gripper_deg_ = start_gripper_deg_;
    last_wire_ = kin_to_wire(target_kin_deg_, target_gripper_deg_, kin_->calibration().arm.move_time_ms);
  }
  move_start_ns_ = now_ns;
  move_duration_ns_ = 0;
  grip_start_ns_ = now_ns;
  grip_duration_ns_ = 0;
  has_hw_readback_ = false;
  hw_readback_ns_ = 0;
  object_in_jaws_ = false;
}

void ArmStateEstimator::advance_internal(
    const uint64_t now_ns, JointArray5& cur_kin, double& cur_grip,
    JointArray5& vel_deg_s, bool& arm_moving, bool& grip_moving) const noexcept {
  constexpr double kHwArmMovingTolDeg = 1.5;
  constexpr double kHwGripperMovingTolDeg = 2.0;
  vel_deg_s.fill(0.0);
  // Prefer fresh closed-loop hardware servo feedback; fall back to slew model if >1 s stale.
  constexpr uint64_t kHwStaleNs = kSecToNs;
  if (has_hw_readback_ && now_ns >= hw_readback_ns_ && (now_ns - hw_readback_ns_) <= kHwStaleNs) {
    cur_kin = hw_kin_deg_;
    cur_grip = hw_gripper_deg_;
    arm_moving = false;
    for (std::size_t i = 0; i < kNumArmJoints; ++i) {
      arm_moving = arm_moving || (std::fabs(target_kin_deg_[i] - cur_kin[i]) > kHwArmMovingTolDeg);
    }
    grip_moving = (std::fabs(target_gripper_deg_ - cur_grip) > kHwGripperMovingTolDeg);
    return;
  }

  const uint64_t settle_ns =
      static_cast<uint64_t>(std::max<int64_t>(0, kin_->calibration().arm.settle_margin_ms)) *
      kMsToNs;
  arm_moving = false;
  const bool in_ramp =
      (move_duration_ns_ > 0 && now_ns > move_start_ns_ && (now_ns - move_start_ns_) < move_duration_ns_);
  const double dur_s = in_ramp ? (static_cast<double>(move_duration_ns_) * kNsToSec) : 1.0;

  for (std::size_t i = 0; i < kNumArmJoints; ++i) {
    bool j_moving = false;
    eval_scalar_axis(now_ns, move_start_ns_, move_duration_ns_, settle_ns,
                     start_kin_deg_[i], target_kin_deg_[i], cur_kin[i], j_moving);
    arm_moving = arm_moving || j_moving;
    if (in_ramp) {
      vel_deg_s[i] = (target_kin_deg_[i] - start_kin_deg_[i]) / dur_s;
    }
  }
  eval_scalar_axis(now_ns, grip_start_ns_, grip_duration_ns_, settle_ns,
                   start_gripper_deg_, target_gripper_deg_, cur_grip, grip_moving);
}

void ArmStateEstimator::on_arm6_wire_command(
    const ServoWireCommand& wire, const uint64_t now_ns) noexcept {
  if (kin_ == nullptr || !kin_->initialized()) {
    return;
  }
  JointArray5 cur_kin{}, vel{};
  double cur_grip = start_gripper_deg_;
  bool arm_m = false, grip_m = false;
  // Re-anchor slew starting point from current continuous state so back-to-back commands stay C0.
  advance_internal(now_ns, cur_kin, cur_grip, vel, arm_m, grip_m);

  const JointArray5 next_kin = wire_to_kin_deg(wire);
  const double next_grip = static_cast<double>(wire.joints_deg[kGripperWireIndex]);
  double max_arm_delta = 0.0;
  for (std::size_t i = 0; i < kNumArmJoints; ++i) {
    max_arm_delta = std::max(max_arm_delta, std::fabs(next_kin[i] - cur_kin[i]));
  }
  const double slew = kin_->calibration().arm.max_slew_deg_per_sec;
  start_kin_deg_ = cur_kin;
  target_kin_deg_ = next_kin;
  move_start_ns_ = now_ns;
  move_duration_ns_ = compute_move_ns(max_arm_delta, wire.time_ms, slew);
  start_gripper_deg_ = cur_grip;
  target_gripper_deg_ = next_grip;
  grip_start_ns_ = now_ns;
  grip_duration_ns_ = compute_move_ns(std::fabs(next_grip - cur_grip), wire.time_ms, slew);
  last_wire_ = wire;
}

void ArmStateEstimator::on_single_servo_wire_command(
    const SingleServoWireCommand& cmd, const uint64_t now_ns) noexcept {
  if (kin_ == nullptr || !kin_->initialized() || cmd.id < kMinServoId || cmd.id > kNumWireServos) {
    return;
  }
  JointArray5 cur_kin{}, vel{};
  double cur_grip = start_gripper_deg_;
  bool arm_m = false, grip_m = false;
  // Re-anchor slew starting point from current continuous state so back-to-back commands stay C0.
  advance_internal(now_ns, cur_kin, cur_grip, vel, arm_m, grip_m);

  const double slew = kin_->calibration().arm.max_slew_deg_per_sec;
  if (cmd.id == kGripperServoId) {
    const double next_grip = static_cast<double>(cmd.joint_deg);
    start_gripper_deg_ = cur_grip;
    target_gripper_deg_ = next_grip;
    grip_start_ns_ = now_ns;
    grip_duration_ns_ = compute_move_ns(std::fabs(next_grip - cur_grip), cmd.time_ms, slew);
    last_wire_.joints_deg[kGripperWireIndex] = cmd.joint_deg;
    last_wire_.time_ms = cmd.time_ms;
    return;
  }
  const std::size_t idx = static_cast<std::size_t>(cmd.id - kMinServoId);
  // Servo ID 1 (idx 0) uses mirrored wire angles (180 - deg) in hardware.
  const double next_val = (idx == 0) ? (kHalfTurnDeg - static_cast<double>(cmd.joint_deg))
                                     : static_cast<double>(cmd.joint_deg);
  start_kin_deg_ = cur_kin;
  target_kin_deg_ = cur_kin;
  target_kin_deg_[idx] = next_val;
  move_start_ns_ = now_ns;
  move_duration_ns_ = compute_move_ns(std::fabs(next_val - cur_kin[idx]), cmd.time_ms, slew);
  last_wire_.joints_deg[idx] = cmd.joint_deg;
  last_wire_.time_ms = cmd.time_ms;
}

void ArmStateEstimator::on_hardware_readback(
    const JointArray5& measured_kin_deg, const double measured_gripper_deg,
    const uint64_t now_ns) noexcept {
  hw_kin_deg_ = measured_kin_deg;
  hw_gripper_deg_ = measured_gripper_deg;
  hw_readback_ns_ = now_ns;
  has_hw_readback_ = true;
}

bool ArmStateEstimator::snapshot(const uint64_t now_ns, ArmConfigurationSnapshot& out) const noexcept {
  if (kin_ == nullptr || !kin_->initialized()) {
    return false;
  }
  JointArray5 cur_kin{}, vel{};
  double cur_grip = kDefaultGripperOpenWireDeg;
  bool arm_m = false, grip_m = false;
  // Re-anchor slew starting point from current continuous state so back-to-back commands stay C0.
  advance_internal(now_ns, cur_kin, cur_grip, vel, arm_m, grip_m);

  const JointArray5 urdf_rad = kin_deg_to_urdf_rad(cur_kin);
  ArmFkResult fk;
  if (!kin_->forward_kinematics(urdf_rad, fk)) {
    return false;
  }
  out = ArmConfigurationSnapshot{
      cur_kin, urdf_rad, vel, last_wire_,
      kin_->gripper_deg_to_feedback(cur_grip, grip_m, object_in_jaws_),
      fk.gripping_base, fk.cam_optical_base, fk.jaw_center_base, fk.jaw_axis_base,
      arm_m || grip_m, has_hw_readback_, now_ns};
  return true;
}

}  // namespace m3pro::core
