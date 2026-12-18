#ifndef M3PRO_CORE_ARM_STATE_ESTIMATOR_HPP_
#define M3PRO_CORE_ARM_STATE_ESTIMATOR_HPP_

#include <cstdint>
#include <memory>

#include "m3pro/core/kinematics.hpp"
#include "m3pro/core/types.hpp"

namespace m3pro::core {

/**
 *  Slew-rate feedforward + MCU hardware readback observer producing synchronized FK snapshots
 *  of arm joints, gripper aperture, EE TCP pose, and wrist camera optical pose.
 */
class ArmStateEstimator {
 public:
  /** Construct an uninitialized state estimator until init() is called. */
  ArmStateEstimator() = default;

  /**
   *  Reset estimator posture to calibrated arm.init_kin_deg and open gripper at startup.
   *  @param  kinematics  Initialized M3ProKinematics model.
   *  @param  now_ns      Initial monotonic timestamp in nanoseconds.
   */
  void init(std::shared_ptr<const M3ProKinematics> kinematics, const uint64_t now_ns) noexcept;

  /**
   *  Update linear feedforward slew targets upon receiving a 6-servo /arm6_joints packet.
   *  @param  wire    Dispatched or observed wire command (arm1..5 + gripper6).
   *  @param  now_ns  Command timestamp in nanoseconds.
   */
  void on_arm6_wire_command(const ServoWireCommand& wire, const uint64_t now_ns) noexcept;

  /**
   *  Update an individual joint/gripper feedforward target from /arm_joint packets.
   *  @param  cmd     Single servo target ID, wire angle (deg), and move time (ms).
   *  @param  now_ns  Command timestamp in nanoseconds.
   */
  void on_single_servo_wire_command(
      const SingleServoWireCommand& cmd, const uint64_t now_ns) noexcept;

  /**
   *  Synchronize estimator state directly with live MCU hardware encoder feedback.
   *  @param  measured_kin_deg      Measured arm joint angles [j1..j5] (deg).
   *  @param  measured_gripper_deg  Measured gripper wire angle (deg).
   *  @param  now_ns                Readback timestamp in nanoseconds.
   */
  void on_hardware_readback(
      const JointArray5& measured_kin_deg,
      const double measured_gripper_deg,
      const uint64_t now_ns) noexcept;

  /**
   *  Update optical jaw occupancy flag reported by post-lift verification.
   *  @param  detected  True when verified object points lie inside the closed jaw volume.
   */
  void set_object_detected_in_jaws(const bool detected) noexcept { object_in_jaws_ = detected; }

  /**
   *  Sample current interpolated arm/gripper state and compute FK poses at now_ns.
   *  @param  now_ns  Query monotonic timestamp in nanoseconds.
   *  @param  out     Populated ArmConfigurationSnapshot with TCP and camera optical poses.
   *  @return True if initialized and FK succeeded, false otherwise.
   */
  bool snapshot(const uint64_t now_ns, ArmConfigurationSnapshot& out) const noexcept;

 private:
  /** Interpolate feedforward motion profile and compute joint velocities at now_ns. */
  void advance_internal(
      const uint64_t now_ns,
      JointArray5& cur_kin,
      double& cur_grip,
      JointArray5& vel_deg_s,
      bool& arm_moving,
      bool& grip_moving) const noexcept;

  // Shared kinematic solver and calibration parameters.
  std::shared_ptr<const M3ProKinematics> kin_{};
  // Feedforward start and target arm configurations (deg).
  JointArray5 start_kin_deg_{90.0, 130.0, 0.0, 5.0, 90.0};
  JointArray5 target_kin_deg_{90.0, 130.0, 0.0, 5.0, 90.0};
  // Feedforward start and target gripper wire angles (deg).
  double start_gripper_deg_{30.0};
  double target_gripper_deg_{30.0};
  // Most recent wire packet observed.
  ServoWireCommand last_wire_{};
  // Motion slew window start timestamps and clamped durations (ns).
  uint64_t move_start_ns_{0};
  uint64_t move_duration_ns_{0};
  uint64_t grip_start_ns_{0};
  uint64_t grip_duration_ns_{0};
  // Live MCU readback latch, timestamp (ns), and measured joint angles (deg).
  bool has_hw_readback_{false};
  uint64_t hw_readback_ns_{0};
  JointArray5 hw_kin_deg_{90.0, 130.0, 0.0, 5.0, 90.0};
  double hw_gripper_deg_{30.0};
  // Cached post-lift jaw occupancy verification flag.
  bool object_in_jaws_{false};
};

}  // namespace m3pro::core

#endif  // M3PRO_CORE_ARM_STATE_ESTIMATOR_HPP_
