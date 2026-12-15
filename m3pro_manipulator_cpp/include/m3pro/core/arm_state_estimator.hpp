#ifndef M3PRO_CORE_ARM_STATE_ESTIMATOR_HPP_
#define M3PRO_CORE_ARM_STATE_ESTIMATOR_HPP_

#include <cstdint>
#include <memory>

#include "m3pro/core/kinematics.hpp"
#include "m3pro/core/types.hpp"

namespace m3pro::core {

class ArmStateEstimator {
 public:
  ArmStateEstimator() = default;

  void init(std::shared_ptr<const M3ProKinematics> kinematics, const uint64_t now_ns) noexcept;

  void on_arm6_wire_command(const ServoWireCommand& wire, const uint64_t now_ns) noexcept;

  void on_single_servo_wire_command(
      const SingleServoWireCommand& cmd, const uint64_t now_ns) noexcept;

  void on_hardware_readback(
      const JointArray5& measured_kin_deg,
      const double measured_gripper_deg,
      const uint64_t now_ns) noexcept;

  void set_object_detected_in_jaws(const bool detected) noexcept { object_in_jaws_ = detected; }

  bool snapshot(const uint64_t now_ns, ArmConfigurationSnapshot& out) const noexcept;

 private:
  void advance_internal(
      const uint64_t now_ns,
      JointArray5& cur_kin,
      double& cur_grip,
      JointArray5& vel_deg_s,
      bool& arm_moving,
      bool& grip_moving) const noexcept;

  std::shared_ptr<const M3ProKinematics> kin_{};
  JointArray5 start_kin_deg_{90.0, 130.0, 0.0, 5.0, 90.0};
  JointArray5 target_kin_deg_{90.0, 130.0, 0.0, 5.0, 90.0};
  double start_gripper_deg_{30.0};
  double target_gripper_deg_{30.0};
  ServoWireCommand last_wire_{};
  uint64_t move_start_ns_{0};
  uint64_t move_duration_ns_{0};
  uint64_t grip_start_ns_{0};
  uint64_t grip_duration_ns_{0};
  bool has_hw_readback_{false};
  uint64_t hw_readback_ns_{0};
  JointArray5 hw_kin_deg_{90.0, 130.0, 0.0, 5.0, 90.0};
  double hw_gripper_deg_{30.0};
  bool object_in_jaws_{false};
};

}  // namespace m3pro::core

#endif  // M3PRO_CORE_ARM_STATE_ESTIMATOR_HPP_
