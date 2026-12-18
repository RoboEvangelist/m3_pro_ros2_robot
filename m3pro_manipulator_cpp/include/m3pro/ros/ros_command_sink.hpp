#ifndef M3PRO_ROS_COMMAND_SINK_HPP_
#define M3PRO_ROS_COMMAND_SINK_HPP_

#include <arm_msgs/msg/arm_joints.hpp>
#include <chrono>
#include <geometry_msgs/msg/twist.hpp>
#include <memory>
#include <rclcpp/rclcpp.hpp>

#include "m3pro/core/arm_state_estimator.hpp"
#include "m3pro/core/collision_guard.hpp"
#include "m3pro/core/grasp_controller.hpp"
#include "m3pro/core/kinematics.hpp"
#include "m3pro/core/observability.hpp"

namespace m3pro::ros {

/**
 *  Return current steady monotonic clock time in nanoseconds.
 *  @return Monotonic timestamp (ns).
 */
inline uint64_t steady_now_ns() noexcept {
  return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                   std::chrono::steady_clock::now().time_since_epoch())
                                   .count());
}

/**
 *  Safety configuration for the ROS hardware actuation sink.
 */
struct CommandSinkConfig {
  // Elapsed interval (ns) without refreshed non-zero cmd_vel before automatic stop.
  uint64_t cmd_vel_watchdog_ns{250'000'000ULL};
  // Latch E-stop when external publishers contend on /arm6_joints, /arm_joint, or /cmd_vel.
  bool enforce_single_owner{true};
};

/**
 *  Authoritative collision-checked ROS 2 actuator bridge implementing IArmCommandSink and
 *  IBaseCommandSink with synchronous E-stop latching, echo matching, and cmd_vel watchdog.
 */
class RosCommandSink final : public m3pro::core::IArmCommandSink,
                             public m3pro::core::IBaseCommandSink {
 public:
  /**
   *  Bind ROS 2 publishers, kinematics, CollisionGuard, estimator, and safety metrics.
   *  @param  arm_pub    Publisher for /arm6_joints packets.
   *  @param  vel_pub    Publisher for /cmd_vel planar twists.
   *  @param  kin        Initialized kinematics model.
   *  @param  guard      Swept trajectory collision guard gating outbound arm commands.
   *  @param  estimator  State estimator updated synchronously when arm commands are sent.
   *  @param  metrics    Pipeline counters recording safety vetoes and watchdog stops.
   *  @param  logger     ROS 2 diagnostic logger.
   *  @param  cfg        Watchdog duration and single-owner enforcement configuration.
   */
  RosCommandSink(
      const rclcpp::Publisher<arm_msgs::msg::ArmJoints>::SharedPtr& arm_pub,
      const rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr& vel_pub,
      std::shared_ptr<const m3pro::core::M3ProKinematics> kin,
      std::shared_ptr<const m3pro::core::CollisionGuard> guard,
      std::shared_ptr<m3pro::core::ArmStateEstimator> estimator,
      std::shared_ptr<m3pro::core::PipelineMetrics> metrics,
      const rclcpp::Logger logger,
      const CommandSinkConfig& cfg = CommandSinkConfig{});

  /** Publish a zero base velocity twist upon destruction if base motion was active. */
  ~RosCommandSink() noexcept override;

  /** Validate trajectory safety via CollisionGuard and publish /arm6_joints if unlatched. */
  void send_arm6_wire(const m3pro::core::ServoWireCommand& cmd) noexcept override;

  /** Publish /cmd_vel twist when E-stop is unlatched and refresh watchdog timestamp. */
  void send_cmd_vel(const m3pro::core::Twist2D& twist) noexcept override;

  /** Engage or clear software E-stop latch; engaging stops base motion immediately. */
  void set_estop_latched(bool latched) noexcept;

  /** Return true while E-stop latch blocks outbound motion commands. */
  bool estop_latched() const noexcept { return estop_latched_; }

  /** Stop base motion if cmd_vel_watchdog_ns has elapsed since the last non-zero velocity. */
  bool step_watchdog(uint64_t now_ns) noexcept;

  /** Return true if wire matches the latest packet transmitted by this sink (loopback filter). */
  bool matches_last_sent_arm6(const m3pro::core::ServoWireCommand& wire) const noexcept;

  /** Return true if tw matches the latest twist transmitted by this sink (loopback filter). */
  bool matches_last_sent_twist(const m3pro::core::Twist2D& tw) const noexcept;

 private:
  /** Immediately transmit zero linear and angular base velocity on /cmd_vel. */
  void publish_zero_twist() noexcept;

  // Outbound ROS publishers and shared core safety/estimation dependencies.
  rclcpp::Publisher<arm_msgs::msg::ArmJoints>::SharedPtr arm_pub_{};
  rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr vel_pub_{};
  std::shared_ptr<const m3pro::core::M3ProKinematics> kin_{};
  std::shared_ptr<const m3pro::core::CollisionGuard> guard_{};
  std::shared_ptr<m3pro::core::ArmStateEstimator> estimator_{};
  std::shared_ptr<m3pro::core::PipelineMetrics> metrics_{};
  rclcpp::Logger logger_;
  CommandSinkConfig cfg_{};

  // Loopback echo cache, cmd_vel watchdog state, and pre-allocated outbound messages.
  m3pro::core::ServoWireCommand last_sent_arm6_{};
  m3pro::core::Twist2D last_sent_twist_{};
  uint64_t last_nonzero_vel_ns_{0};
  bool base_moving_cmd_{false};
  bool has_sent_arm6_{false};
  bool has_sent_twist_{false};
  bool estop_latched_{false};
  arm_msgs::msg::ArmJoints arm_msg_{};
  geometry_msgs::msg::Twist twist_msg_{};
};

}  // namespace m3pro::ros

#endif  // M3PRO_ROS_COMMAND_SINK_HPP_
