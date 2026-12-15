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

inline uint64_t steady_now_ns() noexcept {
  return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                   std::chrono::steady_clock::now().time_since_epoch())
                                   .count());
}

class RosCommandSink final : public m3pro::core::IArmCommandSink,
                             public m3pro::core::IBaseCommandSink {
 public:
  RosCommandSink(
      const rclcpp::Publisher<arm_msgs::msg::ArmJoints>::SharedPtr& arm_pub,
      const rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr& vel_pub,
      std::shared_ptr<const m3pro::core::M3ProKinematics> kin,
      std::shared_ptr<const m3pro::core::CollisionGuard> guard,
      std::shared_ptr<m3pro::core::ArmStateEstimator> estimator,
      std::shared_ptr<m3pro::core::PipelineMetrics> metrics,
      const rclcpp::Logger logger);

  void send_arm6_wire(const m3pro::core::ServoWireCommand& cmd) noexcept override;
  void send_cmd_vel(const m3pro::core::Twist2D& twist) noexcept override;

 private:
  rclcpp::Publisher<arm_msgs::msg::ArmJoints>::SharedPtr arm_pub_{};
  rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr vel_pub_{};
  std::shared_ptr<const m3pro::core::M3ProKinematics> kin_{};
  std::shared_ptr<const m3pro::core::CollisionGuard> guard_{};
  std::shared_ptr<m3pro::core::ArmStateEstimator> estimator_{};
  std::shared_ptr<m3pro::core::PipelineMetrics> metrics_{};
  rclcpp::Logger logger_;
  arm_msgs::msg::ArmJoints arm_msg_{};
  geometry_msgs::msg::Twist twist_msg_{};
};

}  // namespace m3pro::ros

#endif  // M3PRO_ROS_COMMAND_SINK_HPP_
