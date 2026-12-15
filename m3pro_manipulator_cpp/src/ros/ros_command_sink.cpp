#include "m3pro/ros/ros_command_sink.hpp"

#include <utility>

namespace m3pro::ros {

RosCommandSink::RosCommandSink(
    const rclcpp::Publisher<arm_msgs::msg::ArmJoints>::SharedPtr& arm_pub,
    const rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr& vel_pub,
    std::shared_ptr<const m3pro::core::M3ProKinematics> kin,
    std::shared_ptr<const m3pro::core::CollisionGuard> guard,
    std::shared_ptr<m3pro::core::ArmStateEstimator> estimator,
    std::shared_ptr<m3pro::core::PipelineMetrics> metrics,
    const rclcpp::Logger logger)
    : arm_pub_(arm_pub), vel_pub_(vel_pub), kin_(std::move(kin)), guard_(std::move(guard)),
      estimator_(std::move(estimator)), metrics_(std::move(metrics)), logger_(logger) {}

void RosCommandSink::send_arm6_wire(const m3pro::core::ServoWireCommand& cmd) noexcept {
  const uint64_t t_now = steady_now_ns();
  m3pro::core::ArmConfigurationSnapshot cur;
  // Final synchronous collision gate before wire dispatch, guarding against stale plans.
  if (estimator_->snapshot(t_now, cur)) {
    const m3pro::core::JointArray5 target_kin = m3pro::core::wire_to_kin_deg(cmd);
    const auto safety = guard_->check_trajectory(
        *kin_, cur.kin_deg, cur.gripper.wire_deg, target_kin,
        static_cast<double>(cmd.joints_deg[m3pro::core::kGripperWireIndex]));
    if (!safety.safe) {
      metrics_->safety_rejections.fetch_add(1, std::memory_order_relaxed);
      const auto zname = m3pro::core::collision_zone_name(safety.zone);
      RCLCPP_ERROR(logger_, "Blocked unsafe arm6 command in zone=%.*s",
                   static_cast<int>(zname.size()), zname.data());
      return;
    }
  }
  arm_msg_.joint1 = cmd.joints_deg[0];
  arm_msg_.joint2 = cmd.joints_deg[1];
  arm_msg_.joint3 = cmd.joints_deg[2];
  arm_msg_.joint4 = cmd.joints_deg[3];
  arm_msg_.joint5 = cmd.joints_deg[4];
  arm_msg_.joint6 = cmd.joints_deg[m3pro::core::kGripperWireIndex];
  arm_msg_.time = cmd.time_ms;
  arm_pub_->publish(arm_msg_);
  // Update estimator immediately so back-to-back ticks observe the newly commanded target.
  estimator_->on_arm6_wire_command(cmd, t_now);
}

void RosCommandSink::send_cmd_vel(const m3pro::core::Twist2D& twist) noexcept {
  twist_msg_.linear.x = twist.vx;
  twist_msg_.linear.y = twist.vy;
  twist_msg_.angular.z = twist.wz;
  vel_pub_->publish(twist_msg_);
}

}  // namespace m3pro::ros
