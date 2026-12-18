#include "m3pro/ros/ros_command_sink.hpp"

#include <cmath>
#include <utility>

namespace m3pro::ros {

namespace {
constexpr double kTwistEps = 1e-6;
constexpr double kTwistMatchEps = 1e-5;
}  // namespace

RosCommandSink::RosCommandSink(
    const rclcpp::Publisher<arm_msgs::msg::ArmJoints>::SharedPtr& arm_pub,
    const rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr& vel_pub,
    std::shared_ptr<const m3pro::core::M3ProKinematics> kin,
    std::shared_ptr<const m3pro::core::CollisionGuard> guard,
    std::shared_ptr<m3pro::core::ArmStateEstimator> estimator,
    std::shared_ptr<m3pro::core::PipelineMetrics> metrics,
    const rclcpp::Logger logger,
    const CommandSinkConfig& cfg)
    : arm_pub_(arm_pub), vel_pub_(vel_pub), kin_(std::move(kin)), guard_(std::move(guard)),
      estimator_(std::move(estimator)), metrics_(std::move(metrics)), logger_(logger), cfg_(cfg) {}

RosCommandSink::~RosCommandSink() noexcept {
  if (base_moving_cmd_ && vel_pub_) { try { publish_zero_twist(); } catch (...) {} }
}

void RosCommandSink::publish_zero_twist() noexcept {
  twist_msg_.linear.x = 0.0; twist_msg_.linear.y = 0.0; twist_msg_.angular.z = 0.0;
  last_sent_twist_ = m3pro::core::Twist2D{0.0, 0.0, 0.0};
  has_sent_twist_ = true; base_moving_cmd_ = false;
  if (vel_pub_) vel_pub_->publish(twist_msg_);
}

void RosCommandSink::set_estop_latched(const bool latched) noexcept {
  if (latched && (base_moving_cmd_ || !estop_latched_)) publish_zero_twist();
  estop_latched_ = latched;
}

bool RosCommandSink::step_watchdog(const uint64_t now_ns) noexcept {
  // Enforce zero base velocity when stale control ticks stop refreshing non-zero cmd_vel.
  if (!base_moving_cmd_ || cfg_.cmd_vel_watchdog_ns == 0ULL || now_ns <= last_nonzero_vel_ns_ ||
      (now_ns - last_nonzero_vel_ns_) <= cfg_.cmd_vel_watchdog_ns) {
    return false;
  }
  publish_zero_twist();
  if (metrics_) metrics_->watchdog_stops.fetch_add(1, std::memory_order_relaxed);
  RCLCPP_WARN(logger_, "cmd_vel watchdog expired: zeroed base velocity");
  return true;
}

bool RosCommandSink::matches_last_sent_arm6(const m3pro::core::ServoWireCommand& wire) const noexcept {
  return has_sent_arm6_ && wire.joints_deg == last_sent_arm6_.joints_deg &&
         wire.time_ms == last_sent_arm6_.time_ms;
}

bool RosCommandSink::matches_last_sent_twist(const m3pro::core::Twist2D& tw) const noexcept {
  return has_sent_twist_ && std::fabs(tw.vx - last_sent_twist_.vx) <= kTwistMatchEps &&
         std::fabs(tw.vy - last_sent_twist_.vy) <= kTwistMatchEps &&
         std::fabs(tw.wz - last_sent_twist_.wz) <= kTwistMatchEps;
}

void RosCommandSink::send_arm6_wire(const m3pro::core::ServoWireCommand& cmd) noexcept {
  if (estop_latched_) {
    if (metrics_) metrics_->safety_rejections.fetch_add(1, std::memory_order_relaxed);
    return;
  }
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
  last_sent_arm6_ = cmd;
  has_sent_arm6_ = true;
  if (arm_pub_) arm_pub_->publish(arm_msg_);
  // Update estimator immediately so back-to-back ticks observe the newly commanded target.
  estimator_->on_arm6_wire_command(cmd, t_now);
}

void RosCommandSink::send_cmd_vel(const m3pro::core::Twist2D& twist) noexcept {
  const bool nonzero = (std::fabs(twist.vx) > kTwistEps || std::fabs(twist.vy) > kTwistEps ||
                        std::fabs(twist.wz) > kTwistEps);
  if (estop_latched_ && nonzero) {
    if (metrics_) metrics_->safety_rejections.fetch_add(1, std::memory_order_relaxed);
    return;
  }
  twist_msg_.linear.x = twist.vx;
  twist_msg_.linear.y = twist.vy;
  twist_msg_.angular.z = twist.wz;
  last_sent_twist_ = twist; has_sent_twist_ = true; base_moving_cmd_ = nonzero;
  if (nonzero) last_nonzero_vel_ns_ = steady_now_ns();
  if (vel_pub_) vel_pub_->publish(twist_msg_);
}

}  // namespace m3pro::ros
