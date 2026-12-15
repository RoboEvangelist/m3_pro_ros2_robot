#ifndef M3PRO_ROS_ARM_FEEDBACK_NODE_HPP_
#define M3PRO_ROS_ARM_FEEDBACK_NODE_HPP_

#include <tf2_ros/static_transform_broadcaster.h>
#include <tf2_ros/transform_broadcaster.h>

#include <arm_msgs/msg/arm_joint.hpp>
#include <arm_msgs/msg/arm_joints.hpp>
#include <diagnostic_msgs/msg/diagnostic_array.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <memory>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>

#include "m3pro/core/arm_state_estimator.hpp"
#include "m3pro/core/collision_guard.hpp"
#include "m3pro/core/kinematics.hpp"

namespace m3pro::ros {

class ArmFeedbackNode final : public rclcpp::Node {
 public:
  explicit ArmFeedbackNode(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());

  uint64_t wire_msgs_seen() const noexcept { return wire_msgs_seen_; }
  const m3pro::core::ArmConfigurationSnapshot& last_snapshot() const noexcept { return snap_; }
  const m3pro::core::CollisionReport& last_safety_report() const noexcept {
    return safety_report_;
  }
  void trigger_publish_now() {
    on_timer();
    publish_diagnostics();
  }

 private:
  void on_arm6(const arm_msgs::msg::ArmJoints& msg);
  void on_arm1(const arm_msgs::msg::ArmJoint& msg);
  void on_mcu_joints(const sensor_msgs::msg::JointState& msg);
  void on_timer();
  void publish_diagnostics();

  std::shared_ptr<m3pro::core::M3ProKinematics> kin_{};
  std::unique_ptr<const m3pro::core::CollisionGuard> guard_{};
  std::unique_ptr<m3pro::core::ArmStateEstimator> estimator_{};
  m3pro::core::ArmConfigurationSnapshot snap_{};
  m3pro::core::CollisionReport safety_report_{};
  uint64_t wire_msgs_seen_{0};

  sensor_msgs::msg::JointState joint_state_msg_{};
  geometry_msgs::msg::PoseStamped ee_pose_msg_{};
  std_msgs::msg::Float64MultiArray gripper_msg_{};
  geometry_msgs::msg::TransformStamped tf_cam_{};
  geometry_msgs::msg::TransformStamped tf_ee_{};

  std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_{};
  std::unique_ptr<tf2_ros::StaticTransformBroadcaster> static_tf_broadcaster_{};
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr joint_states_pub_{};
  rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr ee_pose_pub_{};
  rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr gripper_pub_{};
  rclcpp::Publisher<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr diag_pub_{};

  rclcpp::Subscription<arm_msgs::msg::ArmJoints>::SharedPtr arm6_sub_{};
  rclcpp::Subscription<arm_msgs::msg::ArmJoint>::SharedPtr arm1_sub_{};
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr mcu_sub_{};
  rclcpp::TimerBase::SharedPtr timer_{};
  rclcpp::TimerBase::SharedPtr diag_timer_{};
};

}  // namespace m3pro::ros

#endif  // M3PRO_ROS_ARM_FEEDBACK_NODE_HPP_
