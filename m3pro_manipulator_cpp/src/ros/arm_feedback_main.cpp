#include <memory>
#include <rclcpp/rclcpp.hpp>

#include "m3pro/ros/arm_feedback_node.hpp"

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  const auto node = std::make_shared<m3pro::ros::ArmFeedbackNode>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
