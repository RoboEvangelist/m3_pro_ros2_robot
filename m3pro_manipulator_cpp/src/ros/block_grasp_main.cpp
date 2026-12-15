#include <memory>
#include <rclcpp/rclcpp.hpp>

#include "m3pro/ros/block_grasp_node.hpp"

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  const auto node = std::make_shared<m3pro::ros::BlockGraspNode>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
