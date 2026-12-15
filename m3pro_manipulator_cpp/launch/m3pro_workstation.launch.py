#!/usr/bin/env python3
"""Workstation ROS 2 Humble bring-up for M3 Pro C++ feedback and arbitrary-pose grasping.

Runs all heavy real-time processing on the workstation (ROS_DOMAIN_ID=30),
communicating with unmodified Yahboom drivers on the Jetson (micro_ros_agent +
orbbec_camera dabai_dcw2) over standard ROS 2 topics.

Usage:
  export ROS_DOMAIN_ID=30
  source $HOME/ros2_ws/install/setup.bash
  ros2 launch m3pro_manipulator_cpp m3pro_workstation.launch.py dry_run:=true
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
  pkg_share = get_package_share_directory("m3pro_manipulator_cpp")
  urdf_file = os.path.join(pkg_share, "config", "M3Pro.urdf")
  offset_file = os.path.join(pkg_share, "config", "offset_value.yaml")
  config_file = os.path.join(pkg_share, "config", "manipulator_config.yaml")

  with open(urdf_file, "r", encoding="utf-8") as fh:
    robot_description = fh.read()

  dry_run = LaunchConfiguration("dry_run")
  default_target_color = LaunchConfiguration("target_color")

  return LaunchDescription([
      DeclareLaunchArgument(
          "dry_run",
          default_value="true",
          description="When true, measures blocks and plans IK/base velocity without moving motors.",
      ),
      DeclareLaunchArgument(
          "target_color",
          default_value="any",
          description="Default block color to track ('any', 'green', 'yellow', 'red', 'blue', 'orange').",
      ),
      Node(
          package="robot_state_publisher",
          executable="robot_state_publisher",
          name="m3pro_robot_state_publisher",
          parameters=[{"robot_description": robot_description}],
      ),
      Node(
          package="m3pro_manipulator_cpp",
          executable="arm_feedback_node",
          name="m3pro_arm_feedback_node",
          output="screen",
          parameters=[{
              "urdf_path": urdf_file,
              "offset_yaml_path": offset_file,
              "config_yaml_path": config_file,
              "publish_rate_hz": 50.0,
          }],
      ),
      Node(
          package="m3pro_manipulator_cpp",
          executable="block_grasp_node",
          name="m3pro_block_grasp_node",
          output="screen",
          parameters=[{
              "urdf_path": urdf_file,
              "offset_yaml_path": offset_file,
              "config_yaml_path": config_file,
              "dry_run": dry_run,
              "default_target_color": default_target_color,
          }],
      ),
  ])
