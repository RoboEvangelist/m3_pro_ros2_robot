#!/usr/bin/env python3
"""Workstation ROS 2 Humble bring-up for M3 Pro C++ feedback and arbitrary-pose grasping.

Runs all heavy real-time processing on the workstation (ROS_DOMAIN_ID=30),
communicating with unmodified Yahboom drivers on the Jetson (micro_ros_agent +
orbbec_camera dabai_dcw2) over standard ROS 2 topics, and checks active ROS 2
nodes so duplicate nodes are never started on the same domain.

Usage:
  export ROS_DOMAIN_ID=30
  source $HOME/ros2_ws/install/setup.bash
  ros2 launch m3pro_manipulator_cpp m3pro_workstation.launch.py dry_run:=true
"""
from __future__ import annotations

import os
import subprocess

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

NODE_QUERY_TIMEOUT_SEC = 3.0


def _query_running_nodes() -> set[str]:
  """Return active ROS 2 node names on the current domain without failing offline."""
  try:
    res = subprocess.run(
        ["ros2", "node", "list"],
        capture_output=True, text=True, timeout=NODE_QUERY_TIMEOUT_SEC, check=False)
    if res.returncode != 0:
      return set()
    return {line.strip() for line in res.stdout.splitlines() if line.strip()}
  except Exception:
    return set()


def select_nodes_to_launch(
    pkg_share: str, dry_run, default_target_color, running_nodes: set[str] | None = None,
    extra_grasp_params: dict | None = None,
    extra_feedback_params: dict | None = None,
) -> list:
  """Build launch actions while skipping any node already active on the ROS domain."""
  urdf_file = os.path.join(pkg_share, "config", "M3Pro.urdf")
  offset_file = os.path.join(pkg_share, "config", "offset_value.yaml")
  config_file = os.path.join(pkg_share, "config", "manipulator_config.yaml")
  ros_params_file = os.path.join(pkg_share, "config", "ros_params.yaml")
  with open(urdf_file, "r", encoding="utf-8") as fh:
    robot_description = fh.read()

  feedback_params = {
      "urdf_path": urdf_file, "offset_yaml_path": offset_file,
      "config_yaml_path": config_file,
  }
  if extra_feedback_params:
    feedback_params.update(extra_feedback_params)
  grasp_params = {
      "urdf_path": urdf_file, "offset_yaml_path": offset_file,
      "config_yaml_path": config_file, "dry_run": dry_run,
      "default_target_color": default_target_color,
  }
  if extra_grasp_params:
    grasp_params.update(extra_grasp_params)
  active = _query_running_nodes() if running_nodes is None else running_nodes
  candidates = [
      (("/robot_state_publisher", "/m3pro_robot_state_publisher"), "m3pro_robot_state_publisher",
       lambda: Node(package="robot_state_publisher", executable="robot_state_publisher",
                    name="m3pro_robot_state_publisher",
                    parameters=[{"robot_description": robot_description}])),
      (("/m3pro_arm_feedback_node",), "m3pro_arm_feedback_node",
       lambda: Node(package="m3pro_manipulator_cpp", executable="arm_feedback_node",
                    name="m3pro_arm_feedback_node", output="screen",
                    parameters=[ros_params_file, feedback_params])),
      (("/m3pro_block_grasp_node",), "m3pro_block_grasp_node",
       lambda: Node(package="m3pro_manipulator_cpp", executable="block_grasp_node",
                    name="m3pro_block_grasp_node", output="screen",
                    parameters=[ros_params_file, grasp_params])),
      (("/m3pro_metrics_logger",), "m3pro_metrics_logger",
       lambda: Node(package="m3pro_manipulator_cpp", executable="m3pro_metrics_logger.py",
                    name="m3pro_metrics_logger", output="screen",
                    parameters=[ros_params_file])),
  ]
  actions: list = []
  for match_names, node_name, make_node in candidates:
    if any(name in active for name in match_names):
      actions.append(LogInfo(msg=f"Skipping {node_name}: already running on ROS domain."))
    else:
      actions.append(make_node())
  return actions


def generate_launch_description() -> LaunchDescription:
  dry_run = LaunchConfiguration("dry_run")
  default_target_color = LaunchConfiguration("target_color")
  return LaunchDescription([
      DeclareLaunchArgument(
          "dry_run", default_value="true",
          description="When true, measures blocks and plans IK/base velocity without moving motors."),
      DeclareLaunchArgument(
          "target_color", default_value="any",
          description="Default block color to track ('any', 'green', 'yellow', 'red', 'blue', 'orange')."),
      OpaqueFunction(function=lambda _ctx: select_nodes_to_launch(
          get_package_share_directory("m3pro_manipulator_cpp"), dry_run, default_target_color)),
  ])
