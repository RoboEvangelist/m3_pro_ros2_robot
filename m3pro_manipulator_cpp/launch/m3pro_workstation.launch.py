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


def _as_bool(val) -> bool:
  if isinstance(val, bool):
    return val
  return str(val).strip().lower() in ("1", "true", "yes")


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


def _build_candidates(
    ros_params_file: str, robot_description: str, feedback_params: dict,
    grasp_params: dict, enable_orchestrator: bool, orch_params: dict,
) -> list:
  cands = [
      (("/robot_state_publisher", "/m3pro_robot_state_publisher"), "m3pro_robot_state_publisher",
       lambda: Node(package="robot_state_publisher", executable="robot_state_publisher",
                    name="m3pro_robot_state_publisher", parameters=[{"robot_description": robot_description}])),
      (("/m3pro_arm_feedback_node",), "m3pro_arm_feedback_node",
       lambda: Node(package="m3pro_manipulator_cpp", executable="arm_feedback_node",
                    name="m3pro_arm_feedback_node", output="screen", parameters=[ros_params_file, feedback_params])),
      (("/m3pro_block_grasp_node",), "m3pro_block_grasp_node",
       lambda: Node(package="m3pro_manipulator_cpp", executable="block_grasp_node",
                    name="m3pro_block_grasp_node", output="screen", parameters=[ros_params_file, grasp_params])),
      (("/m3pro_metrics_logger",), "m3pro_metrics_logger",
       lambda: Node(package="m3pro_manipulator_cpp", executable="m3pro_metrics_logger.py",
                    name="m3pro_metrics_logger", output="screen", parameters=[ros_params_file])),
  ]
  if _as_bool(enable_orchestrator):
    cands.append((
        ("/m3pro_size_orchestrator",), "m3pro_size_orchestrator",
        lambda: Node(package="m3pro_manipulator_cpp", executable="m3pro_size_orchestrator.py",
                     name="m3pro_size_orchestrator", output="screen", parameters=[ros_params_file, orch_params]),
    ))
  return cands


def select_nodes_to_launch(
    pkg_share: str, dry_run, default_target_color, running_nodes: set[str] | None = None,
    extra_grasp_params: dict | None = None,
    extra_feedback_params: dict | None = None,
    enable_orchestrator: bool = False,
    orchestrator_params: dict | None = None,
) -> list:
  """Build launch actions while skipping any node already active on the ROS domain."""
  cfg = lambda f: os.path.join(pkg_share, "config", f)
  with open(cfg("M3Pro.urdf"), "r", encoding="utf-8") as fh:
    robot_description = fh.read()
  fb_p = {"urdf_path": cfg("M3Pro.urdf"), "offset_yaml_path": cfg("offset_value.yaml"),
          "config_yaml_path": cfg("manipulator_config.yaml"), **(extra_feedback_params or {})}
  gr_p = {"urdf_path": cfg("M3Pro.urdf"), "offset_yaml_path": cfg("offset_value.yaml"),
          "config_yaml_path": cfg("manipulator_config.yaml"), "dry_run": dry_run,
          "default_target_color": default_target_color, **(extra_grasp_params or {})}
  if _as_bool(enable_orchestrator):
    gr_p.setdefault("allow_corner_autostart", False)
  orch_p = {"survey_only": _as_bool(dry_run), **(orchestrator_params or {})}
  active = _query_running_nodes() if running_nodes is None else running_nodes
  cands = _build_candidates(cfg("ros_params.yaml"), robot_description, fb_p, gr_p, enable_orchestrator, orch_p)
  return [LogInfo(msg=f"Skipping {n}: already running on ROS domain.") if any(m in active for m in ms) else fn()
          for ms, n, fn in cands]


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
      DeclareLaunchArgument(
          "enable_orchestrator", default_value="false",
          description="When true, launches the size-ordered multi-object priority queue orchestrator."),
      OpaqueFunction(function=lambda ctx: select_nodes_to_launch(
          get_package_share_directory("m3pro_manipulator_cpp"), dry_run, default_target_color,
          enable_orchestrator=_as_bool(LaunchConfiguration("enable_orchestrator").perform(ctx)),
          orchestrator_params={"survey_only": _as_bool(dry_run.perform(ctx))})),
  ])
