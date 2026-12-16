#!/usr/bin/env python3
"""Single-command autonomous M3 Pro YOLO-World + 3D PointCloud pickup/place launch."""
from __future__ import annotations

import importlib.util
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction
from launch.substitutions import EnvironmentVariable, LaunchConfiguration
from launch_ros.actions import Node

DEFAULT_WEIGHTS = "/home/jetson/MODELS/yoloworld/yolov8s-worldv2.pt"


def _load_workstation_module(launch_dir: str):
  path = os.path.join(launch_dir, "m3pro_workstation.launch.py")
  spec = importlib.util.spec_from_file_location("m3pro_workstation_launch", path)
  assert spec is not None and spec.loader is not None
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  return mod


def select_autonomous_nodes(
    pkg_share: str,
    dry_run,
    target_color,
    target_prompt,
    robot_ssh,
    enable_yoloworld,
    yoloworld_weights,
    auto_home_on_start,
    detector_backend="yoloworld",
    pointcloud_backend="grid_euclidean",
    use_remote_relay: bool = False,
    running_nodes: set[str] | None = None,
) -> list:
  """Combine deduplicated workstation C++ nodes with optional streamed robot bringup."""
  ws_mod = _load_workstation_module(os.path.join(pkg_share, "launch"))
  active = ws_mod._query_running_nodes() if running_nodes is None else running_nodes
  extra_grasp = {"pointcloud_backend": pointcloud_backend}
  extra_feedback = None
  if use_remote_relay:
    extra_feedback = {
        "arm6_topic": "/m3pro/remote_arm6_joints",
        "arm1_topic": "/m3pro/remote_arm_joint",
    }
    extra_grasp.update({
        "pointcloud_topic": "/m3pro/workspace_points",
        "fallback_pointcloud_topic": "",
        "enable_image_subscription": False,
        "arm6_topic": "/m3pro/remote_arm6_joints",
        "arm1_topic": "/m3pro/remote_arm_joint",
        "cmd_vel_topic": "/m3pro/remote_cmd_vel",
        "battery_topic": "/m3pro/battery",
    })
  actions = ws_mod.select_nodes_to_launch(
      pkg_share, dry_run, target_color, running_nodes=active,
      extra_grasp_params=extra_grasp, extra_feedback_params=extra_feedback)
  if "/m3pro_robot_bringup" in active:
    actions.append(LogInfo(msg="Skipping m3pro_robot_bringup: already running on ROS domain."))
  else:
    actions.append(Node(
        package="m3pro_manipulator_cpp",
        executable="m3pro_robot_bringup.py",
        name="m3pro_robot_bringup",
        output="screen",
        parameters=[{
            "robot_ssh": robot_ssh,
            "enable_yoloworld": enable_yoloworld,
            "detector_backend": detector_backend,
            "detector_weights": yoloworld_weights,
            "yoloworld_weights": yoloworld_weights,
            "target_prompt": target_prompt,
            "dry_run": dry_run,
            "auto_home_on_start": auto_home_on_start,
            "arm6_topic": "/m3pro/remote_arm6_joints" if use_remote_relay else "/arm6_joints",
        }],
    ))
  return actions


def generate_launch_description() -> LaunchDescription:
  args = [
      DeclareLaunchArgument(
          "dry_run", default_value="true",
          description="When true, detects and plans IK/approach without moving hardware."),
      DeclareLaunchArgument(
          "target_prompt", default_value="",
          description="Natural-language grasp prompt auto-published after bringup ready."),
      DeclareLaunchArgument(
          "target_color", default_value="any",
          description="Default color fallback ('any', 'red', 'blue', 'green', 'yellow', 'orange')."),
      DeclareLaunchArgument(
          "robot_ssh", default_value=EnvironmentVariable("M3PRO_ROBOT_SSH", default_value=""),
          description="SSH target (user@host) for streamed Jetson camera/power/detector bringup."),
      DeclareLaunchArgument(
          "enable_yoloworld", default_value="true",
          description="When true, runs the configured 2D detector backend on the robot."),
      DeclareLaunchArgument(
          "detector_backend", default_value="yoloworld",
          description="Swappable 2D detector backend ('yoloworld', 'rtdetr', 'yolo', 'hsv')."),
      DeclareLaunchArgument(
          "detector_weights", default_value=DEFAULT_WEIGHTS,
          description="Local model weights path on the robot for the selected 2D detector."),
      DeclareLaunchArgument(
          "pointcloud_backend", default_value="grid_euclidean",
          description="Swappable C++ 3D pointcloud detector ('grid_euclidean' or 'euclidean_3d')."),
      DeclareLaunchArgument(
          "auto_home_on_start", default_value="true",
          description="Move physical arm once to init observation pose before prompting."),
  ]
  def _launch(ctx):
    ssh_val = LaunchConfiguration("robot_ssh").perform(ctx).strip()
    return select_autonomous_nodes(
        get_package_share_directory("m3pro_manipulator_cpp"),
        LaunchConfiguration("dry_run"),
        LaunchConfiguration("target_color"),
        LaunchConfiguration("target_prompt"),
        LaunchConfiguration("robot_ssh"),
        LaunchConfiguration("enable_yoloworld"),
        LaunchConfiguration("detector_weights"),
        LaunchConfiguration("auto_home_on_start"),
        detector_backend=LaunchConfiguration("detector_backend"),
        pointcloud_backend=LaunchConfiguration("pointcloud_backend"),
        use_remote_relay=bool(ssh_val),
    )
  return LaunchDescription([*args, OpaqueFunction(function=_launch)])
