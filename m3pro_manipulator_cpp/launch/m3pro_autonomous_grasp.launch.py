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


_REMOTE_FB = {"arm6_topic": "/m3pro/remote_arm6_joints", "arm1_topic": "/m3pro/remote_arm_joint"}
_REMOTE_GRASP = {
    "pointcloud_topic": "/m3pro/workspace_points", "fallback_pointcloud_topic": "",
    "enable_image_subscription": False, "arm6_topic": "/m3pro/remote_arm6_joints",
    "arm1_topic": "/m3pro/remote_arm_joint", "cmd_vel_topic": "/m3pro/remote_cmd_vel",
    "battery_topic": "/m3pro/battery",
}
_LAUNCH_ARGS = (
    ("dry_run", "true", "When true, detects and plans IK/approach without moving hardware."),
    ("target_prompt", "", "Natural-language grasp prompt auto-published after bringup ready."),
    ("target_color", "any", "Default color fallback ('any', 'red', 'blue', 'green', 'yellow', 'orange')."),
    ("robot_ssh", EnvironmentVariable("M3PRO_ROBOT_SSH", default_value=""), "SSH target (user@host) for streamed Jetson bringup."),
    ("enable_yoloworld", "true", "When true, runs the configured 2D detector backend on the robot."),
    ("detector_backend", "yoloworld", "Swappable 2D detector backend ('yoloworld', 'rtdetr', 'yolo', 'hsv')."),
    ("detector_weights", DEFAULT_WEIGHTS, "Local model weights path on the robot for the selected 2D detector."),
    ("pointcloud_backend", "grid_euclidean", "Swappable C++ 3D pointcloud detector ('grid_euclidean' or 'euclidean_3d')."),
    ("auto_home_on_start", "true", "Move physical arm once to init observation pose before prompting."),
    ("enable_orchestrator", "true", "Run size-ordered biggest-first multi-object orchestrator."),
    ("size_metric", "bbox_volume", "Object size metric ('bbox_volume', 'footprint_area', 'max_span')."),
    ("scheduler_type", "priority_queue", "Target ordering scheduler strategy ('priority_queue')."),
    ("max_objects", "4", "Maximum objects picked in one orchestrated mission."),
    ("enable_voice", "false", "When true, launches Gemma 4 voice coordinator, robot ASR, and Piper TTS."),
    ("gemma_base_url", EnvironmentVariable("GEMMA_API_URL", default_value="http://127.0.0.1:8080"), "Local Gemma 4 llama-server base URL."),
    ("use_ssh_cdr_bridge", "true", "Tunnel ROS 2 topics over SSH stdio CDR pipe when robot_ssh is set."),
)


def _voice_node_action(pkg_share: str, active: set[str], dry_run, gemma_base_url, use_remote_cdr: bool):
  """Create deduplicated Gemma 4 voice coordinator node or LogInfo skip action."""
  if "/m3pro_voice_grasp_node" in active:
    return LogInfo(msg="Skipping m3pro_voice_grasp_node: already running on ROS domain.")
  return Node(
      package="m3pro_manipulator_cpp", executable="m3pro_voice_grasp_node.py",
      name="m3pro_voice_grasp_node", output="screen",
      parameters=[os.path.join(pkg_share, "config", "ros_params.yaml"), {
          "dry_run": dry_run, "gemma_base_url": gemma_base_url,
          "image_topic": "/m3pro/voice_rgb_image" if use_remote_cdr else "/camera/color/image_raw"}])


def _bringup_node_action(active: set[str], params: dict):
  """Create deduplicated m3pro_robot_bringup node or LogInfo skip action."""
  if "/m3pro_robot_bringup" in active:
    return LogInfo(msg="Skipping m3pro_robot_bringup: already running on ROS domain.")
  return Node(package="m3pro_manipulator_cpp", executable="m3pro_robot_bringup.py",
              name="m3pro_robot_bringup", output="screen", parameters=[params])


def select_autonomous_nodes(
    pkg_share: str, dry_run, target_color, target_prompt, robot_ssh, enable_yoloworld,
    yoloworld_weights, auto_home_on_start, detector_backend="yoloworld",
    pointcloud_backend="grid_euclidean", use_remote_relay: bool = False,
    running_nodes: set[str] | None = None, enable_orchestrator: bool = False,
    size_metric: str = "bbox_volume", scheduler_type: str = "priority_queue",
    max_objects: int = 4, enable_voice: bool = False,
    gemma_base_url: str = "http://127.0.0.1:8080", use_ssh_cdr_bridge: bool = True,
) -> list:
  """Combine deduplicated workstation C++ nodes with optional streamed robot bringup."""
  ws_mod = _load_workstation_module(os.path.join(pkg_share, "launch"))
  active = ws_mod._query_running_nodes() if running_nodes is None else running_nodes
  extra_grasp = {"pointcloud_backend": pointcloud_backend, **(_REMOTE_GRASP if use_remote_relay else {})}
  orch_on, voice_on = ws_mod._as_bool(enable_orchestrator), ws_mod._as_bool(enable_voice)
  cdr_on = ws_mod._as_bool(use_ssh_cdr_bridge)
  orch_params = {"auto_start": ("/m3pro_robot_bringup" in active), "survey_only": ws_mod._as_bool(dry_run),
                 "size_metric": str(size_metric), "scheduler_type": str(scheduler_type),
                 "max_objects": int(max_objects)} if orch_on else None
  if orch_params is not None and use_remote_relay: orch_params["cmd_vel_topic"] = "/m3pro/remote_cmd_vel"
  eff_prompt = "orchestrate" if (orch_on and not str(target_prompt).strip()) else target_prompt
  actions = ws_mod.select_nodes_to_launch(
      pkg_share, dry_run, target_color, running_nodes=active, extra_grasp_params=extra_grasp,
      extra_feedback_params=_REMOTE_FB if use_remote_relay else None,
      enable_orchestrator=orch_on, orchestrator_params=orch_params)
  if voice_on:
    actions.append(_voice_node_action(pkg_share, active, dry_run, gemma_base_url, bool(use_remote_relay and cdr_on)))
  actions.append(_bringup_node_action(active, {
      "robot_ssh": robot_ssh, "enable_yoloworld": enable_yoloworld,
      "detector_backend": detector_backend, "detector_weights": yoloworld_weights,
      "yoloworld_weights": yoloworld_weights, "target_prompt": eff_prompt,
      "dry_run": dry_run, "auto_home_on_start": auto_home_on_start,
      "enable_voice": enable_voice, "use_ssh_cdr_bridge": use_ssh_cdr_bridge,
      "arm6_topic": "/m3pro/remote_arm6_joints" if use_remote_relay else "/arm6_joints"}))
  return actions


def generate_launch_description() -> LaunchDescription:
  args = [DeclareLaunchArgument(n, default_value=d, description=desc) for n, d, desc in _LAUNCH_ARGS]
  def _launch(ctx):
    lc = lambda k: LaunchConfiguration(k).perform(ctx)
    dry_b = lc("dry_run").strip().lower() in ("1", "true", "yes")
    return select_autonomous_nodes(
        get_package_share_directory("m3pro_manipulator_cpp"), dry_b, LaunchConfiguration("target_color"),
        lc("target_prompt"), LaunchConfiguration("robot_ssh"), LaunchConfiguration("enable_yoloworld"),
        LaunchConfiguration("detector_weights"), LaunchConfiguration("auto_home_on_start"),
        detector_backend=LaunchConfiguration("detector_backend"),
        pointcloud_backend=LaunchConfiguration("pointcloud_backend"),
        use_remote_relay=bool(lc("robot_ssh").strip()), enable_orchestrator=lc("enable_orchestrator"),
        size_metric=lc("size_metric"), scheduler_type=lc("scheduler_type"),
        max_objects=int(lc("max_objects")), enable_voice=lc("enable_voice"),
        gemma_base_url=LaunchConfiguration("gemma_base_url"), use_ssh_cdr_bridge=lc("use_ssh_cdr_bridge"))
  return LaunchDescription([*args, OpaqueFunction(function=_launch)])
