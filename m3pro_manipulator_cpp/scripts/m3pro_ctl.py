#!/usr/bin/env python3
"""Lightweight one-shot ROS 2 CLI for inspecting M3 Pro feedback and triggering grasps.

Runs on-demand (zero background CPU/memory overhead); all continuous real-time
perception, kinematics, feedback, and control run in C++ (`arm_feedback_node`
and `block_grasp_node`).

Usage:
  ros2 run m3pro_manipulator_cpp m3pro_ctl.py status [--watch] [--timeout 3.0]
  ros2 run m3pro_manipulator_cpp m3pro_ctl.py grab "green block"
  ros2 run m3pro_manipulator_cpp m3pro_ctl.py abort
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Optional

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64, Float64MultiArray, String

DEFAULT_QOS_DEPTH = 10
MIN_JOINTS_LEN = 6
NUM_ARM_JOINTS = 5
URDF_ZERO_OFFSET_DEG = 90.0
MIN_GRIPPER_FIELDS = 6
PERCENT_SCALE = 100.0
MM_PER_M = 1000.0
BOOL_FLAG_THRESHOLD = 0.5
DEFAULT_STATUS_TIMEOUT_SEC = 2.5
WATCH_SPIN_TIMEOUT_SEC = 0.2
WATCH_REFRESH_PERIOD_SEC = 0.25
ONESHOT_SPIN_TIMEOUT_SEC = 0.05
PUB_MATCH_TIMEOUT_SEC = 1.0
POST_PUB_SPIN_SEC = 0.1
DEFAULT_METRICS_JSON_PATH = "/tmp/m3pro_metrics.json"


def format_metrics_summary(data: dict) -> str:
  """Render human-readable mission, speed, quality, safety, entropy, and energy metrics."""
  mc = data.get("mission_completion", {}); oc = mc.get("outcomes", {})
  ga = data.get("grasp_attempts", {}); pt = data.get("planning_time_us", {})
  en = data.get("entropy_bits", {}); ej = data.get("energy_joules", {})
  lines = [
      "=== M3 Pro Mission Metrics ===",
      f"Completion : {mc.get('picked', 0)}/{mc.get('targets_total', 0)} "
      f"({100.0 * float(mc.get('rate', 0.0)):.1f}%) "
      f"picked={oc.get('picked', 0)} skipped={oc.get('skipped', 0)} "
      f"fault={oc.get('fault', 0)} estop={oc.get('estop', 0)}",
      f"Attempts   : total={ga.get('total', 0)}, per_picked={ga.get('per_picked_object', 0.0)}, "
      f"angle_retries={ga.get('angle_retries', 0)}, approach_retries={ga.get('approach_retries', 0)}",
      f"Plan time  : detections={pt.get('detections', 0)}, mean={pt.get('mean', 0.0)} us, "
      f"p95={pt.get('p95', 0.0)} us, max={pt.get('max', 0.0)} us",
      f"Entropy    : outcome={en.get('outcome_shannon', 0.0)} bits, "
      f"det_mean={en.get('detection_binary_mean', 0.0)} bits, spread={en.get('pose_spread_mm_mean', 0.0)} mm",
      f"Energy     : total={ej.get('mission_total_j', 0.0)} J ({ej.get('mission_total_wh', 0.0)} Wh), "
      f"per_attempt={ej.get('per_grasp_attempt_j', 0.0)} J, per_pick={ej.get('per_picked_object_j', 0.0)} J",
  ]
  qr, sp, sf = data.get("quality_and_repeatability"), data.get("speed_and_bottlenecks"), data.get("safety")
  if qr:
    lines.append(
        f"Quality    : det P/R={qr.get('detection_precision', 0.0)}/{qr.get('detection_recall', 0.0)}, "
        f"grasp P/R={qr.get('grasping_precision', 0.0)}/{qr.get('grasping_recall', 0.0)}, "
        f"correct={qr.get('grasping_correctness', 0.0)}, spread_max={qr.get('pose_spread_mm_max', 0.0)} mm, "
        f"plan_std={qr.get('plan_us_std', 0.0)} us")
  if sp:
    lines.append(
        f"Bottleneck : stage={sp.get('bottleneck_stage', 'none')} "
        f"({100.0 * float(sp.get('bottleneck_share', 0.0)):.1f}%), cycle_mean={sp.get('pick_cycle_mean_s', 0.0)} s")
  if sf:
    lines.append(
        f"Safety     : vetoes={sf.get('safety_vetoes_total', 0)}, lift_overloads={sf.get('lift_overloads', 0)}, "
        f"conflicts={sf.get('command_conflicts', 0)}, lidar_intrusions={sf.get('peripheral_lidar_intrusions', 0)}")
  return "\n".join(lines)


def _quat_to_rpy(qx: float, qy: float, qz: float, qw: float) -> tuple[float, float, float]:
  """Convert unit quaternion (x, y, z, w) to intrinsic ZYX Euler angles (roll, pitch, yaw)."""
  sinr = 2.0 * (qw * qx + qy * qz)
  cosr = 1.0 - 2.0 * (qx * qx + qy * qy)
  roll = math.atan2(sinr, cosr)
  sinp = max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx)))
  pitch = math.asin(sinp)
  siny = 2.0 * (qw * qz + qx * qy)
  cosy = 1.0 - 2.0 * (qy * qy + qz * qz)
  yaw = math.atan2(siny, cosy)
  return roll, pitch, yaw


class M3ProCliNode(Node):
  """Transient ROS 2 inspection/dispatch node queried by m3pro_ctl subcommands."""

  def __init__(self) -> None:
    super().__init__("m3pro_ctl_cli")
    self.joints: Optional[JointState] = None
    self.ee_pose: Optional[PoseStamped] = None
    self.gripper: Optional[Float64MultiArray] = None
    self.block_pose: Optional[PoseStamped] = None
    self.block_dist: Optional[float] = None
    self.grasp_status: Optional[str] = None
    self.mission_metrics: Optional[str] = None

    self.create_subscription(JointState, "/joint_states", self._on_joints, DEFAULT_QOS_DEPTH)
    self.create_subscription(PoseStamped, "/m3pro/ee_pose", self._on_ee, DEFAULT_QOS_DEPTH)
    self.create_subscription(
        Float64MultiArray, "/m3pro/gripper_state", self._on_grip, DEFAULT_QOS_DEPTH)
    self.create_subscription(PoseStamped, "/m3pro/block_pose", self._on_block_pose, DEFAULT_QOS_DEPTH)
    self.create_subscription(Float64, "/m3pro/block_distance_m", self._on_block_dist, DEFAULT_QOS_DEPTH)
    self.create_subscription(String, "/m3pro/grasp_status", self._on_status, DEFAULT_QOS_DEPTH)
    self.create_subscription(String, "/m3pro/mission_metrics", self._on_metrics, DEFAULT_QOS_DEPTH)
    self.prompt_pub = self.create_publisher(String, "/grasp_prompt", DEFAULT_QOS_DEPTH)

  def _on_joints(self, msg: JointState) -> None:
    self.joints = msg

  def _on_ee(self, msg: PoseStamped) -> None:
    self.ee_pose = msg

  def _on_grip(self, msg: Float64MultiArray) -> None:
    self.gripper = msg

  def _on_block_pose(self, msg: PoseStamped) -> None:
    self.block_pose = msg

  def _on_block_dist(self, msg: Float64) -> None:
    self.block_dist = float(msg.data)

  def _on_status(self, msg: String) -> None:
    self.grasp_status = msg.data

  def _on_metrics(self, msg: String) -> None:
    self.mission_metrics = msg.data

  def _fmt_arm_and_gripper(self) -> list[str]:
    lines: list[str] = []
    if self.joints is not None and len(self.joints.position) >= MIN_JOINTS_LEN:
      kin_deg = [round(math.degrees(p) + URDF_ZERO_OFFSET_DEG, 1) for p in self.joints.position[:NUM_ARM_JOINTS]]
      lines.append(f"Arm joints (kin deg) : j1..j5 = {kin_deg}")
    else:
      lines.append("Arm joints (kin deg) : <no /joint_states received>")
    if self.gripper is not None and len(self.gripper.data) >= MIN_GRIPPER_FIELDS:
      d = self.gripper.data
      lines.append(f"Gripper              : wire={d[0]:.1f} deg, rlink1={d[1]:.3f} rad, closure={d[2] * PERCENT_SCALE:.0f}%, aperture={d[3] * MM_PER_M:.1f} mm, moving={bool(d[4] > BOOL_FLAG_THRESHOLD)}, in_jaws={bool(d[5] > BOOL_FLAG_THRESHOLD)}")
    else:
      lines.append("Gripper              : <no /m3pro/gripper_state received>")
    return lines

  def _fmt_poses_and_metrics(self) -> list[str]:
    lines: list[str] = []
    if self.ee_pose is not None:
      p, q = self.ee_pose.pose.position, self.ee_pose.pose.orientation
      r, pit, y = _quat_to_rpy(q.x, q.y, q.z, q.w)
      lines.append(f"End-effector (base)  : xyz=({p.x:.4f}, {p.y:.4f}, {p.z:.4f}) m, rpy=({math.degrees(r):.1f}, {math.degrees(pit):.1f}, {math.degrees(y):.1f}) deg")
    else:
      lines.append("End-effector (base)  : <no /m3pro/ee_pose received>")
    if self.block_pose is not None:
      bp, bq = self.block_pose.pose.position, self.block_pose.pose.orientation
      _, _, byaw = _quat_to_rpy(bq.x, bq.y, bq.z, bq.w)
      dist = self.block_dist if self.block_dist is not None else math.hypot(bp.x, bp.y)
      lines.append(f"Detected block (base): xyz=({bp.x:.3f}, {bp.y:.3f}, {bp.z:.3f}) m, dist={dist:.3f} m, yaw={math.degrees(byaw):.1f} deg")
    else:
      lines.append("Detected block (base): <none>")
    if self.grasp_status is not None:
      lines.append(f"Grasp supervisor     : {self.grasp_status}")
    if self.mission_metrics is not None:
      try:
        m = json.loads(self.mission_metrics)
        lines.append(f"Mission metrics      : picked={m['mission_completion']['picked']}/{m['mission_completion']['targets_total']}, attempts={m['grasp_attempts']['total']}, energy={m['energy_joules']['mission_total_j']} J")
      except (ValueError, KeyError, TypeError):
        pass
    return lines

  def render_status(self) -> str:
    return "\n".join(["=== M3 Pro Manipulator Feedback ===", *self._fmt_arm_and_gripper(), *self._fmt_poses_and_metrics()])


def _build_arg_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(description="M3 Pro manipulator status & grasp CLI.")
  sub = parser.add_subparsers(dest="cmd", required=True)
  st_p = sub.add_parser("status", help="Inspect live arm, gripper, EE pose, and block distance.")
  st_p.add_argument("--watch", action="store_true", help="Refresh status continuously.")
  st_p.add_argument("--timeout", type=float, default=DEFAULT_STATUS_TIMEOUT_SEC, help="Wait timeout (seconds).")
  gr_p = sub.add_parser("grab", help="Publish a grasp prompt on /grasp_prompt.")
  gr_p.add_argument("query", nargs="+", help="Target description, e.g. 'green block' or 'any'.")
  mt_p = sub.add_parser("metrics", help="Display single-JSON mission & grasp metrics.")
  mt_p.add_argument("--path", default=DEFAULT_METRICS_JSON_PATH, help="Metrics JSON file path.")
  mt_p.add_argument("--json", action="store_true", dest="raw_json", help="Print raw JSON output.")
  mt_p.add_argument("--timeout", type=float, default=DEFAULT_STATUS_TIMEOUT_SEC, help="ROS fallback timeout (seconds).")
  sub.add_parser("abort", help="Immediately abort grasp and zero /cmd_vel.")
  return parser


def _run_ros_cli(node: M3ProCliNode, args: argparse.Namespace) -> int:
  if args.cmd == "metrics":
    deadline = time.monotonic() + args.timeout
    while rclpy.ok() and time.monotonic() < deadline and node.mission_metrics is None:
      rclpy.spin_once(node, timeout_sec=ONESHOT_SPIN_TIMEOUT_SEC)
    if node.mission_metrics is None:
      print(f"No metrics available at {args.path} or /m3pro/mission_metrics.")
      return 1
    data = json.loads(node.mission_metrics)
    print(json.dumps(data, indent=2) if args.raw_json else format_metrics_summary(data))
    return 0
  if args.cmd == "status":
    if args.watch:
      while rclpy.ok():
        rclpy.spin_once(node, timeout_sec=WATCH_SPIN_TIMEOUT_SEC)
        print("\033[2J\033[H" + node.render_status(), flush=True); time.sleep(WATCH_REFRESH_PERIOD_SEC)
    deadline = time.monotonic() + args.timeout
    while rclpy.ok() and time.monotonic() < deadline and not (node.joints and node.ee_pose and node.gripper):
      rclpy.spin_once(node, timeout_sec=ONESHOT_SPIN_TIMEOUT_SEC)
    print(node.render_status())
    return 0 if (node.joints is not None and node.ee_pose is not None) else 1
  payload = "abort" if args.cmd == "abort" else " ".join(args.query)
  end_wait = time.monotonic() + PUB_MATCH_TIMEOUT_SEC
  while node.prompt_pub.get_subscription_count() == 0 and time.monotonic() < end_wait:
    rclpy.spin_once(node, timeout_sec=ONESHOT_SPIN_TIMEOUT_SEC)
  node.prompt_pub.publish(String(data=payload)); rclpy.spin_once(node, timeout_sec=POST_PUB_SPIN_SEC)
  print(f"Published /grasp_prompt: {payload!r}")
  return 0


def main(argv: Optional[list[str]] = None) -> int:
  args = _build_arg_parser().parse_args(argv)
  if args.cmd == "metrics" and Path(args.path).is_file():
    try:
      data = json.loads(Path(args.path).read_text(encoding="utf-8"))
      print(json.dumps(data, indent=2) if args.raw_json else format_metrics_summary(data))
      return 0
    except (OSError, ValueError):
      pass
  rclpy.init()
  node = M3ProCliNode()
  try:
    return _run_ros_cli(node, args)
  except KeyboardInterrupt:
    return 0
  finally:
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
  sys.exit(main())
