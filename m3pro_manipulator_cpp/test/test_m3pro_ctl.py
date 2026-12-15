#!/usr/bin/env python3
"""Unit tests for the lightweight M3 Pro Python CLI (m3pro_ctl.py)."""
from __future__ import annotations

import importlib.util
import math
import os
import sys
import unittest
from pathlib import Path

os.environ["ROS_DOMAIN_ID"] = "97"

import rclpy
from geometry_msgs.msg import PoseStamped
from launch.actions import LogInfo
from launch_ros.actions import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64, Float64MultiArray, String

PKG_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = PKG_ROOT / "scripts" / "m3pro_ctl.py"
LAUNCH_PATH = PKG_ROOT / "launch" / "m3pro_workstation.launch.py"


def _load_mod(name: str, path: Path):
  spec = importlib.util.spec_from_file_location(name, path)
  assert spec is not None and spec.loader is not None
  mod = importlib.util.module_from_spec(spec)
  sys.modules[name] = mod
  spec.loader.exec_module(mod)
  return mod


m3pro_ctl = _load_mod("m3pro_ctl", SCRIPT_PATH)
m3pro_launch = _load_mod("m3pro_workstation_launch", LAUNCH_PATH)


class TestM3ProCtl(unittest.TestCase):
  @classmethod
  def setUpClass(cls) -> None:
    if not rclpy.ok():
      rclpy.init()

  @classmethod
  def tearDownClass(cls) -> None:
    if rclpy.ok():
      rclpy.shutdown()

  def test_quat_to_rpy(self) -> None:
    r, p, y = m3pro_ctl._quat_to_rpy(0.0, 0.0, math.sin(0.25), math.cos(0.25))
    self.assertAlmostEqual(r, 0.0, places=5)
    self.assertAlmostEqual(p, 0.0, places=5)
    self.assertAlmostEqual(y, 0.5, places=5)

  def test_render_status_empty_and_populated(self) -> None:
    node = m3pro_ctl.M3ProCliNode()
    try:
      empty_txt = node.render_status()
      self.assertIn("no /joint_states received", empty_txt)
      self.assertIn("no /m3pro/ee_pose received", empty_txt)
      self.assertIn("no /m3pro/gripper_state received", empty_txt)
      self.assertIn("<none>", empty_txt)

      js = JointState()
      js.position = [0.0, 0.7, -1.5, -1.4, 0.0, -0.5]
      node._on_joints(js)

      ee = PoseStamped()
      ee.pose.position.x = 0.21
      ee.pose.position.y = 0.02
      ee.pose.position.z = 0.14
      ee.pose.orientation.w = 1.0
      node._on_ee(ee)

      grip = Float64MultiArray()
      grip.data = [142.0, -0.75, 0.75, 0.017, 0.0, 1.0]
      node._on_grip(grip)

      bp = PoseStamped()
      bp.pose.position.x = 0.35
      bp.pose.position.y = 0.05
      bp.pose.position.z = 0.03
      bp.pose.orientation.w = 1.0
      node._on_block_pose(bp)
      node._on_block_dist(Float64(data=0.355))
      node._on_status(String(data='{"state":"SUCCEEDED"}'))

      txt = node.render_status()
      self.assertIn("j1..j5 =", txt)
      self.assertIn("wire=142.0 deg", txt)
      self.assertIn("in_jaws=True", txt)
      self.assertIn("dist=0.355 m", txt)
      self.assertIn("SUCCEEDED", txt)
    finally:
      node.destroy_node()

  def test_main_status_timeout_grab_and_abort(self) -> None:
    # Ensure rclpy lifecycle handled cleanly per invocation.
    if rclpy.ok():
      rclpy.shutdown()
    rc_st = m3pro_ctl.main(["status", "--timeout", "0.05"])
    self.assertEqual(rc_st, 1)
    rc_gr = m3pro_ctl.main(["grab", "green", "block"])
    self.assertEqual(rc_gr, 0)
    rc_ab = m3pro_ctl.main(["abort"])
    self.assertEqual(rc_ab, 0)
    if not rclpy.ok():
      rclpy.init()

  def test_launch_skips_already_running_nodes(self) -> None:
    self.assertIsInstance(m3pro_launch._query_running_nodes(), set)

    all_new = m3pro_launch.select_nodes_to_launch(str(PKG_ROOT), "true", "any", running_nodes=set())
    nodes_all = [a for a in all_new if isinstance(a, Node)]
    self.assertEqual([n._Node__node_name for n in nodes_all], [
        "m3pro_robot_state_publisher", "m3pro_arm_feedback_node", "m3pro_block_grasp_node"])

    partial = m3pro_launch.select_nodes_to_launch(
        str(PKG_ROOT), "true", "any",
        running_nodes={"/robot_state_publisher", "/m3pro_arm_feedback_node"})
    nodes_part = [a for a in partial if isinstance(a, Node)]
    logs_part = [a for a in partial if isinstance(a, LogInfo)]
    self.assertEqual([n._Node__node_name for n in nodes_part], ["m3pro_block_grasp_node"])
    self.assertEqual(len(logs_part), 2)

    all_busy = m3pro_launch.select_nodes_to_launch(
        str(PKG_ROOT), "true", "any",
        running_nodes={"/m3pro_robot_state_publisher", "/m3pro_arm_feedback_node",
                       "/m3pro_block_grasp_node"})
    self.assertEqual([a for a in all_busy if isinstance(a, Node)], [])
    self.assertEqual(len([a for a in all_busy if isinstance(a, LogInfo)]), 3)


if __name__ == "__main__":
  unittest.main()
