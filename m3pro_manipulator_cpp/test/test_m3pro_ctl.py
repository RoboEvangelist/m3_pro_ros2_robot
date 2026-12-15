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
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64, Float64MultiArray, String

SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "m3pro_ctl.py"
SPEC = importlib.util.spec_from_file_location("m3pro_ctl", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
m3pro_ctl = importlib.util.module_from_spec(SPEC)
sys.modules["m3pro_ctl"] = m3pro_ctl
SPEC.loader.exec_module(m3pro_ctl)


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


if __name__ == "__main__":
  unittest.main()
