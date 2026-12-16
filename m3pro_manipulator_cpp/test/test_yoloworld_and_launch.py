#!/usr/bin/env python3
"""Unit tests for YOLO-World node, streamed robot bringup, and autonomous launch."""
from __future__ import annotations

import importlib.util
import json
import os
import re
import unittest

os.environ["ROS_DOMAIN_ID"] = "97"
import numpy as np
import rclpy
from rclpy.parameter import Parameter
from sensor_msgs.msg import Image
from std_msgs.msg import Int16MultiArray, String

PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(PKG_DIR, "scripts")
LAUNCH_DIR = os.path.join(PKG_DIR, "launch")


def _load_mod(name: str, path: str):
  spec = importlib.util.spec_from_file_location(name, path)
  assert spec is not None and spec.loader is not None
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  return mod


YW = _load_mod("m3pro_yoloworld_node", os.path.join(SCRIPTS_DIR, "m3pro_yoloworld_node.py"))
BR = _load_mod("m3pro_robot_bringup", os.path.join(SCRIPTS_DIR, "m3pro_robot_bringup.py"))
AL = _load_mod("m3pro_auto_launch", os.path.join(LAUNCH_DIR, "m3pro_autonomous_grasp.launch.py"))


class YoloWorldHelpersTest(unittest.TestCase):
  def test_normalize_target_classes_aliases_and_stops(self) -> None:
    self.assertEqual(
        YW.normalize_target_classes("Grab the Red Cylinder"),
        ["red cylinder", "red block", "red can"])
    self.assertEqual(YW.normalize_target_classes("pick up a blue block"), ["blue block"])
    for stop_cmd in ("", "grab", "abort", "stop now", "put down", "place object"):
      self.assertEqual(YW.normalize_target_classes(stop_cmd), [])

  def test_decode_ros_image_bgr_and_rgb(self) -> None:
    rgb = bytes([255, 0, 10, 0, 0, 128, 0, 0])  # width=2, height=1, step=8
    bgr = YW.decode_ros_image_bgr("rgb8", 2, 1, 8, rgb)
    self.assertIsNotNone(bgr)
    self.assertEqual(bgr.tolist(), [[[10, 0, 255], [128, 0, 0]]])
    self.assertIsNone(YW.decode_ros_image_bgr("mono8", 2, 1, 8, rgb))
    self.assertIsNone(YW.decode_ros_image_bgr("bgr8", 0, 1, 8, rgb))

  def test_select_best_box_rejects_oversized_and_low_conf(self) -> None:
    boxes = [
        (0, 0, 620, 460, 0.99),   # >65% frame area -> rejected
        (100, 100, 180, 180, 0.12),  # below min_conf -> rejected
        (260, 200, 380, 320, 0.52),  # centered valid box -> selected
    ]
    best = YW.select_best_box(boxes, 640, 480, 0.18)
    self.assertIsNotNone(best)
    self.assertEqual(best[0], [260, 200, 380, 320])
    self.assertAlmostEqual(best[1], 0.52)


class YoloWorldAndBringupRosTest(unittest.TestCase):
  @classmethod
  def setUpClass(cls) -> None:
    rclpy.init()

  @classmethod
  def tearDownClass(cls) -> None:
    if rclpy.ok():
      rclpy.shutdown()

  def test_node_publishes_and_pauses_during_close_gripper(self) -> None:
    calls = {"n": 0}
    def fake_det(_frame, _classes, _conf):
      calls["n"] += 1
      return [(280, 200, 360, 300, 0.71)]

    node = YW.YoloWorldNode(
        detector_fn=fake_det,
        parameter_overrides=[
            Parameter("initial_prompt", Parameter.Type.STRING, "red cylinder"),
            Parameter("max_inference_hz", Parameter.Type.DOUBLE, 200.0),
        ])
    corners: list[list[int]] = []
    dets: list[dict] = []
    obs = rclpy.create_node("yw_test_obs")
    obs.create_subscription(Int16MultiArray, "/corner_xy", lambda m: corners.append(list(m.data)), 10)
    obs.create_subscription(String, "/m3pro/yolo_detection", lambda m: dets.append(json.loads(m.data)), 10)
    img = Image()
    img.width, img.height, img.step, img.encoding = 640, 480, 640 * 3, "bgr8"
    img.data = bytes(640 * 480 * 3)

    node._on_image(img)
    for _ in range(20):
      rclpy.spin_once(obs, timeout_sec=0.05)
      if corners and dets:
        break
    self.assertEqual(calls["n"], 1)
    self.assertEqual(corners[-1], [280, 200, 360, 300])
    self.assertEqual(dets[-1]["classes"], ["red cylinder", "red block", "red can"])

    node._on_status(String(data=json.dumps({"state": "CLOSE_GRIPPER"})))
    node._on_image(img)
    self.assertEqual(calls["n"], 1)  # Paused so GPU load does not bias INA3221 grip sensing.

    node._on_status(String(data=json.dumps({"state": "ACQUIRE_TARGET"})))
    node._last_infer_s = 0.0
    node._on_image(img)
    self.assertEqual(calls["n"], 2)

    node._on_prompt(String(data="put down"))
    node._last_infer_s = 0.0
    node._on_image(img)
    self.assertEqual(calls["n"], 2)
    obs.destroy_node()
    node.destroy_node()

  def test_remote_bringup_script_safety_and_autonomous_launch_dedup(self) -> None:
    script = BR.build_remote_supervisor_script(
        30, True, BR.DEFAULT_WEIGHTS, "red cylinder",
        "print('m3pro_power_monitor')", "print('m3pro_yoloworld_node')")
    self.assertIn("ROS_DOMAIN_ID=30", script)
    self.assertIn("dabai_dcw2.launch.py", script)
    self.assertIn("enable_colored_point_cloud:=true", script)
    self.assertIn("os.killpg", script)
    self.assertNotIn("yahboom_oled", script)
    self.assertNotIn("micro_ros_agent", script)
    self.assertNotIn("@", script)
    self.assertIsNone(re.search(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", script))

    actions_fresh = AL.select_autonomous_nodes(
        PKG_DIR, "true", "any", "red cylinder", "", "true", AL.DEFAULT_WEIGHTS, "true",
        running_nodes=set())
    self.assertEqual([type(a).__name__ for a in actions_fresh].count("Node"), 4)
    actions_dedup = AL.select_autonomous_nodes(
        PKG_DIR, "true", "any", "red cylinder", "", "true", AL.DEFAULT_WEIGHTS, "true",
        running_nodes={"/m3pro_robot_bringup", "/m3pro_arm_feedback_node"})
    self.assertEqual([type(a).__name__ for a in actions_dedup].count("Node"), 2)
    self.assertEqual([type(a).__name__ for a in actions_dedup].count("LogInfo"), 2)


if __name__ == "__main__":
  unittest.main()
