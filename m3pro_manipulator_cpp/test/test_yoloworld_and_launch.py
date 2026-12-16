#!/usr/bin/env python3
"""Unit tests for YOLO-World node, streamed robot bringup, and autonomous launch."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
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
AD = _load_mod("m3pro_detector_adapters", os.path.join(SCRIPTS_DIR, "m3pro_detector_adapters.py"))
CR = _load_mod("m3pro_cloud_relay", os.path.join(SCRIPTS_DIR, "m3pro_cloud_relay.py"))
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
    script_empty = BR.build_remote_supervisor_script(30, True, BR.DEFAULT_WEIGHTS, "", "p", "y")
    self.assertNotIn("initial_prompt:=", script_empty)

    actions_fresh = AL.select_autonomous_nodes(
        PKG_DIR, "true", "any", "red cylinder", "", "true", AL.DEFAULT_WEIGHTS, "true",
        running_nodes=set())
    self.assertEqual([type(a).__name__ for a in actions_fresh].count("Node"), 4)
    actions_dedup = AL.select_autonomous_nodes(
        PKG_DIR, "true", "any", "red cylinder", "", "true", AL.DEFAULT_WEIGHTS, "true",
        running_nodes={"/m3pro_robot_bringup", "/m3pro_arm_feedback_node"})
    self.assertEqual([type(a).__name__ for a in actions_dedup].count("Node"), 2)
    self.assertEqual([type(a).__name__ for a in actions_dedup].count("LogInfo"), 2)

  def test_detector_2d_factory_rtdetr_yolo_hsv_and_cloud_relay(self) -> None:
    avail = AD.Detector2DFactory.available_backends()
    for b in ("hsv", "rtdetr", "yolo", "yoloworld"):
      self.assertIn(b, avail)
    with self.assertRaises(ValueError):
      AD.Detector2DFactory.create("unknown_model")

    class _FakeBoxes:
      xyxy = np.array([[100, 120, 180, 220], [300, 100, 380, 200]], dtype=np.float32)
      conf = np.array([0.82, 0.91], dtype=np.float32)
      cls = np.array([0, 1], dtype=np.float32)
      def __len__(self): return 2

    class _FakeRes:
      boxes = _FakeBoxes()
      names = {0: "cup", 1: "bottle"}

    class _FakeModel:
      def __init__(self): self.calls = 0
      def set_classes(self, _c): pass
      def predict(self, _img, **_kw):
        self.calls += 1
        return [_FakeRes()]

    rtdetr = AD.Detector2DFactory.create("rtdetr", model_factory=_FakeModel)
    rtdetr.warmup()
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    cup_dets = rtdetr.detect(frame, ["red cup"], 0.2)
    self.assertEqual(len(cup_dets), 1)
    self.assertEqual(cup_dets[0].label, "cup")

    yolo = AD.Detector2DFactory.create("yolo", model_factory=_FakeModel)
    self.assertEqual(len(yolo.detect(frame, ["bottle"], 0.2)), 1)

    hsv = AD.Detector2DFactory.create("hsv")
    frame[80:160, 100:180] = (15, 15, 230)
    hsv_dets = hsv.detect(frame, ["red cylinder"], 0.1)
    self.assertEqual(len(hsv_dets), 1)
    self.assertEqual(hsv.backend_name, "hsv")

    # Cloud relay keeps finite workspace points and caps size cleanly.
    pts = np.zeros((20, 4), dtype="<f4")
    pts[:10, 2] = 0.45
    pts[10:15, 2] = np.nan
    pts[15:, 2] = 3.0
    raw_out, n_out = CR.decimate_pointcloud_bytes(pts.tobytes(), 16, 0, 4, 8, stride=2, min_z=0.08, max_z=1.25)
    self.assertEqual(n_out, 5)
    self.assertEqual(len(raw_out), 80)

    # In-memory bundle compiles cleanly without writing files to robot.
    ad_src = (Path(SCRIPTS_DIR) / "m3pro_detector_adapters.py").read_text(encoding="utf-8")
    nd_src = (Path(SCRIPTS_DIR) / "m3pro_detector_2d_node.py").read_text(encoding="utf-8")
    bundled = BR.bundle_detector_2d_script(ad_src, nd_src)
    compile(bundled, "<m3pro_detector_bundle>", "exec")
    actions_remote = AL.select_autonomous_nodes(
        PKG_DIR, "false", "any", "red cylinder", "user@host", "true", AL.DEFAULT_WEIGHTS, "true",
        detector_backend="rtdetr", pointcloud_backend="euclidean_3d", use_remote_relay=True,
        running_nodes=set())
    self.assertEqual([type(a).__name__ for a in actions_remote].count("Node"), 4)


if __name__ == "__main__":
  unittest.main()
