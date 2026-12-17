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
import yaml
from arm_msgs.msg import ArmJoint, ArmJoints
from geometry_msgs.msg import Twist
from rclpy.executors import SingleThreadedExecutor
from rclpy.parameter import Parameter
from sensor_msgs.msg import Image
from std_msgs.msg import Float32, Int16MultiArray, String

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
MB = _load_mod("m3pro_mcu_bridge", os.path.join(SCRIPTS_DIR, "m3pro_mcu_bridge.py"))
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

    for st in ("LOWER_ABANDON", "RELEASE_ABANDON", "RELEASE_RETRACT", "ABANDONED", "FAILED", "IDLE"):
      node._on_status(String(data=json.dumps({"state": st})))
      node._last_infer_s = 0.0
      node._on_image(img)
    self.assertEqual(calls["n"], 1)

    node._on_status(String(data=json.dumps({"state": "ACQUIRE_TARGET"})))
    node._last_infer_s = 0.0
    node._on_image(img)
    self.assertEqual(calls["n"], 2)

    node._on_prompt(String(data="put down"))
    node._last_infer_s = 0.0
    node._on_image(img)
    self.assertEqual(calls["n"], 2)
    node._on_prompt(String(data="red cylinder"))
    node._last_infer_s = 0.0
    node._on_image(img)
    self.assertEqual(calls["n"], 3)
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
    self.assertEqual([type(a).__name__ for a in actions_fresh].count("Node"), 5)
    actions_dedup = AL.select_autonomous_nodes(
        PKG_DIR, "true", "any", "red cylinder", "", "true", AL.DEFAULT_WEIGHTS, "true",
        running_nodes={"/m3pro_robot_bringup", "/m3pro_arm_feedback_node"})
    self.assertEqual([type(a).__name__ for a in actions_dedup].count("Node"), 3)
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

    # Cloud relay keeps finite workspace points and preserves full-density ROI.
    pts = np.zeros((20, 4), dtype="<f4")
    pts[:10, 2] = 0.75
    pts[10:15, 2] = np.nan
    pts[15:, 2] = 3.0
    raw_out, n_out = CR.decimate_pointcloud_bytes(pts.tobytes(), 16, 0, 4, 8, stride=2, min_z=0.08, max_z=1.25)
    self.assertEqual(n_out, 5)
    mid = np.zeros((10, 4), dtype="<f4")
    mid[:, 2] = 0.52
    _, n_mid = CR.decimate_pointcloud_bytes(mid.tobytes(), 16, 0, 4, 8, stride=6, min_z=0.08, max_z=0.95)
    self.assertEqual(n_mid, 5)
    self.assertEqual(len(raw_out), 80)
    near_pts = np.zeros((36, 4), dtype="<f4")
    near_pts[:, 2] = 0.22
    _, near_n = CR.decimate_pointcloud_bytes(near_pts.tobytes(), 16, 0, 4, 8, stride=12, min_z=0.08, max_z=0.95)
    self.assertEqual(near_n, 9)

    cloud_roi = np.zeros((230, 4), dtype="<f4")
    cloud_roi[:200, 0] = -0.29 + np.arange(200, dtype=np.float32) * 0.0001
    cloud_roi[:200, 1] = -0.21
    cloud_roi[:200, 2] = 0.50
    for k in range(30):
      cloud_roi[200 + k, 0] = ((k - 15) / 480.0) * 0.45
      cloud_roi[200 + k, 1] = (-100.0 / 480.0) * 0.45
      cloud_roi[200 + k, 2] = 0.45
    roi_bytes, roi_n = CR.decimate_pointcloud_bytes(
        cloud_roi.tobytes(), 16, 0, 4, 8, stride=10, min_z=0.08, max_z=0.95,
        max_points=100, roi_xyxy=(300, 100, 360, 180), intrinsics=(480.0, 480.0, 320.0, 240.0))
    out_arr = np.frombuffer(roi_bytes, dtype="<f4").reshape((roi_n, 4))[:, :3]
    self.assertEqual(roi_n, len({tuple(np.round(r, 6)) for r in out_arr}))
    self.assertGreater(roi_n, 30)
    self.assertLessEqual(roi_n, 100)
    roi_only = out_arr[np.isclose(out_arr[:, 2], 0.45, atol=1e-5)]
    self.assertEqual(roi_only.shape[0], 30)

    # In-memory bundle compiles cleanly and remote script includes kin_srv + mcu_bridge.
    ad_src = (Path(SCRIPTS_DIR) / "m3pro_detector_adapters.py").read_text(encoding="utf-8")
    nd_src = (Path(SCRIPTS_DIR) / "m3pro_detector_2d_node.py").read_text(encoding="utf-8")
    bundled = BR.bundle_detector_2d_script(ad_src, nd_src)
    compile(bundled, "<m3pro_detector_bundle>", "exec")
    full_script = BR.build_remote_supervisor_script(
        30, True, BR.DEFAULT_WEIGHTS, "", "p", "print('m3pro_detector_2d_node')",
        cloud_relay_src="print('m3pro_cloud_relay')", mcu_bridge_src="print('m3pro_mcu_bridge')")
    self.assertIn("kin_srv", full_script)
    self.assertIn("m3pro_mcu_bridge", full_script)
    self.assertNotIn("yahboom_oled", full_script)
    self.assertNotIn("micro_ros_agent", full_script)
    self.assertNotIn("@", full_script)
    self.assertIsNone(re.search(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", full_script))

    actions_remote = AL.select_autonomous_nodes(
        PKG_DIR, "false", "any", "red cylinder", "user@host", "true", AL.DEFAULT_WEIGHTS, "true",
        detector_backend="rtdetr", pointcloud_backend="euclidean_3d", use_remote_relay=True,
        running_nodes=set())
    self.assertEqual([type(a).__name__ for a in actions_remote].count("Node"), 5)
    node_params = {}
    for act in actions_remote:
      if type(act).__name__ != "Node":
        continue
      pd = {}
      for entry in act._Node__parameters:
        if isinstance(entry, dict):
          for k, v in entry.items():
            ks = "".join(getattr(x, "text", str(x)) for x in (k if isinstance(k, tuple) else (k,)))
            vs = "".join(getattr(x, "text", str(x)) for x in v) if isinstance(v, tuple) else v
            pd[ks] = yaml.safe_load(vs) if isinstance(vs, str) else vs
      node_params[act._Node__node_name] = pd
    self.assertEqual(node_params["m3pro_arm_feedback_node"]["arm6_topic"], "/m3pro/remote_arm6_joints")
    self.assertEqual(node_params["m3pro_block_grasp_node"]["cmd_vel_topic"], "/m3pro/remote_cmd_vel")
    self.assertEqual(node_params["m3pro_block_grasp_node"]["arm6_topic"], "/m3pro/remote_arm6_joints")
    self.assertEqual(node_params["m3pro_robot_bringup"]["arm6_topic"], "/m3pro/remote_arm6_joints")

  def test_mcu_bridge_forwards_and_tracks_readiness(self) -> None:
    bridge = MB.McuBridgeNode(parameter_overrides=[Parameter("status_period_sec", Parameter.Type.DOUBLE, 0.05)])
    obs = rclpy.create_node("mcu_bridge_test_obs")
    got = {"arm6": [], "arm1": [], "vel": [], "batt": [], "status": []}
    obs.create_subscription(ArmJoints, "/arm6_joints", lambda m: got["arm6"].append(m.joint1), 10)
    obs.create_subscription(ArmJoint, "/arm_joint", lambda m: got["arm1"].append(m.joint), 10)
    obs.create_subscription(Twist, "/cmd_vel", lambda m: got["vel"].append(m.linear.x), 10)
    obs.create_subscription(Float32, "/m3pro/battery", lambda m: got["batt"].append(m.data), 10)
    obs.create_subscription(String, "/m3pro/mcu_bridge_status", lambda m: got["status"].append(json.loads(m.data)), 10)
    pub_arm6 = obs.create_publisher(ArmJoints, "/m3pro/remote_arm6_joints", 10)
    pub_arm1 = obs.create_publisher(ArmJoint, "/m3pro/remote_arm_joint", 10)
    pub_vel = obs.create_publisher(Twist, "/m3pro/remote_cmd_vel", 10)
    pub_batt = obs.create_publisher(Float32, "/battery", 10)

    ex = SingleThreadedExecutor()
    ex.add_node(bridge)
    ex.add_node(obs)
    for _ in range(30):
      ex.spin_once(timeout_sec=0.02)
      if pub_arm6.get_subscription_count() >= 1 and got["status"]:
        break
    pub_arm6.publish(ArmJoints(joint1=90, joint2=130, joint3=0, joint4=5, joint5=90, joint6=30, time=1800))
    pub_arm1.publish(ArmJoint(id=6, joint=110, time=400))
    tw = Twist()
    tw.linear.x = 0.06
    pub_vel.publish(tw)
    pub_batt.publish(Float32(data=11.05))
    for _ in range(50):
      ex.spin_once(timeout_sec=0.02)
      if (got["arm6"] and got["arm1"] and got["vel"] and got["batt"] and
          any(s.get("arm6_forwarded", 0) >= 1 and s.get("cmd_vel_forwarded", 0) >= 1 for s in got["status"])):
        break
    self.assertEqual(got["arm6"][-1], 90)
    self.assertEqual(got["arm1"][-1], 110)
    self.assertAlmostEqual(got["vel"][0], 0.06)
    self.assertAlmostEqual(got["batt"][-1], 11.05, places=3)
    last_st = got["status"][-1]
    self.assertTrue(last_st["ready"])
    self.assertGreaterEqual(last_st["arm6_forwarded"], 1)
    self.assertGreaterEqual(last_st["cmd_vel_forwarded"], 1)
    self.assertAlmostEqual(last_st["battery_v"], 11.05, places=2)

    bridge.stop_base_if_active()
    for _ in range(15):
      ex.spin_once(timeout_sec=0.02)
      if len(got["vel"]) >= 2:
        break
    self.assertAlmostEqual(got["vel"][-1], 0.0)
    ex.shutdown()
    obs.destroy_node()
    bridge.destroy_node()


if __name__ == "__main__":
  unittest.main()
