#!/usr/bin/env python3
"""Unit tests for the Python single-JSON mission metrics logger."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest

os.environ["ROS_DOMAIN_ID"] = "97"
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.parameter import Parameter
from std_msgs.msg import Float32, String
PKG_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG_ROOT / "scripts"))
import m3pro_metrics_collectors as MC
SPEC = importlib.util.spec_from_file_location("m3pro_metrics_logger", PKG_ROOT / "scripts" / "m3pro_metrics_logger.py")
assert SPEC is not None and SPEC.loader is not None
ML = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ML)


class TestMissionMetricsEngine(unittest.TestCase):
  def test_entropy_energy_p95_and_single_json_overwrite(self) -> None:
    eng = ML.MissionMetricsEngine(max_power_gap_sec=5.0)
    self.assertEqual(eng.binary_shannon_entropy(1.0), 0.0)
    self.assertAlmostEqual(eng.binary_shannon_entropy(0.5), 1.0, places=6)
    self.assertAlmostEqual(eng.outcome_shannon_entropy((2, 2, 2, 2)), 2.0, places=6)
    self.assertEqual(eng.outcome_shannon_entropy((3, 0, 0, 0)), 0.0)
    t = 10.0
    eng.on_power_sample(10.0, 0.5, 0.5, t)
    self.assertFalse(eng.on_grasp_status({"trace_id": 1, "outcome": "ACTIVE", "dry_run": False, "place_only": False, "plan_seq": 1, "plan_us": 150.0, "conf": 0.5, "spread_mm": 2.0, "angle_retries": 0, "approach_retries": 1}, t + 0.5))
    for i in range(2, 21):
      eng.on_grasp_status({"trace_id": 1, "outcome": "ACTIVE", "dry_run": False, "place_only": False, "plan_seq": i, "plan_us": 100.0 + 10.0 * i, "conf": 0.5, "spread_mm": 2.0, "angle_retries": 1, "approach_retries": 1}, t + 0.6)
    eng.on_power_sample(10.0, 0.5, 0.5, t + 2.0)
    self.assertTrue(eng.on_grasp_status({"trace_id": 1, "outcome": "PICKED", "dry_run": False, "place_only": False, "plan_seq": 20, "angle_retries": 1, "approach_retries": 1}, t + 2.0))
    self.assertFalse(eng.on_grasp_status({"trace_id": 2, "outcome": "PICKED", "dry_run": True, "place_only": False}, t + 3.0))
    s = eng.snapshot(t + 3.0)
    self.assertEqual(s["mission_completion"]["picked"], 1); self.assertEqual(s["grasp_attempts"]["total"], 1)
    self.assertEqual(s["grasp_attempts"]["angle_retries"], 1); self.assertEqual(s["grasp_attempts"]["approach_retries"], 1)
    self.assertAlmostEqual(s["planning_time_us"]["p95"], 290.0, places=2)
    self.assertAlmostEqual(s["entropy_bits"]["detection_binary_mean"], 1.0, places=4)
    self.assertAlmostEqual(s["energy_joules"]["mission_total_j"], 20.0, places=3)
    with tempfile.TemporaryDirectory() as tmpd:
      jpath = Path(tmpd) / "m3pro_metrics.json"
      self.assertTrue(ML.write_single_json_atomic(str(jpath), s))
      eng.on_grasp_status({"trace_id": 3, "outcome": "SKIPPED", "dry_run": False, "place_only": False}, t + 4.0)
      self.assertTrue(ML.write_single_json_atomic(str(jpath), eng.snapshot(t + 4.0)))
      self.assertEqual(list(Path(tmpd).iterdir()), [jpath])
      self.assertEqual(json.loads(jpath.read_text(encoding="utf-8"))["mission_completion"]["outcomes"]["skipped"], 1)


  def test_metrics_logger_ros_node_overwrites_single_json(self) -> None:
    rclpy.init()
    with tempfile.TemporaryDirectory() as tmpd:
      jpath = Path(tmpd) / "single.json"
      logger = ML.MetricsLoggerNode(parameter_overrides=[
          Parameter("metrics_json_path", Parameter.Type.STRING, str(jpath)),
          Parameter("flush_period_sec", Parameter.Type.DOUBLE, 0.2)])
      pub_node = rclpy.create_node("metrics_test_pub")
      rx: list[dict] = []
      pub_node.create_subscription(String, "/m3pro/mission_metrics", lambda m: rx.append(json.loads(m.data)), 10)
      p_st = pub_node.create_publisher(String, "/m3pro/grasp_status", 10)
      p_rv = pub_node.create_publisher(Float32, "/m3pro/rail_voltage_v", 10)
      p_sc = pub_node.create_publisher(Float32, "/m3pro/soc_current_a", 10)
      ex = SingleThreadedExecutor(); ex.add_node(logger); ex.add_node(pub_node)
      try:
        for _ in range(15):
          ex.spin_once(timeout_sec=0.02)
          if p_st.get_subscription_count() >= 1 and p_rv.get_subscription_count() >= 1 and p_sc.get_subscription_count() >= 1: break
        p_sc.publish(Float32(data=1.0)); p_rv.publish(Float32(data=11.0))
        p_st.publish(String(data=json.dumps({"trace_id": 1, "outcome": "ACTIVE", "dry_run": False, "place_only": False, "plan_seq": 1, "plan_us": 120.0, "conf": 0.9, "spread_mm": 1.5})))
        for _ in range(10): ex.spin_once(timeout_sec=0.01)
        time.sleep(0.05); p_rv.publish(Float32(data=11.0))
        for _ in range(10): ex.spin_once(timeout_sec=0.01)
        p_st.publish(String(data=json.dumps({"trace_id": 1, "outcome": "PICKED", "dry_run": False, "place_only": False, "plan_seq": 1})))
        for _ in range(30):
          ex.spin_once(timeout_sec=0.02)
          if rx and jpath.exists(): break
        self.assertEqual(list(Path(tmpd).iterdir()), [jpath])
        disk = json.loads(jpath.read_text(encoding="utf-8"))
        self.assertEqual(disk["mission_completion"]["picked"], 1)
        self.assertGreater(disk["energy_joules"]["mission_total_j"], 0.1)
        self.assertEqual(disk["quality_and_repeatability"]["grasping_correctness"], 1.0)
        self.assertEqual(disk["safety"]["peripheral_lidar_intrusions"], 0)
      finally:
        ex.shutdown(); pub_node.destroy_node(); logger.destroy_node()
        if rclpy.ok(): rclpy.shutdown()

  def test_pluggable_collectors_bottleneck_quality_and_safety(self) -> None:
    spd = MC.StageSpeedAndBottleneckCollector()
    spd.on_detector_status({"frames": 5, "last_latency_ms": 18.0})
    spd.on_status({"trace_id": 1, "state": "ACQUIRE_TARGET", "outcome": "ACTIVE", "plan_seq": 1, "plan_us": 200.0}, 1.0)
    spd.on_status({"trace_id": 1, "state": "APPROACH_BASE", "outcome": "ACTIVE", "plan_seq": 1}, 1.2)
    spd.on_status({"trace_id": 1, "state": "CLOSE_GRIPPER", "outcome": "ACTIVE", "plan_seq": 1}, 2.5)
    spd.on_status({"trace_id": 1, "state": "SUCCEEDED", "outcome": "PICKED", "plan_seq": 1}, 3.0)
    ss = spd.snapshot()
    self.assertEqual(ss["bottleneck_stage"], "base_approach")
    self.assertAlmostEqual(ss["pick_cycle_mean_s"], 2.0, places=3)

  def test_quality_repeatability_and_safety_collectors(self) -> None:
    qty = MC.QualityAndRepeatabilityCollector(expected_objects=2)
    saf = MC.SafetyVicinityCollector()
    for msg, ts in (
        ({"trace_id": 1, "state": "ACQUIRE_TARGET", "outcome": "ACTIVE", "plan_seq": 1, "plan_us": 100.0, "conf": 0.9, "spread_mm": 1.0, "target_xyz": [0.5, 0.1, 0.03]}, 1.0),
        ({"trace_id": 1, "state": "SUCCEEDED", "outcome": "PICKED", "error": "OK", "grip_stop": "CURRENT", "plan_seq": 1}, 3.0),
        ({"trace_id": 2, "state": "ACQUIRE_TARGET", "outcome": "ACTIVE", "plan_seq": 2, "plan_us": 300.0, "conf": 0.85, "spread_mm": 3.0, "target_xyz": [0.5, -0.15, 0.02]}, 4.0),
        ({"trace_id": 2, "state": "ABANDONED", "outcome": "SKIPPED", "error": "INVALID_DEPTH", "plan_seq": 2, "vetoes": 2}, 4.5),
    ):
      qty.on_status(msg, ts); saf.on_status(msg, ts)
    saf.on_peripheral_intrusion({"intrusion": True})
    qs, sfs = qty.snapshot(), saf.snapshot()
    self.assertEqual(qs["distinct_targets_seen"], 2); self.assertAlmostEqual(qs["detection_recall"], 1.0)
    self.assertAlmostEqual(qs["grasping_recall"], 0.5); self.assertAlmostEqual(qs["grasping_correctness"], 1.0)
    self.assertAlmostEqual(qs["pose_spread_mm_max"], 3.0); self.assertGreater(qs["plan_us_std"], 50.0)
    self.assertEqual(sfs["safety_vetoes_total"], 2); self.assertEqual(sfs["peripheral_lidar_intrusions"], 1)

  def test_custom_collector_registration_and_engine_forwarding(self) -> None:
    class _Custom(MC.IMetricCollector):
      @property
      def section_name(self) -> str: return "custom"
      def snapshot(self) -> dict: return {"ok": True}
    eng = ML.MissionMetricsEngine(expected_objects=1)
    eng.register_collector(_Custom())
    eng.on_detector_status({"frames": 2, "last_latency_ms": 12.5})
    eng.on_peripheral_intrusion({"intrusion": True})
    s = eng.snapshot(1.0)
    self.assertEqual(s["custom"], {"ok": True})
    self.assertEqual(s["speed_and_bottlenecks"]["bottleneck_stage"], "detector_2d")
    self.assertEqual(s["safety"]["peripheral_lidar_intrusions"], 1)

  def test_strict_encapsulation_and_python_throughput_gate(self) -> None:
    eng = ML.MissionMetricsEngine(expected_objects=2)
    for obj in (eng, MC.StageSpeedAndBottleneckCollector(), MC.QualityAndRepeatabilityCollector(), MC.SafetyVicinityCollector(), ML.AtomicJsonFileStore("/tmp/unused.json")):
      self.assertTrue(all(k.startswith("_") for k in vars(obj)), msg=f"Public attr in {type(obj).__name__}: {vars(obj)}")
    snap0 = eng.snapshot(0.0); snap0["mission_completion"]["picked"] = 999
    self.assertEqual(eng.snapshot(0.0)["mission_completion"]["picked"], 0)
    t0 = time.monotonic()
    for i in range(1, 501):
      eng.on_power_sample(11.5, 0.7, 0.1, i * 0.02)
      eng.on_grasp_status({"trace_id": i, "state": "SUCCEEDED", "outcome": "PICKED", "plan_seq": i, "plan_us": 120.0, "conf": 0.9, "spread_mm": 1.2}, i * 0.02)
    _ = eng.snapshot(10.0)
    dt_eng = time.monotonic() - t0
    self.assertLess(dt_eng, 0.15)
    with tempfile.TemporaryDirectory() as tmpd:
      jp = Path(tmpd) / "bench.json"
      store = ML.AtomicJsonFileStore(str(jp))
      t1 = time.monotonic()
      self.assertTrue(store.save(eng.snapshot(10.0)))
      self.assertLess(time.monotonic() - t1, 0.05)
      self.assertEqual(list(Path(tmpd).iterdir()), [jp])


if __name__ == "__main__":
  unittest.main()
