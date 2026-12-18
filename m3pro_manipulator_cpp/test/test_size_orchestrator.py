#!/usr/bin/env python3
"""Unit tests for size metrics, world catalog, and Max-Heap priority scheduler."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
import unittest

os.environ["ROS_DOMAIN_ID"] = "96"
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.parameter import Parameter
from std_msgs.msg import String
PKG_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG_ROOT / "scripts"))
import m3pro_size_orchestrator as SO
import m3pro_size_scheduler as SS


class TestSizeScheduler(unittest.TestCase):
  def test_metrics_and_factory(self) -> None:
    obj = SS.SceneObject3D(1, 0.3, 0.0, 0.03, 0.05, 0.04, 0.08, 0.0, 40, 0.9, hits=2)
    self.assertAlmostEqual(SS.SizeMetricFactory.create("bbox_volume").score(obj), 0.00016)
    self.assertAlmostEqual(SS.SizeMetricFactory.create("footprint_area").score(obj), 0.0020)
    self.assertAlmostEqual(SS.SizeMetricFactory.create("max_span").score(obj), 0.08)
    with self.assertRaises(ValueError): SS.SizeMetricFactory.create("invalid_metric")
    with self.assertRaises(ValueError): SS.SchedulerFactory.create("invalid_scheduler")

  def test_max_heap_biggest_first_and_skip_recovery(self) -> None:
    objs = [
        SS.SceneObject3D(1, 0.30, -0.05, 0.03, 0.035, 0.030, 0.035, 0.0, 20, 0.8, hits=2),
        SS.SceneObject3D(2, 0.36, 0.04, 0.05, 0.058, 0.052, 0.095, 0.0, 90, 0.95, hits=2),
        SS.SceneObject3D(3, 0.28, 0.07, 0.02, 0.024, 0.022, 0.025, 0.0, 15, 0.75, hits=2),
        SS.SceneObject3D(4, 0.34, -0.02, 0.04, 0.048, 0.042, 0.055, 0.0, 55, 0.90, hits=2),
    ]
    sched, metric = SS.SchedulerFactory.create("priority_queue"), SS.SizeMetricFactory.create("bbox_volume")
    sched.rebuild(objs, metric, (0.0, 0.0))
    order = []
    while (nxt := sched.pop_next()) is not None:
      order.append(nxt.obj_id)
      sched.mark_resolved(nxt.obj_id, "SKIPPED" if nxt.obj_id == 4 else "PICKED")
    self.assertEqual(order, [2, 4, 1, 3])
    sched.rebuild(objs, metric)
    self.assertIsNone(sched.peek_next())

  def test_catalog_se2_merge_and_exclusion(self) -> None:
    import math
    cat = SS.SceneCatalog(merge_radius_m=0.06, min_confirm_hits=2)
    cat.add_exclusion_world(0.145, 0.165, 0.075)
    raw = [
        {"x": 0.30, "y": -0.05, "z": 0.03, "len": 0.04, "wid": 0.03, "h": 0.04, "pts": 25, "conf": 0.85},
        {"x": 0.145, "y": 0.165, "z": 0.03, "len": 0.09, "wid": 0.09, "h": 0.09, "pts": 99, "conf": 0.99},
    ]
    cat.ingest_clusters(raw, (0.0, 0.0, 0.0))
    self.assertEqual(len(cat.confirmed_pending()), 0)
    # Robot translated +0.10 m in X sees same object shifted -0.10 m in base_link -> same world XY!
    shifted = [{"x": 0.20, "y": -0.05, "z": 0.03, "len": 0.04, "wid": 0.03, "h": 0.04, "pts": 28, "conf": 0.9}]
    cat.ingest_clusters(shifted, (0.10, 0.0, 0.0))
    self.assertEqual(cat.total_known_count(), 1)
    pending = cat.confirmed_pending()
    self.assertEqual(len(pending), 1)
    bx, by = SS.SceneCatalog.world_to_base(pending[0].x_m, pending[0].y_m, (0.10, 0.0, math.pi / 2.0))
    self.assertAlmostEqual(bx, -0.05, delta=0.01)
    self.assertAlmostEqual(by, -0.20, delta=0.01)

  def test_orchestrator_survey_only_ranks_four_objects(self) -> None:
    if not rclpy.ok(): rclpy.init()
    params = [Parameter("auto_start", value=True), Parameter("survey_only", value=True),
              Parameter("survey_min_frames", value=2), Parameter("survey_duration_sec", value=0.05),
              Parameter("tick_period_sec", value=0.02)]
    orch = SO.SizeOrchestratorNode(parameter_overrides=params)
    helper = rclpy.create_node("orch_survey_tester")
    statuses = []
    helper.create_subscription(String, "/m3pro/orchestrator_status", lambda m: statuses.append(json.loads(m.data)), 10)
    pub_sc = helper.create_publisher(String, "/m3pro/scene_clusters", 10)
    ex = SingleThreadedExecutor(); ex.add_node(orch); ex.add_node(helper)
    clusters = [{"x": 0.30, "y": -0.11, "z": 0.03, "len": 0.035, "wid": 0.030, "h": 0.035, "pts": 20, "conf": 0.8},
                {"x": 0.38, "y": 0.04, "z": 0.05, "len": 0.058, "wid": 0.052, "h": 0.095, "pts": 90, "conf": 0.95},
                {"x": 0.27, "y": 0.12, "z": 0.02, "len": 0.024, "wid": 0.022, "h": 0.025, "pts": 15, "conf": 0.75},
                {"x": 0.34, "y": -0.02, "z": 0.04, "len": 0.048, "wid": 0.042, "h": 0.055, "pts": 55, "conf": 0.90}]
    t_end = time.monotonic() + 1.5
    while time.monotonic() < t_end and not (statuses and statuses[-1]["phase"] == "COMPLETED"):
      pub_sc.publish(String(data=json.dumps({"count": 4, "clusters": clusters})))
      ex.spin_once(timeout_sec=0.02)
    self.assertTrue(statuses and statuses[-1]["phase"] == "COMPLETED")
    self.assertEqual(statuses[-1]["detected_count"], 4)
    self.assertEqual([round(q["x"], 2) for q in statuses[-1]["queue"]], [0.38, 0.34, 0.30, 0.27])
    orch.destroy_node(); helper.destroy_node()

if __name__ == "__main__":
  unittest.main()
