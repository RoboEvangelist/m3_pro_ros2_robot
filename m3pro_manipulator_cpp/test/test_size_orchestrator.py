#!/usr/bin/env python3
"""Unit tests for size metrics, world catalog, and Max-Heap priority scheduler."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import unittest

os.environ["ROS_DOMAIN_ID"] = "96"
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.parameter import Parameter
from std_msgs.msg import String
PKG_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG_ROOT / "scripts"))
import m3pro_cloud_relay as CR
import m3pro_detector_adapters as DA
import m3pro_metrics_logger as ML
import m3pro_size_orchestrator as SO
import m3pro_size_scheduler as SS

_FOUR_SHUFFLED_CLUSTERS = [
    {"x": 0.30, "y": -0.11, "z": 0.03, "len": 0.035, "wid": 0.030, "h": 0.035, "pts": 20, "conf": 0.8},
    {"x": 0.38, "y": 0.04, "z": 0.05, "len": 0.058, "wid": 0.052, "h": 0.095, "pts": 90, "conf": 0.95},
    {"x": 0.27, "y": 0.12, "z": 0.02, "len": 0.024, "wid": 0.022, "h": 0.025, "pts": 15, "conf": 0.75},
    {"x": 0.34, "y": -0.02, "z": 0.04, "len": 0.048, "wid": 0.042, "h": 0.055, "pts": 55, "conf": 0.90},
]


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
    clusters = [dict(c) for c in _FOUR_SHUFFLED_CLUSTERS]
    t_end = time.monotonic() + 1.5
    while time.monotonic() < t_end and not (statuses and statuses[-1]["phase"] == "COMPLETED"):
      pub_sc.publish(String(data=json.dumps({"count": 4, "clusters": clusters})))
      ex.spin_once(timeout_sec=0.02)
    self.assertTrue(statuses and statuses[-1]["phase"] == "COMPLETED")
    self.assertEqual(statuses[-1]["detected_count"], 4)
    self.assertEqual([round(q["x"], 2) for q in statuses[-1]["queue"]], [0.38, 0.34, 0.30, 0.27])
    orch.destroy_node(); helper.destroy_node()

  def _run_e2e_harness(self) -> dict:
    params = [Parameter("auto_start", value=True), Parameter("survey_min_frames", value=2),
              Parameter("survey_duration_sec", value=0.04), Parameter("resurvey_duration_sec", value=0.04),
              Parameter("tick_period_sec", value=0.02), Parameter("return_to_origin", value=True)]
    orch = SO.SizeOrchestratorNode(parameter_overrides=params)
    sim = rclpy.create_node("orch_e2e_sim")
    state = {"tid": 0, "ox": 0.0, "picks": [], "places": [], "statuses": [], "ret_vel": False,
             "bad_vel": False, "act": False, "objs": [dict(c) for c in _FOUR_SHUFFLED_CLUSTERS]}
    pub_sc = sim.create_publisher(String, "/m3pro/scene_clusters", 10)
    pub_st = sim.create_publisher(String, "/m3pro/grasp_status", 10)
    pub_od = sim.create_publisher(Odometry, "/odom", 10)
    def on_pr(m: String) -> None:
      if m.data.startswith("pick_xy:"):
        state["act"] = True; state["tid"] += 1
        bx, by = (float(v) for v in m.data[8:].split(","))
        wx, wy = bx + state["ox"], by
        state["ox"] = 0.08
        state["picks"].append((round(wx, 2), round(wy, 2)))
        state["objs"] = [o for o in state["objs"] if abs(o["x"] - wx) > 0.05 or abs(o["y"] - wy) > 0.05]
        pub_st.publish(String(data=json.dumps({"trace_id": state["tid"], "state": "APPROACH_BASE", "place_only": False})))
        pub_st.publish(String(data=json.dumps({"trace_id": state["tid"], "state": "SUCCEEDED", "outcome": "PICKED", "place_only": False})))
      elif m.data.startswith("place_xy:"):
        state["tid"] += 1; state["places"].append(m.data[9:]); state["act"] = False
        pub_st.publish(String(data=json.dumps({"trace_id": state["tid"], "state": "SUCCEEDED", "outcome": "NONE", "place_only": True})))
    def on_vel(m: Twist) -> None:
      if state["act"]: state["bad_vel"] = True
      if m.linear.x < -0.01: state["ret_vel"] = True; state["ox"] = max(0.0, state["ox"] - 0.04)
    for m_t, top, cb in ((String, "/grasp_prompt", on_pr), (Twist, "/cmd_vel", on_vel)):
      sim.create_subscription(m_t, top, cb, 10)
    sim.create_subscription(String, "/m3pro/orchestrator_status", lambda m: state["statuses"].append(json.loads(m.data)), 10)
    ex = SingleThreadedExecutor(); ex.add_node(orch); ex.add_node(sim)
    t_end = time.monotonic() + 5.0
    while time.monotonic() < t_end and not (state["statuses"] and state["statuses"][-1]["phase"] == "COMPLETED"):
      od = Odometry(); od.pose.pose.position.x = state["ox"]; od.pose.pose.orientation.w = 1.0; pub_od.publish(od)
      shifted = [{**o, "x": o["x"] - state["ox"]} for o in state["objs"]]
      pub_sc.publish(String(data=json.dumps({"count": len(shifted), "clusters": shifted})))
      ex.spin_once(timeout_sec=0.02)
    orch.destroy_node(); sim.destroy_node()
    return state

  def test_four_objects_e2e_biggest_to_smallest_and_return(self) -> None:
    if not rclpy.ok(): rclpy.init()
    state = self._run_e2e_harness()
    self.assertEqual(state["picks"], [(0.38, 0.04), (0.34, -0.02), (0.30, -0.11), (0.27, 0.12)])
    self.assertEqual(len(set(state["places"])), 4)
    self.assertTrue(state["ret_vel"] and not state["bad_vel"])
    self.assertEqual(state["statuses"][-1]["phase"], "COMPLETED")
    self.assertEqual((state["statuses"][-1]["picked_count"], state["statuses"][-1]["remaining_count"]), (4, 0))

  def test_launch_wiring_dedup_and_metrics_recall_sync(self) -> None:
    spec = importlib.util.spec_from_file_location("m3pro_auto_launch", PKG_ROOT / "launch" / "m3pro_autonomous_grasp.launch.py")
    assert spec is not None and spec.loader is not None
    al = importlib.util.module_from_spec(spec); spec.loader.exec_module(al)
    acts = al.select_autonomous_nodes(str(PKG_ROOT), False, "any", "", "", "true", al.DEFAULT_WEIGHTS, "true",
                                      enable_orchestrator=True, max_objects=4, running_nodes=set())
    nodes = {a._Node__node_name: a for a in acts if type(a).__name__ == "Node"}
    self.assertIn("m3pro_size_orchestrator", nodes)
    self.assertEqual(len(nodes), 6)
    kstr = lambda k: "".join(getattr(x, "text", str(x)) for x in (k if isinstance(k, tuple) else (k,)))
    vval = lambda v: ("".join(getattr(x, "text", str(x)) for x in v) if isinstance(v, tuple) else v)
    grasp_p = {kstr(k): (vval(v) if not isinstance(vval(v), str) else vval(v).lower() == "true")
               for d in nodes["m3pro_block_grasp_node"]._Node__parameters if isinstance(d, dict) for k, v in d.items()}
    self.assertIs(grasp_p.get("allow_corner_autostart"), False)
    self.assertIs(grasp_p.get("dry_run"), False)
    acts_dedup = al.select_autonomous_nodes(str(PKG_ROOT), "false", "any", "", "", "true", al.DEFAULT_WEIGHTS, "true",
                                            enable_orchestrator=True, running_nodes={"/m3pro_size_orchestrator"})
    self.assertEqual([a._Node__node_name for a in acts_dedup if type(a).__name__ == "Node"].count("m3pro_size_orchestrator"), 0)
    eng = ML.MissionMetricsEngine()
    eng.on_orchestrator_status({"phase": "COMPLETED", "scheduler": "priority_queue", "size_metric": "bbox_volume",
                                "detected_count": 4, "picked_count": 2, "skipped_count": 2,
                                "history": [{"id": 1, "event": "SKIPPED_OVERSIZE"}]})
    eng.on_grasp_status({"trace_id": 1, "plan_seq": 1, "conf": 0.9, "target_xyz": [0.3, 0.0, 0.03]}, 1.0)
    eng.on_grasp_status({"trace_id": 1, "state": "SUCCEEDED", "outcome": "PICKED"}, 1.5)
    snap = eng.snapshot(1.5)
    qr = snap["quality_and_repeatability"]
    self.assertEqual(qr["expected_objects"], 4)
    self.assertAlmostEqual(qr["detection_recall"], 0.25)
    self.assertEqual(snap["orchestrator"]["skipped_count"], 2)
    self.assertEqual(snap["mission_completion"]["outcomes"]["skipped"], 2)
    for ctrl in ("orchestrate", "survey", "pick_xy:0.32,-0.04", "place_xy:0.145,0.165,0.032"):
      self.assertEqual(DA.normalize_target_classes(ctrl), [])

  def test_cloud_relay_prioritizes_above_floor_objects(self) -> None:
    import numpy as np
    pts = np.zeros((4120, 4), dtype="<f4")
    xx, zz = np.meshgrid(np.linspace(-0.20, 0.20, 80, dtype=np.float32), np.linspace(0.25, 0.60, 50, dtype=np.float32))
    pts[:4000, 0], pts[:4000, 1], pts[:4000, 2] = xx.ravel(), 0.20, zz.ravel()
    pts[4000:, 0], pts[4000:, 1], pts[4000:, 2] = np.linspace(-0.04, 0.04, 120, dtype=np.float32), 0.16, 0.45
    out_b, n_out = CR.decimate_pointcloud_bytes(pts.tobytes(), 16, 0, 4, 8, stride=3, max_points=400)
    arr = np.frombuffer(out_b, dtype="<f4").reshape((n_out, 4))
    self.assertGreaterEqual(int(np.count_nonzero(arr[:, 1] < 0.18)), 30)
    self.assertGreater(int(np.count_nonzero(arr[:, 1] >= 0.19)), 10)

if __name__ == "__main__":
  unittest.main()
