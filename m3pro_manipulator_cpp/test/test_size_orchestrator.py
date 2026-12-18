#!/usr/bin/env python3
"""Unit tests for size metrics, world catalog, and Max-Heap priority scheduler."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

PKG_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG_ROOT / "scripts"))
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

if __name__ == "__main__":
  unittest.main()
