#!/usr/bin/env python3
"""Unit tests for the Python single-JSON mission metrics logger."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest

os.environ["ROS_DOMAIN_ID"] = "97"
PKG_ROOT = Path(__file__).resolve().parent.parent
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


if __name__ == "__main__":
  unittest.main()
