#!/usr/bin/env python3
"""Non-preempting Python single-JSON mission metrics engine and atomic writer."""
from __future__ import annotations

from collections import deque
import json
import math
import os
import sys
import time
from typing import Optional

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32, String

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
from m3pro_metrics_collectors import (
    IMetricCollector,
    IMetricsStore,
    QualityAndRepeatabilityCollector,
    SafetyVicinityCollector,
    StageSpeedAndBottleneckCollector,
)

_ENTROPY_EPS = 1e-9
_SECONDS_PER_HOUR = 3600.0
_OUTCOME_KEYS = ("PICKED", "SKIPPED", "FAULT_HOLD", "ESTOP")


def lower_process_priority() -> None:
  """Set SCHED_IDLE or nice(+10) so metrics I/O never preempts control or perception."""
  try:
    os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))
    return
  except (AttributeError, OSError):
    pass
  try:
    os.nice(10)
  except OSError:
    pass


def write_single_json_atomic(target_path: str, payload: dict) -> bool:
  """Atomically overwrite one bounded JSON file in place via temp-write + os.replace."""
  if not target_path:
    return False
  tmp_path = f"{target_path}.tmp"
  data = json.dumps(payload, indent=2) + "\n"
  try:
    parent = os.path.dirname(target_path)
    if parent:
      os.makedirs(parent, exist_ok=True)
    with open(tmp_path, "w", encoding="utf-8") as fh:
      fh.write(data)
    os.replace(tmp_path, target_path)
    return True
  except OSError:
    if os.path.exists(tmp_path):
      os.unlink(tmp_path)
    return False


class AtomicJsonFileStore(IMetricsStore):
  """Encapsulated single-file atomic JSON persistence adapter."""

  def __init__(self, target_path: str) -> None:
    self._target_path = str(target_path)

  @property
  def target_path(self) -> str:
    return self._target_path

  def save(self, snapshot: dict) -> bool:
    return write_single_json_atomic(self._target_path, snapshot)


class MissionMetricsEngine:
  """Tracks mission completion, entropy, planning us, attempts, and Joules/Wh."""

  def __init__(self, max_power_gap_sec: float = 2.0, plan_window: int = 256, expected_objects: int = 0) -> None:
    self._mission_id = 1
    self._max_power_gap_s = max(0.05, float(max_power_gap_sec))
    self._start_s: Optional[float] = None
    self._outcomes = {k: 0 for k in _OUTCOME_KEYS}
    self._attempts_total, self._angle_retries, self._approach_retries = 0, 0, 0
    self._active_trace_id: Optional[int] = None
    self._active_ang_retries, self._active_app_retries = 0, 0
    self._done_traces: deque[int] = deque(maxlen=256)
    self._last_plan_seq = 0
    self._plan_window: deque[float] = deque(maxlen=max(16, int(plan_window)))
    self._plan_detections, self._plan_last_us, self._plan_sum_us, self._plan_max_us = 0, 0.0, 0.0, 0.0
    self._det_entropy_sum, self._spread_mm_sum = 0.0, 0.0
    self._mission_total_j, self._current_attempt_j, self._last_attempt_j = 0.0, 0.0, 0.0
    self._prev_power_w = 0.0
    self._prev_power_s: Optional[float] = None
    self._orch_summary: dict = {}
    self._collectors: list[IMetricCollector] = [
        StageSpeedAndBottleneckCollector(),
        QualityAndRepeatabilityCollector(expected_objects=expected_objects),
        SafetyVicinityCollector(),
    ]

  @property
  def mission_id(self) -> int:
    return self._mission_id

  def register_collector(self, collector: IMetricCollector) -> None:
    self._collectors.append(collector)

  def on_detector_status(self, msg: dict) -> None:
    for col in self._collectors:
      col.on_detector_status(msg)

  def on_peripheral_intrusion(self, msg: dict) -> None:
    for col in self._collectors:
      col.on_peripheral_intrusion(msg)

  def on_orchestrator_status(self, msg: dict) -> None:
    for col in self._collectors:
      col.on_orchestrator_status(msg)
    self._outcomes["SKIPPED"] = max(self._outcomes.get("SKIPPED", 0), max(0, int(msg.get("skipped_count", 0))))
    self._orch_summary = {
        "phase": str(msg.get("phase", "")), "scheduler": str(msg.get("scheduler", "")),
        "size_metric": str(msg.get("size_metric", "")), "detected_count": int(msg.get("detected_count", 0)),
        "picked_count": int(msg.get("picked_count", 0)), "skipped_count": int(msg.get("skipped_count", 0)),
        "history": list(msg.get("history", [])),
    }

  @staticmethod
  def binary_shannon_entropy(p: float) -> float:
    """Return binary detection uncertainty H2(p) in bits."""
    if not math.isfinite(p) or p <= _ENTROPY_EPS or p >= 1.0 - _ENTROPY_EPS:
      return 0.0
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))

  @staticmethod
  def outcome_shannon_entropy(counts: tuple[int, int, int, int]) -> float:
    """Return multi-class outcome Shannon entropy -sum(p_k log2 p_k) in bits."""
    tot = sum(max(0, int(c)) for c in counts)
    return 0.0 if tot <= 0 else -sum((c / tot) * math.log2(c / tot) for c in counts if c > 0)

  def on_power_sample(self, rail_v: float, soc_a: float, load_a: float, now_s: float) -> None:
    """Trapezoidally integrate rail power V * (I_soc + I_load) into cumulative Joules."""
    if not (math.isfinite(rail_v) and math.isfinite(soc_a) and math.isfinite(load_a)) or rail_v <= 0.0:
      return
    if self._start_s is None:
      self._start_s = now_s
    p_now = float(rail_v) * (max(0.0, float(soc_a)) + max(0.0, float(load_a)))
    if self._prev_power_s is not None and 0.0 < (now_s - self._prev_power_s) <= self._max_power_gap_s:
      de = 0.5 * (self._prev_power_w + p_now) * (now_s - self._prev_power_s)
      self._mission_total_j += de
      if self._active_trace_id is not None:
        self._current_attempt_j += de
    self._prev_power_w, self._prev_power_s = p_now, now_s

  def _record_plan_sample(self, msg: dict) -> None:
    p_us = max(0.0, float(msg.get("plan_us", 0.0)))
    self._plan_window.append(p_us)
    self._plan_detections += 1
    self._plan_last_us, self._plan_sum_us = p_us, self._plan_sum_us + p_us
    self._plan_max_us = max(self._plan_max_us, p_us)
    self._det_entropy_sum += self.binary_shannon_entropy(float(msg.get("conf", 0.0)))
    self._spread_mm_sum += max(0.0, float(msg.get("spread_mm", 0.0)))

  def on_grasp_status(self, msg: dict, now_s: float) -> bool:
    """Ingest grasp_status transition; returns True when a trace reaches a terminal outcome."""
    if self._start_s is None:
      self._start_s = now_s
    for col in self._collectors:
      col.on_status(msg, now_s)
    plan_seq = int(msg.get("plan_seq", 0))
    if plan_seq > self._last_plan_seq:
      self._last_plan_seq = plan_seq
      self._record_plan_sample(msg)
    trace_id, outcome = int(msg.get("trace_id", 0)), str(msg.get("outcome", ""))
    if trace_id <= 0 or bool(msg.get("dry_run", False)) or bool(msg.get("place_only", False)) or trace_id in self._done_traces:
      return False
    if self._active_trace_id != trace_id:
      self._active_trace_id = trace_id; self._attempts_total += 1
      self._current_attempt_j, self._active_ang_retries, self._active_app_retries = 0.0, 0, 0
    ar, apr = max(0, int(msg.get("angle_retries", 0))), max(0, int(msg.get("approach_retries", 0)))
    if ar > self._active_ang_retries:
      self._angle_retries += ar - self._active_ang_retries; self._active_ang_retries = ar
    if apr > self._active_app_retries:
      self._approach_retries += apr - self._active_app_retries; self._active_app_retries = apr
    if outcome in self._outcomes:
      self._outcomes[outcome] += 1; self._last_attempt_j = self._current_attempt_j
      self._active_trace_id = None; self._done_traces.append(trace_id)
      return True
    return False

  def snapshot(self, now_s: float) -> dict:
    """Aggregate mission completion, attempts, planning quantiles, entropy, and energy."""
    picked, skipped, fault, estop = (self._outcomes[k] for k in _OUTCOME_KEYS)
    tot = picked + skipped + fault + estop
    elapsed_s = max(0.0, now_s - self._start_s) if self._start_s is not None else 0.0
    plan_mean = (self._plan_sum_us / self._plan_detections) if self._plan_detections else 0.0
    det_h = (self._det_entropy_sum / self._plan_detections) if self._plan_detections else 0.0
    spr_mean = (self._spread_mm_sum / self._plan_detections) if self._plan_detections else 0.0
    vals = sorted(self._plan_window)
    p95 = vals[((len(vals) - 1) * 95) // 100] if vals else 0.0
    out = {
        "mission_id": self._mission_id, "updated_monotonic_s": round(elapsed_s, 3),
        "mission_completion": {
            "targets_total": tot, "picked": picked, "rate": round(picked / max(1, tot), 4),
            "outcomes": {"picked": picked, "skipped": skipped, "fault": fault, "estop": estop}},
        "grasp_attempts": {
            "total": self._attempts_total, "per_picked_object": round(self._attempts_total / max(1, picked), 3),
            "angle_retries": self._angle_retries, "approach_retries": self._approach_retries},
        "planning_time_us": {
            "detections": self._plan_detections, "last": round(self._plan_last_us, 2),
            "mean": round(plan_mean, 2), "p95": round(p95, 2), "max": round(self._plan_max_us, 2)},
        "entropy_bits": {
            "outcome_shannon": round(self.outcome_shannon_entropy((picked, skipped, fault, estop)), 4),
            "detection_binary_mean": round(det_h, 4), "pose_spread_mm_mean": round(spr_mean, 3)},
        "energy_joules": {
            "mission_total_j": round(self._mission_total_j, 3),
            "mission_total_wh": round(self._mission_total_j / _SECONDS_PER_HOUR, 5),
            "per_grasp_attempt_j": round(self._mission_total_j / max(1, self._attempts_total), 3),
            "per_picked_object_j": round(self._mission_total_j / max(1, picked), 3),
            "last_attempt_j": round(self._last_attempt_j, 3)}}
    for col in self._collectors:
      out[col.section_name] = col.snapshot()
    if self._orch_summary:
      out["orchestrator"] = dict(self._orch_summary)
    return out


class MetricsLoggerNode(Node):
  """Low-priority ROS 2 node maintaining a single overwritten JSON metrics snapshot."""

  def __init__(self, *, parameter_overrides=None, store: Optional[IMetricsStore] = None) -> None:
    super().__init__("m3pro_metrics_logger", parameter_overrides=parameter_overrides or [])
    p = lambda n, d: self.declare_parameter(n, d).value
    json_path = str(p("metrics_json_path", "/tmp/m3pro_metrics.json"))
    flush_s = max(0.2, float(p("flush_period_sec", 2.0)))
    self._store: IMetricsStore = store if store is not None else AtomicJsonFileStore(json_path)
    self._engine = MissionMetricsEngine(
        float(p("max_power_gap_sec", 2.0)),
        expected_objects=int(p("expected_scene_objects", 0)),
    )
    self._soc_a, self._load_a, self._has_fast_rail, self._dirty = 0.0, 0.0, False, True
    self._pub = self.create_publisher(String, str(p("metrics_topic", "/m3pro/mission_metrics")), 10)
    self.create_subscription(String, str(p("status_topic", "/m3pro/grasp_status")), self._on_status, 10)
    self.create_subscription(String, str(p("detector_status_topic", "/m3pro/detector_2d_status")), self._on_det_status, 10)
    self.create_subscription(String, str(p("peripheral_intrusion_topic", "/m3pro/peripheral_intrusion")), self._on_intrusion, 10)
    self.create_subscription(String, str(p("orchestrator_status_topic", "/m3pro/orchestrator_status")), self._on_orch_status, 10)
    self.create_subscription(Float32, str(p("soc_current_topic", "/m3pro/soc_current_a")), self._on_soc, 10)
    self.create_subscription(Float32, str(p("gripper_load_topic", "/m3pro/gripper_load_amps")), self._on_load, 10)
    self.create_subscription(Float32, str(p("rail_voltage_topic", "/m3pro/rail_voltage_v")), self._on_rail, 10)
    self.create_subscription(Float32, str(p("battery_topic", "/battery")), self._on_batt, 10)
    self._timer = self.create_timer(flush_s, self._on_timer)

  @property
  def engine(self) -> MissionMetricsEngine:
    return self._engine

  def _on_soc(self, msg: Float32) -> None: self._soc_a = max(0.0, float(msg.data))
  def _on_load(self, msg: Float32) -> None: self._load_a = max(0.0, float(msg.data))

  def _on_rail(self, msg: Float32) -> None:
    self._has_fast_rail = True
    self._engine.on_power_sample(float(msg.data), self._soc_a, self._load_a, time.monotonic())
    self._dirty = True

  def _on_batt(self, msg: Float32) -> None:
    if not self._has_fast_rail:
      self._engine.on_power_sample(float(msg.data), 0.0, self._load_a, time.monotonic())
      self._dirty = True

  def _on_det_status(self, msg: String) -> None:
    try:
      self._engine.on_detector_status(json.loads(msg.data))
      self._dirty = True
    except ValueError:
      pass

  def _on_intrusion(self, msg: String) -> None:
    try:
      self._engine.on_peripheral_intrusion(json.loads(msg.data))
      self._dirty = True
    except ValueError:
      pass

  def _on_orch_status(self, msg: String) -> None:
    try:
      self._engine.on_orchestrator_status(json.loads(msg.data))
      self._dirty = True
    except ValueError:
      pass

  def _on_status(self, msg: String) -> None:
    try:
      data = json.loads(msg.data)
    except ValueError:
      return
    self._dirty = True
    if self._engine.on_grasp_status(data, time.monotonic()):
      self.flush_now()

  def _on_timer(self) -> None:
    if self._dirty:
      self.flush_now()

  def flush_now(self) -> dict:
    """Serialize metrics snapshot, atomically overwrite single JSON file, and publish topic."""
    snap = self._engine.snapshot(time.monotonic())
    self._store.save(snap)
    self._pub.publish(String(data=json.dumps(snap)))
    self._dirty = False
    return snap


def main(args=None) -> int:
  lower_process_priority()
  rclpy.init(args=args)
  node = MetricsLoggerNode()
  try:
    rclpy.spin(node)
  except KeyboardInterrupt:
    pass
  finally:
    node.destroy_node()
    if rclpy.ok():
      rclpy.shutdown()
  return 0


if __name__ == "__main__":
  if os.environ.get("M3PRO_SKIP_MAIN") != "1":
    raise SystemExit(main())
