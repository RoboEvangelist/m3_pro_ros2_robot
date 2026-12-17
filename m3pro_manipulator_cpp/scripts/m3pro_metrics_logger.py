#!/usr/bin/env python3
"""Non-preempting Python single-JSON mission metrics engine and atomic writer."""
from __future__ import annotations

from collections import deque
import json
import math
import os
from typing import Optional

_ENTROPY_EPS = 1e-9
_SECONDS_PER_HOUR = 3600.0
_OUTCOME_KEYS = ("PICKED", "SKIPPED", "FAULT_HOLD", "ESTOP")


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


class MissionMetricsEngine:
  """Tracks mission completion, entropy, planning us, attempts, and Joules/Wh."""

  def __init__(self, max_power_gap_sec: float = 2.0, plan_window: int = 256) -> None:
    self.mission_id = 1
    self._max_power_gap_s = max(0.05, float(max_power_gap_sec))
    self._start_s: Optional[float] = None
    self.outcomes = {k: 0 for k in _OUTCOME_KEYS}
    self.attempts_total, self.angle_retries, self.approach_retries = 0, 0, 0
    self._active_trace_id: Optional[int] = None
    self._active_ang_retries, self._active_app_retries = 0, 0
    self._done_traces: deque[int] = deque(maxlen=256)
    self._last_plan_seq = 0
    self._plan_window: deque[float] = deque(maxlen=max(16, int(plan_window)))
    self.plan_detections, self.plan_last_us, self.plan_sum_us, self.plan_max_us = 0, 0.0, 0.0, 0.0
    self._det_entropy_sum, self._spread_mm_sum = 0.0, 0.0
    self.mission_total_j, self._current_attempt_j, self.last_attempt_j = 0.0, 0.0, 0.0
    self._prev_power_w = 0.0
    self._prev_power_s: Optional[float] = None

  @staticmethod
  def binary_shannon_entropy(p: float) -> float:
    if not math.isfinite(p) or p <= _ENTROPY_EPS or p >= 1.0 - _ENTROPY_EPS:
      return 0.0
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))

  @staticmethod
  def outcome_shannon_entropy(counts: tuple[int, int, int, int]) -> float:
    tot = sum(max(0, int(c)) for c in counts)
    return 0.0 if tot <= 0 else -sum((c / tot) * math.log2(c / tot) for c in counts if c > 0)

  def on_power_sample(self, rail_v: float, soc_a: float, load_a: float, now_s: float) -> None:
    if not (math.isfinite(rail_v) and math.isfinite(soc_a) and math.isfinite(load_a)) or rail_v <= 0.0:
      return
    if self._start_s is None:
      self._start_s = now_s
    p_now = float(rail_v) * (max(0.0, float(soc_a)) + max(0.0, float(load_a)))
    if self._prev_power_s is not None and 0.0 < (now_s - self._prev_power_s) <= self._max_power_gap_s:
      de = 0.5 * (self._prev_power_w + p_now) * (now_s - self._prev_power_s)
      self.mission_total_j += de
      if self._active_trace_id is not None:
        self._current_attempt_j += de
    self._prev_power_w, self._prev_power_s = p_now, now_s

  def on_grasp_status(self, msg: dict, now_s: float) -> bool:
    if self._start_s is None:
      self._start_s = now_s
    plan_seq = int(msg.get("plan_seq", 0))
    if plan_seq > self._last_plan_seq:
      self._last_plan_seq = plan_seq
      p_us = max(0.0, float(msg.get("plan_us", 0.0)))
      self._plan_window.append(p_us)
      self.plan_detections += 1
      self.plan_last_us, self.plan_sum_us = p_us, self.plan_sum_us + p_us
      self.plan_max_us = max(self.plan_max_us, p_us)
      self._det_entropy_sum += self.binary_shannon_entropy(float(msg.get("conf", 0.0)))
      self._spread_mm_sum += max(0.0, float(msg.get("spread_mm", 0.0)))
    trace_id, outcome = int(msg.get("trace_id", 0)), str(msg.get("outcome", ""))
    if trace_id <= 0 or bool(msg.get("dry_run", False)) or bool(msg.get("place_only", False)) or trace_id in self._done_traces:
      return False
    if self._active_trace_id != trace_id:
      self._active_trace_id = trace_id; self.attempts_total += 1
      self._current_attempt_j, self._active_ang_retries, self._active_app_retries = 0.0, 0, 0
    ar, apr = max(0, int(msg.get("angle_retries", 0))), max(0, int(msg.get("approach_retries", 0)))
    if ar > self._active_ang_retries:
      self.angle_retries += ar - self._active_ang_retries; self._active_ang_retries = ar
    if apr > self._active_app_retries:
      self.approach_retries += apr - self._active_app_retries; self._active_app_retries = apr
    if outcome in self.outcomes:
      self.outcomes[outcome] += 1; self.last_attempt_j = self._current_attempt_j
      self._active_trace_id = None; self._done_traces.append(trace_id)
      return True
    return False

  def snapshot(self, now_s: float) -> dict:
    picked, skipped, fault, estop = (self.outcomes[k] for k in _OUTCOME_KEYS)
    tot = picked + skipped + fault + estop
    elapsed_s = max(0.0, now_s - self._start_s) if self._start_s is not None else 0.0
    plan_mean = (self.plan_sum_us / self.plan_detections) if self.plan_detections else 0.0
    det_h = (self._det_entropy_sum / self.plan_detections) if self.plan_detections else 0.0
    spr_mean = (self._spread_mm_sum / self.plan_detections) if self.plan_detections else 0.0
    vals = sorted(self._plan_window)
    p95 = vals[((len(vals) - 1) * 95) // 100] if vals else 0.0
    return {
        "mission_id": self.mission_id, "updated_monotonic_s": round(elapsed_s, 3),
        "mission_completion": {
            "targets_total": tot, "picked": picked, "rate": round(picked / max(1, tot), 4),
            "outcomes": {"picked": picked, "skipped": skipped, "fault": fault, "estop": estop}},
        "grasp_attempts": {
            "total": self.attempts_total, "per_picked_object": round(self.attempts_total / max(1, picked), 3),
            "angle_retries": self.angle_retries, "approach_retries": self.approach_retries},
        "planning_time_us": {
            "detections": self.plan_detections, "last": round(self.plan_last_us, 2),
            "mean": round(plan_mean, 2), "p95": round(p95, 2), "max": round(self.plan_max_us, 2)},
        "entropy_bits": {
            "outcome_shannon": round(self.outcome_shannon_entropy((picked, skipped, fault, estop)), 4),
            "detection_binary_mean": round(det_h, 4), "pose_spread_mm_mean": round(spr_mean, 3)},
        "energy_joules": {
            "mission_total_j": round(self.mission_total_j, 3),
            "mission_total_wh": round(self.mission_total_j / _SECONDS_PER_HOUR, 5),
            "per_grasp_attempt_j": round(self.mission_total_j / max(1, self.attempts_total), 3),
            "per_picked_object_j": round(self.mission_total_j / max(1, picked), 3),
            "last_attempt_j": round(self.last_attempt_j, 3)}}
