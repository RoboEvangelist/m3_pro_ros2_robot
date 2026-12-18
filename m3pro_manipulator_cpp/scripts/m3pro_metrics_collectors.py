#!/usr/bin/env python3
"""Pluggable IMetricCollector abstractions for speed/bottlenecks, quality, and safety."""
from __future__ import annotations

from abc import ABC, abstractmethod
import math

_MS_PER_SEC = 1000.0
_US_PER_MS = 1000.0
_ZERO_XY_EPS_M = 1e-4
_STAGE_BUCKETS = {
    "ACQUIRE_TARGET": "acquire_target",
    "APPROACH_BASE": "base_approach",
    "SETTLE_REMEASURE": "base_approach",
    "MOVE_PREGRASP": "arm_descent",
    "DESCEND_GRASP": "arm_descent",
    "CLOSE_GRIPPER": "compliant_grip",
    "LIFT": "lift_verify",
    "VERIFY_JAWS": "lift_verify",
}
_TERMINAL_OUTCOMES = frozenset({"PICKED", "SKIPPED", "FAULT_HOLD", "ESTOP"})
_FALSE_DET_ERRORS = frozenset({"INVALID_DEPTH", "VERIFY_FAILED"})
_BAD_DET_ERRORS = frozenset({"INVALID_DEPTH", "TARGET_LOST"})


class IMetricCollector(ABC):
  """Abstract observer interface producing one top-level metrics JSON section."""

  @property
  @abstractmethod
  def section_name(self) -> str:
    """Return top-level JSON key owned by this collector."""

  def on_status(self, msg: dict, now_s: float) -> None:
    """Consume one parsed /m3pro/grasp_status payload."""

  def on_detector_status(self, msg: dict) -> None:
    """Consume one parsed /m3pro/detector_2d_status payload."""

  def on_peripheral_intrusion(self, msg: dict) -> None:
    """Consume one peripheral LiDAR or external safety event payload."""

  def on_orchestrator_status(self, msg: dict) -> None:
    """Consume one parsed /m3pro/orchestrator_status payload."""

  @abstractmethod
  def snapshot(self) -> dict:
    """Serialize current collector metrics into JSON-safe types."""


class IMetricsStore(ABC):
  """Abstract persistence port for mission metrics snapshots."""

  @abstractmethod
  def save(self, snapshot: dict) -> bool:
    """Persist metrics snapshot dictionary."""


class StageSpeedAndBottleneckCollector(IMetricCollector):
  """Measures per-stage latency, pick cycle times, and bottleneck stage share."""

  def __init__(self) -> None:
    self._sums_ms: dict[str, float] = {}
    self._counts: dict[str, int] = {}
    self._cur_bucket: str | None = None
    self._bucket_t0_s: float | None = None
    self._active_trace: int | None = None
    self._trace_t0_s: float | None = None
    self._cycle_times_s: list[float] = []
    self._last_plan_seq = 0

  @property
  def section_name(self) -> str:
    return "speed_and_bottlenecks"

  def _add_sample(self, stage: str, ms: float) -> None:
    if math.isfinite(ms) and ms >= 0.0:
      self._sums_ms[stage] = self._sums_ms.get(stage, 0.0) + ms
      self._counts[stage] = self._counts.get(stage, 0) + 1

  def _close_bucket(self, now_s: float) -> None:
    if self._cur_bucket is not None and self._bucket_t0_s is not None:
      self._add_sample(self._cur_bucket, max(0.0, now_s - self._bucket_t0_s) * _MS_PER_SEC)
    self._cur_bucket, self._bucket_t0_s = None, None

  def on_detector_status(self, msg: dict) -> None:
    lat_ms = float(msg.get("last_latency_ms", 0.0))
    if int(msg.get("frames", 0)) > 0 and lat_ms > 0.0:
      self._add_sample("detector_2d", lat_ms)

  def on_status(self, msg: dict, now_s: float) -> None:
    """Accumulate active stage residence durations and track single-shot IK latency."""
    seq = int(msg.get("plan_seq", 0))
    if seq > self._last_plan_seq:
      self._last_plan_seq = seq
      self._add_sample("plan_ik_3d", float(msg.get("plan_us", 0.0)) / _US_PER_MS)
    tid = int(msg.get("trace_id", 0))
    if tid <= 0 or bool(msg.get("dry_run", False)) or bool(msg.get("place_only", False)):
      return
    if self._active_trace != tid:
      self._close_bucket(now_s)
      self._active_trace, self._trace_t0_s = tid, now_s
    bucket = _STAGE_BUCKETS.get(str(msg.get("state", "")))
    if bucket != self._cur_bucket:
      self._close_bucket(now_s)
      if bucket is not None:
        self._cur_bucket, self._bucket_t0_s = bucket, now_s
    outcome = str(msg.get("outcome", ""))
    if outcome in _TERMINAL_OUTCOMES:
      self._close_bucket(now_s)
      if outcome == "PICKED" and self._trace_t0_s is not None:
        self._cycle_times_s.append(max(0.0, now_s - self._trace_t0_s))
      self._active_trace, self._trace_t0_s = None, None

  def snapshot(self) -> dict:
    means = {k: round(self._sums_ms[k] / self._counts[k], 2) for k in sorted(self._sums_ms) if self._counts[k]}
    tot_ms = sum(means.values())
    b_stage, b_max = ("none", 0.0) if not means else max(means.items(), key=lambda kv: kv[1])
    cyc_mean = sum(self._cycle_times_s) / len(self._cycle_times_s) if self._cycle_times_s else 0.0
    cyc_last = self._cycle_times_s[-1] if self._cycle_times_s else 0.0
    return {
        "stage_mean_ms": means,
        "bottleneck_stage": b_stage,
        "bottleneck_share": round(b_max / tot_ms, 4) if tot_ms > 0.0 else 0.0,
        "pick_cycle_last_s": round(cyc_last, 3),
        "pick_cycle_mean_s": round(cyc_mean, 3),
    }


class QualityAndRepeatabilityCollector(IMetricCollector):
  """Measures detection precision/recall, grasp correctness, and localization repeatability."""

  def __init__(self, expected_objects: int = 0, cluster_sep_m: float = 0.08) -> None:
    self._expected = max(0, int(expected_objects))
    self._sep_m = max(0.01, float(cluster_sep_m))
    self._distinct_xy: list[tuple[float, float]] = []
    self._seen_traces: set[int] = set()
    self._done_traces: set[int] = set()
    self._tp_det, self._fp_det = 0, 0
    self._attempts, self._picked, self._correct = 0, 0, 0
    self._last_plan_seq, self._plan_n = 0, 0
    self._plan_mean, self._plan_m2 = 0.0, 0.0
    self._spread_n, self._spread_sum, self._spread_max = 0, 0.0, 0.0

  @property
  def section_name(self) -> str:
    return "quality_and_repeatability"

  def on_orchestrator_status(self, msg: dict) -> None:
    self._expected = max(self._expected, max(0, int(msg.get("detected_count", 0))))

  def _record_distinct_xy(self, msg: dict) -> None:
    xyz = msg.get("target_xyz")
    if not isinstance(xyz, (list, tuple)) or len(xyz) < 2:
      return
    x, y = float(xyz[0]), float(xyz[1])
    if math.hypot(x, y) < _ZERO_XY_EPS_M:
      return
    if all(math.hypot(x - ux, y - uy) > self._sep_m for ux, uy in self._distinct_xy):
      self._distinct_xy.append((x, y))

  def _record_plan(self, msg: dict) -> None:
    """Update Welford online variance for plan latency and track spread repeatability."""
    p_us = max(0.0, float(msg.get("plan_us", 0.0)))
    spr = max(0.0, float(msg.get("spread_mm", 0.0)))
    self._plan_n += 1
    delta = p_us - self._plan_mean
    self._plan_mean += delta / self._plan_n
    self._plan_m2 += delta * (p_us - self._plan_mean)
    self._spread_n += 1
    self._spread_sum += spr
    self._spread_max = max(self._spread_max, spr)
    if float(msg.get("conf", 0.0)) > 0.0 and str(msg.get("error", "")) not in _BAD_DET_ERRORS:
      self._tp_det += 1

  def on_status(self, msg: dict, now_s: float) -> None:
    _ = now_s
    seq, tid = int(msg.get("plan_seq", 0)), int(msg.get("trace_id", 0))
    err, outcome = str(msg.get("error", "")), str(msg.get("outcome", ""))
    if seq > self._last_plan_seq:
      self._last_plan_seq = seq
      self._record_plan(msg)
      if tid > 0 and tid not in self._seen_traces and not bool(msg.get("place_only", False)):
        self._seen_traces.add(tid)
        self._record_distinct_xy(msg)
    if tid <= 0 or bool(msg.get("dry_run", False)) or bool(msg.get("place_only", False)) or tid in self._done_traces:
      return
    if tid not in self._seen_traces:
      self._seen_traces.add(tid)
    self._attempts = max(self._attempts, len(self._seen_traces))
    if outcome in _TERMINAL_OUTCOMES:
      self._done_traces.add(tid)
      self._attempts = max(self._attempts, len(self._done_traces))
      if err in _FALSE_DET_ERRORS:
        self._fp_det += 1
      if outcome == "PICKED":
        self._picked += 1
        if err in ("", "OK") and str(msg.get("grip_stop", "")) != "TIMEOUT":
          self._correct += 1

  def snapshot(self) -> dict:
    """Compute bounded detection/grasp precision, recall, correctness, and jitter stats."""
    seen = len(self._distinct_xy)
    exp = self._expected if self._expected > 0 else seen
    std_us = math.sqrt(self._plan_m2 / self._plan_n) if self._plan_n > 1 else 0.0
    spr_mean = (self._spread_sum / self._spread_n) if self._spread_n else 0.0
    return {
        "expected_objects": exp,
        "distinct_targets_seen": seen,
        "detection_precision": round(self._tp_det / max(1, self._tp_det + self._fp_det), 4) if self._tp_det or self._fp_det else 0.0,
        "detection_recall": round(min(1.0, seen / max(1, exp)), 4) if (seen or exp) else 0.0,
        "grasping_precision": round(self._picked / max(1, self._attempts), 4) if self._attempts else 0.0,
        "grasping_recall": round(min(1.0, self._picked / max(1, exp)), 4) if (self._picked or exp) else 0.0,
        "grasping_correctness": round(self._correct / max(1, self._picked), 4) if self._picked else 0.0,
        "pose_spread_mm_mean": round(spr_mean, 3),
        "pose_spread_mm_max": round(self._spread_max, 3),
        "plan_us_std": round(std_us, 2),
    }


class SafetyVicinityCollector(IMetricCollector):
  """Tracks robot overload/conflict limits and human vicinity vetoes/intrusions."""

  def __init__(self) -> None:
    self._vetoes = 0
    self._lift_traces: set[int] = set()
    self._conflict_traces: set[int] = set()
    self._estop_traces: set[int] = set()
    self._human_cam_traces: set[int] = set()
    self._lidar_intrusions = 0

  @property
  def section_name(self) -> str:
    return "safety"

  def on_peripheral_intrusion(self, msg: dict) -> None:
    if bool(msg.get("intrusion", False)):
      self._lidar_intrusions += 1

  def on_status(self, msg: dict, now_s: float) -> None:
    _ = now_s
    self._vetoes = max(self._vetoes, int(msg.get("vetoes", 0)))
    tid = int(msg.get("trace_id", 0))
    err, outcome = str(msg.get("error", "")), str(msg.get("outcome", ""))
    if err == "LIFT_OVERLOAD" and tid > 0:
      self._lift_traces.add(tid)
    elif err == "COMMAND_CONFLICT" and tid > 0:
      self._conflict_traces.add(tid)
    elif err == "HUMAN_PART_VETO" and tid > 0:
      self._human_cam_traces.add(tid)
    if outcome == "ESTOP" and tid > 0:
      self._estop_traces.add(tid)

  def snapshot(self) -> dict:
    return {
        "safety_vetoes_total": self._vetoes,
        "lift_overloads": len(self._lift_traces),
        "command_conflicts": len(self._conflict_traces),
        "estop_activations": len(self._estop_traces),
        "human_camera_vetoes": len(self._human_cam_traces),
        "peripheral_lidar_intrusions": self._lidar_intrusions,
    }
