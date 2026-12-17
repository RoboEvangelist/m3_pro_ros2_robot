#!/usr/bin/env python3
"""Pluggable IMetricCollector abstractions for speed/bottlenecks, quality, and safety."""
from __future__ import annotations

from abc import ABC, abstractmethod
import math

_MS_PER_SEC = 1000.0
_US_PER_MS = 1000.0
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

  @abstractmethod
  def snapshot(self) -> dict:
    """Serialize current collector metrics into JSON-safe types."""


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
