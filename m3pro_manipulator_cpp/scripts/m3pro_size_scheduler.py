#!/usr/bin/env python3
"""Pure-Python size metrics, world catalog, and Max-Heap priority queue scheduler."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import heapq
import math
from typing import Callable, Optional

_DEFAULT_MIN_HEIGHT_M = 0.010
_ROUND_POS_DIGITS = 4
_ROUND_SCORE_DIGITS = 8


@dataclass
class SceneObject3D:
  """World-frame tracked 3D object cluster with confirmation and resolution state."""

  obj_id: int
  x_m: float
  y_m: float
  z_m: float
  length_m: float
  width_m: float
  height_m: float
  yaw_rad: float
  points: int
  confidence: float
  hits: int = 1
  status: str = "PENDING"

  @property
  def min_grip_span_m(self) -> float:
    return min(max(0.0, self.length_m), max(0.0, self.width_m))

  def to_summary(self, score: float) -> dict:
    p, s = _ROUND_POS_DIGITS, _ROUND_SCORE_DIGITS
    return {"id": self.obj_id, "status": self.status, "hits": self.hits, "x": round(self.x_m, p),
            "y": round(self.y_m, p), "z": round(self.z_m, p), "len": round(self.length_m, p),
            "wid": round(self.width_m, p), "h": round(self.height_m, p),
            "span": round(self.min_grip_span_m, p), "score": round(score, s)}


class ISizeMetric(ABC):
  """Swappable strategy interface scoring 3D object size (larger = higher priority)."""

  @property
  @abstractmethod
  def name(self) -> str: ...
  @abstractmethod
  def score(self, obj: SceneObject3D) -> float: ...


class _FormulaSizeMetric(ISizeMetric):
  def __init__(self, metric_name: str, formula: Callable[[SceneObject3D], float]) -> None:
    self._name, self._formula = metric_name, formula

  @property
  def name(self) -> str: return self._name
  def score(self, obj: SceneObject3D) -> float: return float(self._formula(obj))


class SizeMetricFactory:
  """Factory mapping size metric names to swappable ISizeMetric strategies."""

  _BUILDERS = {
      "bbox_volume": lambda h: _FormulaSizeMetric("bbox_volume", lambda o: max(0.0, o.length_m) * max(0.0, o.width_m) * max(h, o.height_m)),
      "footprint_area": lambda _h: _FormulaSizeMetric("footprint_area", lambda o: max(0.0, o.length_m) * max(0.0, o.width_m)),
      "max_span": lambda _h: _FormulaSizeMetric("max_span", lambda o: max(0.0, o.length_m, o.width_m, o.height_m)),
  }

  @classmethod
  def create(cls, name: str, min_height_m: float = _DEFAULT_MIN_HEIGHT_M) -> ISizeMetric:
    key = str(name).strip().lower()
    if key not in cls._BUILDERS:
      raise ValueError(f"Unknown size metric '{name}'")
    return cls._BUILDERS[key](max(0.0, float(min_height_m)))


class ITargetScheduler(ABC):
  """Swappable target ordering policy (Max-Heap Priority Queue or future Occlusion DAG)."""

  @property
  @abstractmethod
  def name(self) -> str: ...
  @abstractmethod
  def rebuild(self, objects: list[SceneObject3D], metric: ISizeMetric, ref_xy: tuple[float, float] = (0.0, 0.0)) -> None: ...
  @abstractmethod
  def peek_next(self) -> Optional[SceneObject3D]: ...
  @abstractmethod
  def pop_next(self) -> Optional[SceneObject3D]: ...
  @abstractmethod
  def mark_resolved(self, obj_id: int, outcome: str) -> None: ...
  @abstractmethod
  def ordered_pending(self) -> list[dict]: ...


class SizeMaxHeapScheduler(ITargetScheduler):
  """Priority queue ordering confirmed pending targets strictly biggest-first via heapq."""

  def __init__(self) -> None:
    self._heap: list[tuple[float, float, int]] = []
    self._by_id: dict[int, SceneObject3D] = {}
    self._scores, self._dists, self._resolved = {}, {}, {}

  @property
  def name(self) -> str: return "priority_queue"
  def rebuild(self, objects: list[SceneObject3D], metric: ISizeMetric, ref_xy: tuple[float, float] = (0.0, 0.0)) -> None:
    for d_attr in (self._heap, self._by_id, self._scores, self._dists): d_attr.clear()
    for obj in objects:
      if obj.status != "PENDING" or obj.obj_id in self._resolved: continue
      s = float(metric.score(obj))
      d = math.hypot(obj.x_m - ref_xy[0], obj.y_m - ref_xy[1])
      self._by_id[obj.obj_id], self._scores[obj.obj_id], self._dists[obj.obj_id] = obj, s, d
      heapq.heappush(self._heap, (-s, d, obj.obj_id))

  def _clean_top(self) -> None:
    while self._heap and (self._heap[0][2] in self._resolved or self._heap[0][2] not in self._by_id):
      heapq.heappop(self._heap)

  def peek_next(self) -> Optional[SceneObject3D]:
    self._clean_top()
    return self._by_id[self._heap[0][2]] if self._heap else None
  def pop_next(self) -> Optional[SceneObject3D]:
    self._clean_top()
    return self._by_id.get(heapq.heappop(self._heap)[2]) if self._heap else None
  def mark_resolved(self, obj_id: int, outcome: str) -> None:
    self._resolved[obj_id] = str(outcome)
    obj = self._by_id.pop(obj_id, None)
    if obj is not None: obj.status = str(outcome)
  def ordered_pending(self) -> list[dict]:
    items = [o for oid, o in self._by_id.items() if oid not in self._resolved and o.status == "PENDING"]
    items.sort(key=lambda o: (-self._scores[o.obj_id], self._dists[o.obj_id], o.obj_id))
    return [o.to_summary(self._scores[o.obj_id]) for o in items]


class SchedulerFactory:
  """Factory constructing swappable ITargetScheduler strategies."""

  _BUILDERS = {"priority_queue": SizeMaxHeapScheduler, "max_heap": SizeMaxHeapScheduler}

  @classmethod
  def create(cls, kind: str) -> ITargetScheduler:
    key = str(kind).strip().lower()
    if key not in cls._BUILDERS:
      raise ValueError(f"Unknown scheduler kind '{kind}'")
    return cls._BUILDERS[key]()
