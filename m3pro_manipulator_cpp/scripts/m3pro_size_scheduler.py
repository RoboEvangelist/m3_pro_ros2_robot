#!/usr/bin/env python3
"""Pure-Python size metrics, world catalog, and Max-Heap priority queue scheduler."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import heapq
import math
from typing import Callable, Optional

_DEFAULT_MIN_HEIGHT_M = 0.010
_DEFAULT_MERGE_RADIUS_M = 0.065
_DEFAULT_EMA_ALPHA = 0.45
_DEFAULT_MIN_CONFIRM_HITS = 2
_MIN_MERGE_RADIUS_M = 0.01
_MIN_EMA_ALPHA = 0.05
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
    """Return the narrower horizontal footprint dimension (m) constraining jaw opening."""
    return min(max(0.0, self.length_m), max(0.0, self.width_m))

  def to_summary(self, score: float) -> dict:
    """Serialize rounded geometry and priority score for status JSON telemetry."""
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
    """Construct a validated ISizeMetric backend by name."""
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
    """Populate min-heap using (-size_score, radial_dist, obj_id) for biggest-first extraction."""
    for d_attr in (self._heap, self._by_id, self._scores, self._dists): d_attr.clear()
    for obj in objects:
      if obj.status != "PENDING" or obj.obj_id in self._resolved: continue
      s = float(metric.score(obj))
      d = math.hypot(obj.x_m - ref_xy[0], obj.y_m - ref_xy[1])
      self._by_id[obj.obj_id], self._scores[obj.obj_id], self._dists[obj.obj_id] = obj, s, d
      heapq.heappush(self._heap, (-s, d, obj.obj_id))

  def _clean_top(self) -> None:
    """Lazily discard resolved or stale heap top entries."""
    while self._heap and (self._heap[0][2] in self._resolved or self._heap[0][2] not in self._by_id):
      heapq.heappop(self._heap)

  def peek_next(self) -> Optional[SceneObject3D]:
    """Inspect highest-priority unresolved target without removing it from the heap."""
    self._clean_top()
    return self._by_id[self._heap[0][2]] if self._heap else None
  def pop_next(self) -> Optional[SceneObject3D]:
    """Pop and return highest-priority unresolved target, or None if exhausted."""
    self._clean_top()
    return self._by_id.get(heapq.heappop(self._heap)[2]) if self._heap else None
  def mark_resolved(self, obj_id: int, outcome: str) -> None:
    """Mark target resolved (PICKED, SKIPPED, ESTOP, etc.) and remove from active map."""
    self._resolved[obj_id] = str(outcome)
    obj = self._by_id.pop(obj_id, None)
    if obj is not None: obj.status = str(outcome)
  def ordered_pending(self) -> list[dict]:
    """Return sorted summary list of remaining pending objects from largest to smallest."""
    items = [o for oid, o in self._by_id.items() if oid not in self._resolved and o.status == "PENDING"]
    items.sort(key=lambda o: (-self._scores[o.obj_id], self._dists[o.obj_id], o.obj_id))
    return [o.to_summary(self._scores[o.obj_id]) for o in items]


class SchedulerFactory:
  """Factory constructing swappable ITargetScheduler strategies."""

  _BUILDERS = {"priority_queue": SizeMaxHeapScheduler, "max_heap": SizeMaxHeapScheduler}

  @classmethod
  def create(cls, kind: str) -> ITargetScheduler:
    """Instantiate a registered scheduler backend by name."""
    key = str(kind).strip().lower()
    if key not in cls._BUILDERS:
      raise ValueError(f"Unknown scheduler kind '{kind}'")
    return cls._BUILDERS[key]()


class SceneCatalog:
  """SE(2)-compensated world-frame cluster catalog with exclusion zones and EMA fusion."""

  def __init__(self, merge_radius_m: float = _DEFAULT_MERGE_RADIUS_M,
               ema_alpha: float = _DEFAULT_EMA_ALPHA,
               min_confirm_hits: int = _DEFAULT_MIN_CONFIRM_HITS) -> None:
    self._merge_r = max(_MIN_MERGE_RADIUS_M, float(merge_radius_m))
    self._alpha = min(1.0, max(_MIN_EMA_ALPHA, float(ema_alpha)))
    self._min_hits = max(1, int(min_confirm_hits))
    self._objects: list[SceneObject3D] = []
    self._exclusions: list[tuple[float, float, float]] = []
    self._next_id = 1

  @staticmethod
  def base_to_world(bx: float, by: float, pose: tuple[float, float, float]) -> tuple[float, float]:
    """Transform base_link planar point (bx, by) into odom world frame."""
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return pose[0] + bx * c - by * s, pose[1] + bx * s + by * c

  @staticmethod
  def world_to_base(wx: float, wy: float, pose: tuple[float, float, float]) -> tuple[float, float]:
    """Transform odom world planar point (wx, wy) into current base_link frame."""
    dx, dy, c, s = wx - pose[0], wy - pose[1], math.cos(pose[2]), math.sin(pose[2])
    return dx * c + dy * s, -dx * s + dy * c

  def add_exclusion_world(self, wx: float, wy: float, radius_m: float) -> None:
    """Register world-frame exclusion disk (e.g., flank placement slot)."""
    self._exclusions.append((float(wx), float(wy), max(_MIN_MERGE_RADIUS_M, float(radius_m))))

  def _find_match(self, wx: float, wy: float) -> Optional[SceneObject3D]:
    """Associate world (wx, wy) observation with nearest active track within merge_radius_m."""
    cands = [(math.hypot(o.x_m - wx, o.y_m - wy), o) for o in self._objects if o.status != "PICKED"]
    in_gate = [pair for pair in cands if pair[0] <= self._merge_r]
    return min(in_gate, key=lambda pair: pair[0])[1] if in_gate else None

  def _blend(self, m: SceneObject3D, wx: float, wy: float, c: dict, ryaw: float) -> None:
    """Update tracked centroid, dimensions, yaw, and confidence via exponential moving average."""
    a, b = self._alpha, 1.0 - self._alpha
    for attr, val in (
        ("x_m", wx), ("y_m", wy), ("z_m", float(c.get("z", 0.0))), ("length_m", float(c.get("len", 0.0))),
        ("width_m", float(c.get("wid", 0.0))), ("height_m", float(c.get("h", 0.0))),
        ("confidence", float(c.get("conf", 0.0)))):
      setattr(m, attr, a * val + b * getattr(m, attr))
    m.yaw_rad = float(c.get("yaw", 0.0)) + ryaw
    m.points = max(m.points, int(c.get("pts", 0)))
    m.hits += 1

  def ingest_clusters(self, clusters: list[dict], pose: tuple[float, float, float]) -> None:
    """Ingest base_link clusters at robot odom pose (x, y, yaw) into persistent world tracks."""
    for c in clusters:
      wx, wy = self.base_to_world(float(c.get("x", 0.0)), float(c.get("y", 0.0)), pose)
      if any(math.hypot(wx - ex, wy - ey) <= er for ex, ey, er in self._exclusions):
        continue
      match = self._find_match(wx, wy)
      if match is not None:
        if match.status == "PENDING":
          self._blend(match, wx, wy, c, pose[2])
        continue
      self._objects.append(SceneObject3D(
          self._next_id, wx, wy, float(c.get("z", 0.0)), float(c.get("len", 0.0)), float(c.get("wid", 0.0)),
          float(c.get("h", 0.0)), float(c.get("yaw", 0.0)) + pose[2], int(c.get("pts", 0)), float(c.get("conf", 0.0))))
      self._next_id += 1

  def confirmed_pending(self) -> list[SceneObject3D]:
    """Return confirmed unresolved PENDING objects."""
    return [o for o in self._objects if o.status == "PENDING" and o.hits >= self._min_hits]

  def total_known_count(self) -> int:
    """Return total distinct confirmed objects observed in this mission."""
    return sum(1 for o in self._objects if o.hits >= self._min_hits)
