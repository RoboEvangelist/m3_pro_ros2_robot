#!/usr/bin/env python3
"""Swappable 2D camera object detector port, adapters (YOLO-World, RT-DETR, YOLO, HSV), and factory."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math
import os
from typing import Callable, Iterable, Optional

import numpy as np

DEFAULT_WEIGHTS = "/home/jetson/MODELS/yoloworld/yolov8s-worldv2.pt"
_ABORT_TOKENS = ("abort", "stop", "cancel", "put down", "place")
_PREFIXES = ("pick up", "grab", "grasp", "find", "fetch", "get", "the", "an", "a")
_COLORS = ("red", "blue", "green", "yellow", "orange", "black", "white")
_MAX_BOX_AREA_FRAC = 0.65
_CENTER_WEIGHT = 0.15


@dataclass(frozen=True)
class DetectionBox2D:
  x1: int; y1: int; x2: int; y2: int; conf: float; label: str = ""


def normalize_target_classes(prompt: str) -> list[str]:
  """Convert natural-language prompt into target class aliases, or [] for stop/place."""
  text = " ".join(prompt.strip().lower().split())
  if not text or any(tok in text for tok in _ABORT_TOKENS) or text in ("orchestrate", "survey") or text.startswith(("pick_xy:", "place_xy:")):
    return []
  while True:
    for pfx in _PREFIXES:
      if text == pfx: return []
      if text.startswith(pfx + " "):
        text = text[len(pfx) + 1:].strip()
        break
    else:
      break
  if not text: return []
  classes = [text]
  if "cylinder" in text:
    words = set(text.split())
    for col in _COLORS:
      if col in words:
        classes.extend(a for a in (f"{col} block", f"{col} can") if a not in classes)
        break
  return classes
def decode_ros_image_bgr(encoding: str, width: int, height: int, step: int, data: bytes) -> Optional[np.ndarray]:
  """Decode bgr8 or rgb8 sensor_msgs/Image payload into contiguous uint8 BGR array."""
  enc = encoding.lower()
  if width <= 0 or height <= 0 or step < width * 3 or len(data) < height * step or enc not in ("bgr8", "rgb8"): return None
  rows = np.frombuffer(data, dtype=np.uint8, count=height * step).reshape((height, step))
  img = rows[:, : width * 3].reshape((height, width, 3))
  return img[:, :, ::-1].copy() if enc == "rgb8" else np.ascontiguousarray(img)
def select_best_box(boxes_xyxy_conf: Iterable, img_w: int, img_h: int, min_conf: float) -> Optional[tuple[list[int], float]]:
  """Pick highest-scoring box above min_conf excluding oversized >65% frame boxes."""
  if img_w <= 0 or img_h <= 0: return None
  frame_area, half_diag = float(img_w * img_h), max(1.0, math.hypot(0.5 * img_w, 0.5 * img_h))
  best_score, best_result = -1.0, None
  for raw in boxes_xyxy_conf:
    x1, y1, x2, y2, conf = (float(v) for v in raw[:5])
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2, conf)) or conf < min_conf: continue
    cx1, cx2 = max(0, min(img_w - 1, int(round(x1)))), max(0, min(img_w, int(round(x2))))
    cy1, cy2 = max(0, min(img_h - 1, int(round(y1)))), max(0, min(img_h, int(round(y2))))
    area = float((cx2 - cx1) * (cy2 - cy1))
    if cx2 <= cx1 or cy2 <= cy1 or area < 4.0 or (area / frame_area) > _MAX_BOX_AREA_FRAC: continue
    dist_norm = math.hypot(0.5 * (cx1 + cx2 - img_w), 0.5 * (cy1 + cy2 - img_h)) / half_diag
    score = conf * (1.0 - _CENTER_WEIGHT * dist_norm)
    if score > best_score: best_score, best_result = score, ([cx1, cy1, cx2, cy2], conf)
  return best_result
def class_matches_targets(cls_name: str, targets: list[str]) -> bool:
  """Match fixed-vocabulary detector class names (e.g. RT-DETR/YOLO) against prompts."""
  if not targets or any(t in ("any", "object") for t in targets): return True
  cname = cls_name.strip().lower()
  if not cname: return True
  for t in targets:
    if cname == t or cname in t or t in cname: return True
    if any(w == cname or w in cname for w in t.split() if w not in _COLORS): return True
  return False


class IDetector2D(ABC):
  """Abstract port for swappable 2D camera object detectors."""
  @property
  @abstractmethod
  def backend_name(self) -> str: ...
  @abstractmethod
  def validate_config(self) -> None: ...
  @abstractmethod
  def warmup(self) -> None: ...
  @abstractmethod
  def detect(self, frame_bgr: np.ndarray, target_classes: list[str], min_conf: float) -> list[DetectionBox2D]: ...


class _UltralyticsBaseAdapter(IDetector2D):
  """Generic Ultralytics adapter supporting YOLO-World open-vocab and closed-set YOLO/RT-DETR."""

  def __init__(self, backend: str, cls_attr: str, weights_path: str = DEFAULT_WEIGHTS,
               open_vocab: bool = False, model_factory: Optional[Callable] = None) -> None:
    self._backend, self._cls_attr = backend, cls_attr
    self._weights, self._open_vocab, self._model_factory = weights_path, open_vocab, model_factory
    self._model, self._last_classes = None, ()

  @property
  def backend_name(self) -> str: return self._backend

  def validate_config(self) -> None:
    if self._model_factory is None and (not self._weights or not os.path.isfile(self._weights)):
      raise FileNotFoundError(f"{self._backend} weights not found: {self._weights!r}")

  def _ensure_model(self):
    if self._model is None:
      os.environ.setdefault("YOLO_OFFLINE", "1")
      if self._model_factory is not None:
        self._model = self._model_factory()
      else:
        import ultralytics
        self._model = getattr(ultralytics, self._cls_attr)(self._weights)
    return self._model

  def warmup(self) -> None:
    """Run a tiny dummy forward pass so TensorRT/PyTorch graphs compile before first trigger."""
    model = self._ensure_model()
    if self._open_vocab and not self._last_classes:
      model.set_classes(["object"])
      self._last_classes = ("object",)
    model.predict(np.zeros((64, 64, 3), dtype=np.uint8), conf=0.5, verbose=False)

  def detect(self, frame_bgr: np.ndarray, target_classes: list[str], min_conf: float) -> list[DetectionBox2D]:
    """Run inference on BGR frame and filter predicted boxes by target_classes and min_conf."""
    model = self._ensure_model()
    if self._open_vocab:
      key = tuple(target_classes) if target_classes else ("object",)
      if key != self._last_classes:
        model.set_classes(list(key))
        self._last_classes = key
    results = model.predict(frame_bgr, conf=min_conf, verbose=False)
    if not results or results[0].boxes is None or len(results[0].boxes) == 0:
      return []
    boxes = results[0].boxes
    xyxy = boxes.xyxy.cpu().numpy() if hasattr(boxes.xyxy, "cpu") else np.asarray(boxes.xyxy)
    confs = boxes.conf.cpu().numpy() if hasattr(boxes.conf, "cpu") else np.asarray(boxes.conf)
    clss = (boxes.cls.cpu().numpy() if hasattr(boxes.cls, "cpu") else np.asarray(boxes.cls)) if getattr(boxes, "cls", None) is not None else [0] * len(confs)
    names = getattr(results[0], "names", None) or {}
    out: list[DetectionBox2D] = []
    for b, c, ci in zip(xyxy, confs, clss):
      label = str(names.get(int(ci), "")) if isinstance(names, dict) else ""
      if not self._open_vocab and not class_matches_targets(label, target_classes):
        continue
      out.append(DetectionBox2D(int(round(b[0])), int(round(b[1])), int(round(b[2])), int(round(b[3])), float(c), label))
    return out


class HsvColorAdapter(IDetector2D):
  """Zero-weight NumPy HSV color bounding-box adapter for deterministic offline fallback."""
  @property
  def backend_name(self) -> str: return "hsv"
  def validate_config(self) -> None: return None
  def warmup(self) -> None: return None

  def detect(self, frame_bgr: np.ndarray, target_classes: list[str], min_conf: float) -> list[DetectionBox2D]:
    b, g, r = frame_bgr[:, :, 0].astype(np.int16), frame_bgr[:, :, 1].astype(np.int16), frame_bgr[:, :, 2].astype(np.int16)
    txt = " ".join(target_classes).lower()
    if "red" in txt: mask = (r > 130) & (r - g > 50) & (r - b > 50)
    elif "blue" in txt: mask = (b > 130) & (b - r > 50) & (b - g > 40)
    elif "green" in txt: mask = (g > 120) & (g - r > 40) & (g - b > 40)
    elif "yellow" in txt: mask = (r > 150) & (g > 150) & (b < 90)
    elif "orange" in txt: mask = (r > 160) & (g > 80) & (g < 170) & (b < 80)
    else: mask = (np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)) > 65
    ys, xs = np.nonzero(mask)
    if ys.size < 40: return []
    conf = min(1.0, float(ys.size) / 3000.0)
    if conf < min_conf: return []
    return [DetectionBox2D(int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1, conf, txt or "color")]


class Detector2DFactory:
  """Registry & factory for swappable 2D camera object detector backends."""
  _REGISTRY: dict[str, Callable[..., IDetector2D]] = {}

  @classmethod
  def register(cls, name: str, builder: Callable[..., IDetector2D]) -> None: cls._REGISTRY[name.strip().lower()] = builder
  @classmethod
  def available_backends(cls) -> tuple[str, ...]: return tuple(sorted(cls._REGISTRY.keys()))
  @classmethod
  def create(cls, backend: str, **kwargs) -> IDetector2D:
    """Instantiate and validate the requested registered 2D detector backend."""
    key = backend.strip().lower()
    if key not in cls._REGISTRY:
      raise ValueError(f"Unknown 2D detector backend {backend!r}; available: {cls.available_backends()}")
    det = cls._REGISTRY[key](**kwargs)
    det.validate_config()
    return det
Detector2DFactory.register("yoloworld", lambda weights_path=DEFAULT_WEIGHTS, model_factory=None: _UltralyticsBaseAdapter("yoloworld", "YOLOWorld", weights_path, True, model_factory))
Detector2DFactory.register("rtdetr", lambda weights_path="", model_factory=None: _UltralyticsBaseAdapter("rtdetr", "RTDETR", weights_path, False, model_factory))
Detector2DFactory.register("yolo", lambda weights_path="", model_factory=None: _UltralyticsBaseAdapter("yolo", "YOLO", weights_path, False, model_factory))
Detector2DFactory.register("hsv", lambda **_kw: HsvColorAdapter())
