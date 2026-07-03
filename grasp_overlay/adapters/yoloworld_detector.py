"""Adapter: open-vocabulary object detector implementing the `ObjectDetector` port.

This is the one genuinely-new perception piece: it turns a *text label* (e.g.
"flip flop", which is not a COCO class) into bounding boxes. It wraps a local
YOLO-World model (Ultralytics) that accepts arbitrary text classes and runs on
the Jetson GPU — no cloud, no data leaving the LAN.

LAN-only / offline guarantees (hard requirements)
-------------------------------------------------
* **Local weights only.** The model is loaded from a weights *file path* that
  must already exist on disk; we never trigger a download. Construction raises
  if the path is missing, rather than silently fetching from the internet.
* **No telemetry.** Ultralytics' analytics/“sync” is disabled and offline env
  flags are set *before* the backend is created, so importing/using it sends
  nothing outward.
* **No network transport.** This adapter does pure local inference; it opens no
  sockets and makes no HTTP calls.

Dependency inversion / testability
-----------------------------------
The heavy model is injected via ``model_factory`` (a callable returning an
object with ``set_classes(list[str])`` and ``predict(image)->results``). The
default factory lazily imports Ultralytics and loads the local weights. Unit
tests inject a fake model, so they run with no torch, no cv2, no weights, and
no network.
"""
from __future__ import annotations

import os
from typing import Any, Callable, List, Optional

from grasp_overlay.core.interfaces import Image, ObjectDetector
from grasp_overlay.core.models import BBox, Detection

ModelFactory = Callable[[], Any]


def _set_offline_env() -> None:
    """Force offline / no-telemetry behavior for the ML stack before import."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("YOLO_OFFLINE", "1")


def _default_yoloworld_factory(weights_path: str) -> ModelFactory:
    """Build a factory that loads a local YOLO-World model (no download)."""

    def factory() -> Any:
        _set_offline_env()
        # Disable Ultralytics telemetry/analytics before constructing the model.
        try:
            from ultralytics import settings as _settings  # type: ignore

            _settings.update({"sync": False})
        except Exception:
            pass  # older/newer versions: env flags above still apply
        from ultralytics import YOLOWorld  # type: ignore

        return YOLOWorld(weights_path)

    return factory


class YoloWorldDetector(ObjectDetector):
    """Open-vocabulary detector behind the `ObjectDetector` port.

    Parameters
    ----------
    weights_path:
        Path to a local YOLO-World ``.pt`` weights file. Must exist — no
        runtime download is ever attempted.
    model_factory:
        Test seam: zero-arg callable returning a model with ``set_classes`` and
        ``predict``. Defaults to a local Ultralytics YOLO-World loader.
    min_confidence:
        Detections below this score are dropped at the adapter boundary.
    """

    def __init__(
        self,
        weights_path: Optional[str] = None,
        *,
        model_factory: Optional[ModelFactory] = None,
        min_confidence: float = 0.0,
    ) -> None:
        if model_factory is None:
            if not weights_path:
                raise ValueError("weights_path is required when no model_factory is given.")
            if not os.path.isfile(weights_path):
                raise FileNotFoundError(
                    f"YOLO-World weights not found locally: {weights_path!r}. "
                    "Provide a pre-downloaded weights file; runtime download is disabled."
                )
            model_factory = _default_yoloworld_factory(weights_path)
        self._factory: ModelFactory = model_factory
        self._min_confidence = min_confidence
        self._model: Any = None
        self._classes: Optional[List[str]] = None

    def _ensure_model(self) -> Any:
        if self._model is None:
            self._model = self._factory()
        return self._model

    def detect(self, image: Image, query: str) -> "List[Detection]":
        """Detect instances of the free-text ``query`` in ``image``.

        Sets the model's open-vocabulary class to ``query`` and returns the
        parsed detections (filtered by ``min_confidence``).
        """
        model = self._ensure_model()
        classes = [query]
        if classes != self._classes:
            model.set_classes(classes)
            self._classes = classes
        results = model.predict(image)
        return self._parse(results, query)

    def _parse(self, results: Any, query: str) -> "List[Detection]":
        """Convert Ultralytics results into our framework-agnostic Detections."""
        detections: List[Detection] = []
        for res in results or []:
            boxes = getattr(res, "boxes", None)
            if boxes is None:
                continue
            for box in boxes:
                conf = float(_scalar(box.conf))
                if conf < self._min_confidence:
                    continue
                x1, y1, x2, y2 = (float(v) for v in _coords(box.xyxy))
                detections.append(Detection(query, conf, BBox(x1, y1, x2, y2)))
        return detections


def _scalar(value: Any) -> Any:
    """Extract a Python scalar from a tensor/array/scalar."""
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return value.item()
        except Exception:
            pass
    try:
        return value[0]
    except (TypeError, IndexError, KeyError):
        return value


def _coords(xyxy: Any) -> "List[float]":
    """Extract a flat [x1,y1,x2,y2] from a tensor/array (possibly nested)."""
    tolist = getattr(xyxy, "tolist", None)
    seq = xyxy.tolist() if callable(tolist) else list(xyxy)
    while seq and isinstance(seq[0], (list, tuple)):
        seq = seq[0]
    return [float(v) for v in seq]
