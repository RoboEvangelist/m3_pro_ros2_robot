"""RT-DETR and Ultralytics fixed-vocabulary adapters behind the ObjectDetector port."""
from __future__ import annotations

import os
from typing import Callable, List, Optional

from grasp_overlay.core.interfaces import Image, ObjectDetector
from grasp_overlay.core.models import BBox, Detection

_COLOR_WORDS = frozenset({"red", "blue", "green", "yellow", "orange", "black", "white"})


def _matches_query(cls_name: str, query: str) -> bool:
    q = " ".join(query.strip().lower().split())
    if not q or q in ("any", "object"):
        return True
    c = cls_name.strip().lower()
    if not c:
        return True
    if c == q or c in q or q in c:
        return True
    nouns = [w for w in q.split() if w not in _COLOR_WORDS]
    return any(w == c or w in c for w in nouns)


class RtDetrDetector(ObjectDetector):
    """Swappable Ultralytics RT-DETR (or standard YOLO) adapter implementing ObjectDetector."""

    def __init__(
        self,
        weights_path: Optional[str] = None,
        *,
        min_confidence: float = 0.25,
        model_class: str = "RTDETR",
        model_factory: Optional[Callable[[], object]] = None,
    ) -> None:
        if model_factory is None:
            if not weights_path:
                raise ValueError(f"{model_class} requires local weights_path or model_factory")
            if not os.path.isfile(weights_path):
                raise FileNotFoundError(f"{model_class} weights not found: {weights_path}")
        self._weights_path = weights_path
        self._min_confidence = float(min_confidence)
        self._model_class = model_class
        self._model_factory = model_factory
        self._model = None

    def _get_model(self):
        if self._model is None:
            os.environ.setdefault("YOLO_OFFLINE", "1")
            if self._model_factory is not None:
                self._model = self._model_factory()
            else:
                import ultralytics
                self._model = getattr(ultralytics, self._model_class)(self._weights_path)
        return self._model

    def detect(self, image: Image, query: str) -> List[Detection]:
        model = self._get_model()
        results = model.predict(image)
        out: List[Detection] = []
        if not results:
            return out
        names = getattr(results[0], "names", None) or {}
        boxes = getattr(results[0], "boxes", None)
        if boxes is None:
            return out
        for box in boxes:
            conf = float(box.conf[0])
            if conf < self._min_confidence:
                continue
            cls_id = int(box.cls[0]) if getattr(box, "cls", None) is not None else 0
            label = str(names.get(cls_id, query)) if isinstance(names, dict) else query
            if not _matches_query(label, query):
                continue
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0])
            out.append(Detection(label=label, confidence=conf, bbox=BBox(x1, y1, x2, y2)))
        return out
