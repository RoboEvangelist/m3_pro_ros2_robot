"""Registry & factory for swappable ObjectDetector adapters in grasp_overlay."""
from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple

from grasp_overlay.adapters.color_block_detector import ColorBlockDetector
from grasp_overlay.adapters.rtdetr_detector import RtDetrDetector
from grasp_overlay.adapters.yoloworld_detector import YoloWorldDetector
from grasp_overlay.core.interfaces import ObjectDetector

_REGISTRY: Dict[str, Callable[..., ObjectDetector]] = {}


def register_detector(name: str, builder: Callable[..., ObjectDetector]) -> None:
    """Register a new ObjectDetector adapter backend by name."""
    _REGISTRY[name.strip().lower()] = builder


def available_detectors() -> Tuple[str, ...]:
    """Return sorted registered ObjectDetector backend names."""
    return tuple(sorted(_REGISTRY.keys()))


def create_object_detector(
    detector_type: str,
    *,
    weights_path: str = "",
    min_confidence: float = 0.30,
    model_factory: Optional[Callable[[], object]] = None,
) -> ObjectDetector:
    """Instantiate a validated ObjectDetector adapter without coupling callers to model classes."""
    key = detector_type.strip().lower()
    if key not in _REGISTRY:
        raise ValueError(f"Unknown detector_type {detector_type!r}; available: {available_detectors()}")
    return _REGISTRY[key](
        weights_path=weights_path, min_confidence=min_confidence, model_factory=model_factory
    )


register_detector("color", lambda **_kw: ColorBlockDetector())
register_detector(
    "yoloworld",
    lambda weights_path="", min_confidence=0.30, model_factory=None: YoloWorldDetector(
        weights_path or None, min_confidence=min_confidence, model_factory=model_factory
    ),
)
register_detector(
    "rtdetr",
    lambda weights_path="", min_confidence=0.25, model_factory=None: RtDetrDetector(
        weights_path or None, min_confidence=min_confidence, model_class="RTDETR",
        model_factory=model_factory,
    ),
)
register_detector(
    "yolo",
    lambda weights_path="", min_confidence=0.25, model_factory=None: RtDetrDetector(
        weights_path or None, min_confidence=min_confidence, model_class="YOLO",
        model_factory=model_factory,
    ),
)
