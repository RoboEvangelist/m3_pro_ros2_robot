"""Pure coordinator: prompt + image -> open-vocab bbox -> publish to grasp seam.

This is the framework-agnostic brain of the open-vocabulary bbox node. It holds
NO ROS, NO ML framework, NO network code — only the core ports
(`VisionLanguageModel`, `ObjectDetector`) and an injected ``publish`` callable.
That makes it fully unit-testable with mocks, while the thin ROS node merely
wires camera/label topics and a ``corner_xy`` publisher to it.

Reuse model (LAN-only, additive):
    command --(local Gemma intent)--> target_label
    target_label + camera image --(local detector)--> detections
    best detection --> corner_xy [x1,y1,x2,y2]
    publish(corner_xy) --> existing local C++ KCF tracker / arm grasp path

It does NOT drive arm joints, IK, or tracking — the existing local Yahboom
nodes do that once they receive ``corner_xy``.
"""
from __future__ import annotations

from typing import Callable, List, Optional

from grasp_overlay.core.interfaces import Image, ObjectDetector, VisionLanguageModel
from grasp_overlay.core.models import Detection
from grasp_overlay.core.targeting import best_detection, bbox_to_corner_xy
from grasp_overlay.core.tracing import NullTracer, Trace, Tracer

# Receives the [x1,y1,x2,y2] payload to hand to the existing grasp pipeline.
PublishFn = Callable[["List[int]"], None]
# Optional human-readable status sink (e.g. ROS logger / feedback topic).
LogFn = Callable[[str], None]


class PromptTargetCoordinator:
    """Turns a natural-language command + camera frame into a published bbox."""

    def __init__(
        self,
        detector: ObjectDetector,
        publish: PublishFn,
        *,
        vlm: Optional[VisionLanguageModel] = None,
        min_confidence: float = 0.30,
        on_log: Optional[LogFn] = None,
        tracer: Optional[Tracer] = None,
    ) -> None:
        self._detector = detector
        self._publish = publish
        self._vlm = vlm
        self._min_confidence = min_confidence
        self._on_log = on_log
        self._tracer = tracer or NullTracer()
        self._trace: Trace = Trace(self._tracer, "bbox_coordinator")
        self._target_label: Optional[str] = None

    # ---- command handling ---------------------------------------------------
    def set_command(self, command: str) -> Optional[str]:
        """Set the active target from a command.

        If a VLM is configured, the command is parsed into an intent
        (``"grab the flip flop"`` -> ``"flip flop"``); otherwise the command is
        used verbatim as the label. Returns the resolved label (or None if the
        command yields no target). Starts a fresh trace for the new command.
        """
        self._trace = Trace(self._tracer, "bbox_coordinator")  # new trace per command
        self._trace.emit("command", command)
        if self._vlm is not None:
            intent = self._vlm.parse_intent(command)
            label = (intent.target_label or "").strip()
            self._trace.emit("parse_intent", "gemma", label=label)
        else:
            label = command.strip()
        self._target_label = label or None
        self._trace.emit("target_label", label=self._target_label)
        self._log(f"target label set to {self._target_label!r}")
        return self._target_label

    def set_label(self, label: str) -> Optional[str]:
        """Set the target label directly, bypassing the VLM."""
        self._target_label = label.strip() or None
        self._log(f"target label set to {self._target_label!r}")
        return self._target_label

    def clear(self) -> None:
        """Forget the current target (e.g. after a one-shot grasp dispatch)."""
        self._target_label = None

    @property
    def target_label(self) -> Optional[str]:
        return self._target_label

    # ---- per-frame handling -------------------------------------------------
    def on_image(self, image: Image, *, one_shot: bool = True) -> Optional["List[int]"]:
        """Run detection on a frame and publish a bbox if the target is found.

        Returns the published ``[x1,y1,x2,y2]`` (and publishes it), or ``None``
        if there is no active target or nothing matched. When ``one_shot`` is
        True the target is cleared after a successful publish, so a single
        command triggers a single grasp dispatch rather than a stream.
        """
        if not self._target_label:
            return None
        detections: List[Detection] = self._detector.detect(image, self._target_label)
        self._trace.emit("detect", label=self._target_label, count=len(detections))
        target = best_detection(detections, self._target_label, self._min_confidence)
        if target is None:
            self._trace.emit("no_match", label=self._target_label)
            self._log(f"no '{self._target_label}' found this frame")
            return None
        corner_xy = bbox_to_corner_xy(target.bbox)
        self._publish(corner_xy)
        self._trace.emit(
            "publish_corner_xy", target.label,
            corner_xy=corner_xy, confidence=round(target.confidence, 3),
        )
        self._log(
            f"published corner_xy={corner_xy} for "
            f"'{target.label}' (conf={target.confidence:.2f})"
        )
        if one_shot:
            self.clear()
        return corner_xy

    # ---- internal -----------------------------------------------------------
    def _log(self, msg: str) -> None:
        if self._on_log is not None:
            self._on_log(msg)
