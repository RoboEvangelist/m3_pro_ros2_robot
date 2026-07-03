"""Adapter: lightweight single-object tracker implementing the `Tracker` port.

This is the cheap, CPU-friendly tracker that runs *between* detections (the
"track lightweight between sparse detections" strategy) so the GPU detector
need not run every frame. It wraps OpenCV's KCF tracker — the same algorithm
the robot's existing C++ `M3Pro_KCF` node uses — but in-process behind the
clean `Tracker` port, seeded from the detector's box (no manual ROI click).

Design notes
------------
* `cv2` is imported **lazily**, inside the default factory, so this module
  imports fine on a machine without OpenCV (e.g. CI, or the dev Mac) and the
  unit tests can inject a fake backend.
* The OpenCV tracker backend is injected via `tracker_factory`, a zero-arg
  callable returning a fresh tracker object. This is dependency inversion: the
  adapter owns the bbox<->(x,y,w,h) conversion logic (which is what we test),
  while the concrete CV tracker stays swappable (KCF today, CSRT/MOSSE/a remote
  C++ node tomorrow) with no change to callers.

OpenCV tracker contract expected from the backend object:
    backend.init(image, (x, y, w, h)) -> Optional[bool]
    backend.update(image)             -> (ok: bool, (x, y, w, h))
Both the legacy (`cv2.legacy.TrackerKCF_create`) and modern
(`cv2.TrackerKCF_create`) APIs satisfy this; `_default_kcf_factory` picks
whichever is available.
"""
from __future__ import annotations

from typing import Any, Callable, Optional

from grasp_overlay.core.interfaces import Image, Tracker
from grasp_overlay.core.models import BBox

# A factory makes a fresh OpenCV-style tracker each time we re-seed.
TrackerFactory = Callable[[], Any]


def _default_kcf_factory() -> Any:
    """Create a real OpenCV KCF tracker, importing cv2 only when actually used."""
    import cv2  # local import: keeps the module importable without OpenCV

    # OpenCV moved the legacy trackers around between versions; try both.
    if hasattr(cv2, "legacy") and hasattr(cv2.legacy, "TrackerKCF_create"):
        return cv2.legacy.TrackerKCF_create()
    if hasattr(cv2, "TrackerKCF_create"):
        return cv2.TrackerKCF_create()
    if hasattr(cv2, "TrackerKCF") and hasattr(cv2.TrackerKCF, "create"):
        return cv2.TrackerKCF.create()
    raise RuntimeError(
        "OpenCV build has no KCF tracker (need opencv-contrib-python for "
        "cv2.legacy.TrackerKCF_create, or a build exposing cv2.TrackerKCF_create)."
    )


def _bbox_to_xywh(bbox: BBox) -> "tuple[int, int, int, int]":
    """Convert our (x1,y1,x2,y2) BBox to OpenCV's integer (x, y, w, h)."""
    x = int(round(bbox.x1))
    y = int(round(bbox.y1))
    w = int(round(bbox.width))
    h = int(round(bbox.height))
    return x, y, w, h


def _xywh_to_bbox(box: "tuple[float, float, float, float]") -> BBox:
    """Convert OpenCV's (x, y, w, h) back to our (x1,y1,x2,y2) BBox."""
    x, y, w, h = box
    return BBox(float(x), float(y), float(x) + float(w), float(y) + float(h))


class KCFTracker(Tracker):
    """Single-object KCF tracker behind the `Tracker` port.

    Parameters
    ----------
    tracker_factory:
        Zero-arg callable returning a fresh OpenCV-style tracker. Defaults to a
        real OpenCV KCF tracker (lazy `cv2` import). Tests inject a fake.
    """

    def __init__(self, tracker_factory: Optional[TrackerFactory] = None) -> None:
        self._factory: TrackerFactory = tracker_factory or _default_kcf_factory
        self._tracker: Any = None
        self._last_bbox: Optional[BBox] = None

    def init(self, image: Image, bbox: BBox) -> None:
        """(Re)seed the tracker from a detection box. A fresh backend is created
        each time so re-detecting cleanly replaces a drifted track."""
        if bbox.width <= 0 or bbox.height <= 0:
            raise ValueError(f"Cannot seed tracker with empty bbox: {bbox!r}")
        self._tracker = self._factory()
        self._tracker.init(image, _bbox_to_xywh(bbox))
        self._last_bbox = bbox

    def update(self, image: Image) -> Optional[BBox]:
        """Advance the tracker on a new frame.

        Returns the new box, or ``None`` if tracking was lost (so the pipeline
        can trigger a re-detect). Calling before `init` returns ``None``.
        """
        if self._tracker is None:
            return None
        ok, box = self._tracker.update(image)
        if not ok:
            self._last_bbox = None
            return None
        bbox = _xywh_to_bbox(box)
        self._last_bbox = bbox
        return bbox

    @property
    def last_bbox(self) -> Optional[BBox]:
        """Most recent successfully tracked box (or None if lost / not started)."""
        return self._last_bbox
