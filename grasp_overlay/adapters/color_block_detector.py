"""Adapter: color-based block detector implementing the `ObjectDetector` port.

For distinctly-colored objects (the green / yellow / battery blocks on the
floor) a simple HSV color segmentation is far more reliable, faster, and lower
power than an open-vocabulary neural detector — on this scene YOLO-World scored
~0.03 confidence and mis-ranked "green block" to the yellow block, whereas an
HSV mask localizes the green block cleanly. Because both implement the same
`ObjectDetector` port, this is a drop-in swap: the coordinator, pipeline, and
ROS node are unchanged.

Fully local (no model, no download, no network) and low power — a good fit for
the battery-run robot.

Dependency inversion / testability
-----------------------------------
The OpenCV HSV segmentation is injected via ``region_fn`` (defaults to a lazy
`cv2` implementation). Unit tests inject a fake `region_fn` returning known
regions, so they run with no cv2, no image, no hardware.

    region_fn(image, bands, min_sat, min_val) -> list[((x1,y1,x2,y2), area)]
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

from grasp_overlay.core.interfaces import Image, ObjectDetector
from grasp_overlay.core.models import BBox, Detection

# (H_low, H_high) OpenCV hue range 0-179. Some colors need two bands (red wraps).
HsvBand = Tuple[Tuple[int, int, int], Tuple[int, int, int]]
RegionFn = Callable[[Image, "List[HsvBand]", int, int], "List[Tuple[Tuple[int, int, int, int], float]]"]

# Calibrated on the robot's blocks (the "green" block is actually teal, H~97).
DEFAULT_COLOR_BANDS: "Dict[str, List[HsvBand]]" = {
    "green": [((40, 50, 40), (100, 255, 255))],          # includes teal/cyan-green
    "yellow": [((20, 80, 80), (34, 255, 255))],
    "red": [((0, 90, 60), (10, 255, 255)), ((170, 90, 60), (179, 255, 255))],
    "blue": [((100, 90, 40), (130, 255, 255))],
    "orange": [((10, 100, 90), (20, 255, 255))],
}


def _default_cv2_region_fn(
    image: Image, bands: "List[HsvBand]", min_sat: int, min_val: int
) -> "List[Tuple[Tuple[int, int, int, int], float]]":
    """Real HSV segmentation. `cv2`/`numpy` imported lazily (offline-test safe)."""
    import cv2
    import numpy as np

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = None
    for lo, hi in bands:
        lo = (lo[0], max(lo[1], min_sat), max(lo[2], min_val))
        band = cv2.inRange(hsv, lo, hi)
        mask = band if mask is None else cv2.bitwise_or(mask, band)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in contours:
        area = float(cv2.contourArea(c))
        x, y, w, h = cv2.boundingRect(c)
        out.append(((x, y, x + w, y + h), area))
    return out


class ColorBlockDetector(ObjectDetector):
    """Detects a colored object named in the query (e.g. "green block").

    Parameters
    ----------
    color_bands:
        Map of color word -> list of HSV bands. Defaults calibrated to the robot.
    min_area:
        Minimum contour area (px^2) to accept — filters noise/specular blobs.
    conf_area:
        Area at which confidence saturates to 1.0 (linear below).
    region_fn:
        Test seam for the segmentation backend (defaults to cv2 HSV).
    """

    def __init__(
        self,
        color_bands: "Optional[Dict[str, List[HsvBand]]]" = None,
        *,
        min_area: float = 800.0,
        conf_area: float = 3000.0,
        min_saturation: int = 50,
        min_value: int = 40,
        region_fn: Optional[RegionFn] = None,
    ) -> None:
        self._bands = color_bands or DEFAULT_COLOR_BANDS
        self._min_area = min_area
        self._conf_area = conf_area
        self._min_sat = min_saturation
        self._min_val = min_value
        self._region_fn: RegionFn = region_fn or _default_cv2_region_fn

    def _match_color(self, query: str) -> Optional[str]:
        """Find a known color word in the free-text query (longest match wins)."""
        q = query.lower()
        matches = [c for c in self._bands if c in q]
        return max(matches, key=len) if matches else None

    def detect(self, image: Image, query: str) -> "List[Detection]":
        """Return color-segmented detections for the color named in ``query``.

        If the query names no known color, returns [] (so the caller can fall
        back to another detector). Detections are sorted most-confident first.
        """
        color = self._match_color(query)
        if color is None:
            return []
        regions = self._region_fn(image, self._bands[color], self._min_sat, self._min_val)
        detections: List[Detection] = []
        for (x1, y1, x2, y2), area in regions:
            if area < self._min_area:
                continue
            conf = max(0.0, min(1.0, area / self._conf_area))
            detections.append(Detection(query, conf, BBox(float(x1), float(y1), float(x2), float(y2))))
        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections
