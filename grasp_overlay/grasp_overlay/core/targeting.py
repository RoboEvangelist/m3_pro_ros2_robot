"""Pure target-selection helpers — no ROS, no ML framework, no I/O.

Shared by the grasp pipeline and the open-vocabulary bbox node so the
"which detection do we act on?" rule lives in exactly one place.
"""
from __future__ import annotations

from typing import List, Optional

from grasp_overlay.core.models import BBox, Detection


def best_detection(
    detections: "List[Detection]", label: str, min_confidence: float
) -> Optional[Detection]:
    """Pick the detection to act on.

    Keep only detections at/above ``min_confidence``; prefer those whose label
    contains ``label`` (case-insensitive); among the survivors return the most
    confident. Returns ``None`` if nothing qualifies.
    """
    candidates = [d for d in detections if d.confidence >= min_confidence]
    if not candidates:
        return None
    label_l = label.lower()
    matching = [d for d in candidates if label_l in d.label.lower()] or candidates
    return max(matching, key=lambda d: d.confidence)


def bbox_to_corner_xy(bbox: BBox) -> "List[int]":
    """Convert a BBox to the existing grasp seam's ``corner_xy`` payload.

    The robot's ``action_service.grasp_obj`` consumes a ``std_msgs/Int16MultiArray``
    on the ``corner_xy`` topic as ``[x1, y1, x2, y2]`` integer pixels.
    """
    return [int(round(bbox.x1)), int(round(bbox.y1)),
            int(round(bbox.x2)), int(round(bbox.y2))]
