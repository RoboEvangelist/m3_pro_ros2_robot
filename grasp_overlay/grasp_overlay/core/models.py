"""Framework-agnostic data types for the grasp pipeline.

Pure data — no ROS, no ML framework, no I/O. Safe to import anywhere.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


@dataclass(frozen=True)
class BBox:
    """Axis-aligned pixel bounding box: top-left (x1,y1), bottom-right (x2,y2)."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> "tuple[float, float]":
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)


@dataclass(frozen=True)
class Detection:
    """A detected object: label, confidence in [0,1], and its pixel bbox."""

    label: str
    confidence: float
    bbox: BBox


@dataclass(frozen=True)
class Pose3D:
    """A 3D point in a named reference frame, in meters."""

    x: float
    y: float
    z: float
    frame: str = "camera"


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole camera intrinsics (pixels)."""

    fx: float
    fy: float
    cx: float
    cy: float


@dataclass(frozen=True)
class Intent:
    """A user command parsed into a structured task."""

    task: str                         # e.g. "pick", "place", "none"
    target_label: str                 # e.g. "flip flop"
    constraints: dict = field(default_factory=dict)


class GraspState(str, Enum):
    """States of the grasp state machine."""

    IDLE = "IDLE"
    PARSE_INTENT = "PARSE_INTENT"
    DETECT = "DETECT"
    TRACK = "TRACK"
    ESTIMATE_3D = "ESTIMATE_3D"
    ALIGN = "ALIGN"
    GRIP = "GRIP"
    LIFT = "LIFT"
    VERIFY = "VERIFY"
    DONE = "DONE"
    FAILED = "FAILED"


@dataclass
class GraspResult:
    """Outcome of a pick attempt, including the visited states for testability."""

    success: bool
    final_state: GraspState
    message: str = ""
    states: "list[GraspState]" = field(default_factory=list)
    target: Optional[Detection] = None
    pose: Optional[Pose3D] = None
