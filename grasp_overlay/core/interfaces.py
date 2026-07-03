"""Ports (abstract interfaces) for the grasp pipeline — hexagonal architecture.

The core pipeline depends ONLY on these abstractions. Concrete frameworks
(Gemma, YOLO/YOLO-World, the KCF tracker, the depth camera, the robot arm) live
in `adapters/` and implement these. Swapping a framework — or ROS2 -> ROS3 —
means writing a new adapter; the core logic never changes.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional

from grasp_overlay.core.models import (
    BBox,
    CameraIntrinsics,
    Detection,
    Intent,
    Pose3D,
)

# Image / depth frames are intentionally untyped (Any): the core does not care
# whether they are numpy arrays, ROS Image messages, or file paths. Only the
# adapters that produce/consume them care about the concrete type.
Image = Any
DepthFrame = Any


class VisionLanguageModel(ABC):
    """Turns natural-language commands into structured intent (e.g. Gemma)."""

    @abstractmethod
    def parse_intent(self, command: str) -> Intent:
        ...


class ObjectDetector(ABC):
    """Open-vocabulary detector: text query -> bounding boxes (e.g. YOLO-World)."""

    @abstractmethod
    def detect(self, image: Image, query: str) -> "list[Detection]":
        ...


class Tracker(ABC):
    """Single-object tracker seeded from a bbox (e.g. the existing C++ KCF node)."""

    @abstractmethod
    def init(self, image: Image, bbox: BBox) -> None:
        ...

    @abstractmethod
    def update(self, image: Image) -> Optional[BBox]:
        ...


class CameraSource(ABC):
    """Provides color + depth frames and intrinsics (e.g. the Orbbec camera)."""

    @abstractmethod
    def get_color(self) -> Image:
        ...

    @abstractmethod
    def get_depth(self) -> DepthFrame:
        ...

    @property
    @abstractmethod
    def intrinsics(self) -> CameraIntrinsics:
        ...


class DepthSensor(ABC):
    """Converts a 2D bbox + depth frame into a 3D grasp point."""

    @abstractmethod
    def deproject(
        self, bbox: BBox, depth: DepthFrame, intrinsics: CameraIntrinsics
    ) -> Optional[Pose3D]:
        ...


class ArmController(ABC):
    """Commands the arm + gripper (e.g. the Yahboom M3 Pro arm via arm6_joints)."""

    @abstractmethod
    def move_to_pregrasp(self, pose: Pose3D) -> bool:
        ...

    @abstractmethod
    def move_to_grasp(self, pose: Pose3D) -> bool:
        ...

    @abstractmethod
    def open_gripper(self) -> bool:
        ...

    @abstractmethod
    def close_gripper(self, force: Optional[float] = None) -> bool:
        """Close the gripper. `force` is optional and defaults to the stock
        position-controlled preset close; a force-aware adapter may use it."""
        ...

    @abstractmethod
    def lift(self) -> bool:
        ...
