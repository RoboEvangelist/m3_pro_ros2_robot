"""In-memory mock adapters: run the GraspPipeline with NO hardware/ROS/network.

Used by the unit tests and for offline development. Each implements one of the
ports in `core/interfaces.py`.
"""
from __future__ import annotations

from typing import Optional

from grasp_overlay.core.interfaces import (
    ArmController,
    CameraSource,
    DepthFrame,
    DepthSensor,
    Image,
    ObjectDetector,
    Tracker,
    VisionLanguageModel,
)
from grasp_overlay.core.models import (
    BBox,
    CameraIntrinsics,
    Detection,
    Intent,
    Pose3D,
)


class MockVLM(VisionLanguageModel):
    """Naive intent parser: strips common pick verbs to extract the target."""

    _VERBS = (
        "grab the", "pick up the", "pick the", "get the",
        "grab", "pick up", "pick", "get",
    )

    def parse_intent(self, command: str) -> Intent:
        text = command.strip().lower().rstrip(".!?")
        label = text
        for verb in self._VERBS:
            if text.startswith(verb):
                label = text[len(verb):].strip()
                break
        return Intent(task="pick", target_label=label)


class MockDetector(ObjectDetector):
    def __init__(self, detections: "Optional[list[Detection]]" = None) -> None:
        self._detections = list(detections) if detections else []

    def detect(self, image: Image, query: str) -> "list[Detection]":
        return list(self._detections)


class MockTracker(Tracker):
    def __init__(self) -> None:
        self._bbox: Optional[BBox] = None

    def init(self, image: Image, bbox: BBox) -> None:
        self._bbox = bbox

    def update(self, image: Image) -> Optional[BBox]:
        return self._bbox


class MockCamera(CameraSource):
    def __init__(self, intrinsics: Optional[CameraIntrinsics] = None) -> None:
        self._intr = intrinsics or CameraIntrinsics(fx=600.0, fy=600.0, cx=320.0, cy=240.0)

    def get_color(self) -> Image:
        return {"w": 640, "h": 480}  # placeholder frame

    def get_depth(self) -> DepthFrame:
        return {"w": 640, "h": 480}

    @property
    def intrinsics(self) -> CameraIntrinsics:
        return self._intr


class MockDepthSensor(DepthSensor):
    def __init__(self, pose: Optional[Pose3D] = None) -> None:
        self._pose = pose if pose is not None else Pose3D(0.10, 0.0, 0.25)

    def deproject(self, bbox, depth, intrinsics) -> Optional[Pose3D]:
        return self._pose


class RecordingArm(ArmController):
    """Records every command in order so tests can assert the grip sequence."""

    def __init__(self, fail_on: Optional[str] = None) -> None:
        self.calls: "list[str]" = []
        self._fail_on = fail_on

    def _ok(self, name: str) -> bool:
        self.calls.append(name)
        return name != self._fail_on

    def move_to_pregrasp(self, pose) -> bool:
        return self._ok("move_to_pregrasp")

    def move_to_grasp(self, pose) -> bool:
        return self._ok("move_to_grasp")

    def open_gripper(self) -> bool:
        return self._ok("open_gripper")

    def close_gripper(self, force=None) -> bool:
        return self._ok("close_gripper")

    def lift(self) -> bool:
        return self._ok("lift")
