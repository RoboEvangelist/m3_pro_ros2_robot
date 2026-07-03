"""Framework-agnostic grasp orchestration (the domain core).

Depends only on the ports in `interfaces.py`, injected via the constructor
(dependency inversion). No ROS, no ML framework, no hardware — so it runs and
is fully unit-testable with mock adapters on any machine.

Flow:  parse intent -> detect -> track -> estimate 3D -> align -> grip -> lift -> verify
"""
from __future__ import annotations

from typing import Callable, Optional

from grasp_overlay.core.interfaces import (
    ArmController,
    CameraSource,
    DepthSensor,
    ObjectDetector,
    Tracker,
    VisionLanguageModel,
)
from grasp_overlay.core.models import (
    Detection,
    GraspResult,
    GraspState,
)
from grasp_overlay.core.targeting import best_detection
from grasp_overlay.core.tracing import NullTracer, Trace, Tracer

# Called on each state transition — lets a ROS Action node emit feedback later.
FeedbackFn = Callable[[GraspState, str], None]


class GraspPipeline:
    """Coordinates the prompt-driven 'see it -> track it -> grab it' sequence."""

    def __init__(
        self,
        vlm: VisionLanguageModel,
        detector: ObjectDetector,
        tracker: Tracker,
        camera: CameraSource,
        depth: DepthSensor,
        arm: ArmController,
        *,
        min_confidence: float = 0.30,
        workspace_z_range: "tuple[float, float]" = (0.02, 0.60),
        on_feedback: Optional[FeedbackFn] = None,
        tracer: Optional[Tracer] = None,
    ) -> None:
        self._vlm = vlm
        self._detector = detector
        self._tracker = tracker
        self._camera = camera
        self._depth = depth
        self._arm = arm
        self._min_confidence = min_confidence
        self._workspace_z_range = workspace_z_range
        self._on_feedback = on_feedback
        self._tracer = tracer or NullTracer()
        self._trace: Trace = Trace(self._tracer, "grasp_pipeline")
        self._states: "list[GraspState]" = []

    # ---- internal helpers ---------------------------------------------------
    def _enter(self, state: GraspState, msg: str = "") -> None:
        self._states.append(state)
        self._trace.emit(state.value, msg)
        if self._on_feedback is not None:
            self._on_feedback(state, msg)

    def _fail(self, msg: str, target: Optional[Detection] = None, pose=None) -> GraspResult:
        self._enter(GraspState.FAILED, msg)
        return GraspResult(False, GraspState.FAILED, msg, list(self._states), target, pose)

    def _best_detection(
        self, detections: "list[Detection]", label: str
    ) -> Optional[Detection]:
        return best_detection(detections, label, self._min_confidence)

    # ---- public API ---------------------------------------------------------
    def pick(self, command: str) -> GraspResult:
        """Attempt to pick the object named in `command`. Returns a GraspResult."""
        self._states = []
        self._trace = Trace(self._tracer, "grasp_pipeline")  # fresh trace id per pick
        self._enter(GraspState.IDLE)

        # 1. Intent
        self._enter(GraspState.PARSE_INTENT, command)
        intent = self._vlm.parse_intent(command)
        if not intent.target_label:
            return self._fail("Could not determine a target object from the command.")

        # 2. Detect (open-vocabulary, seeded by the parsed label)
        self._enter(GraspState.DETECT, intent.target_label)
        image = self._camera.get_color()
        detections = self._detector.detect(image, intent.target_label)
        target = self._best_detection(detections, intent.target_label)
        if target is None:
            return self._fail(
                f"No '{intent.target_label}' detected with sufficient confidence."
            )

        # 3. Track — seeded from the detection box (no manual ROI selection)
        self._enter(GraspState.TRACK, target.label)
        self._tracker.init(image, target.bbox)
        tracked = self._tracker.update(self._camera.get_color()) or target.bbox

        # 4. Estimate 3D grasp point
        self._enter(GraspState.ESTIMATE_3D)
        pose = self._depth.deproject(
            tracked, self._camera.get_depth(), self._camera.intrinsics
        )
        if pose is None:
            return self._fail("Could not estimate a 3D grasp point.", target)
        z_min, z_max = self._workspace_z_range
        if not (z_min <= pose.z <= z_max):
            return self._fail(
                f"Target out of workspace (z={pose.z:.3f} m).", target, pose
            )

        # 5. Align + grip + lift
        self._enter(GraspState.ALIGN)
        if not self._arm.move_to_pregrasp(pose):
            return self._fail("Failed to reach pre-grasp pose.", target, pose)
        if not self._arm.open_gripper():
            return self._fail("Failed to open gripper.", target, pose)
        if not self._arm.move_to_grasp(pose):
            return self._fail("Failed to reach grasp pose.", target, pose)

        self._enter(GraspState.GRIP)
        # Position-controlled preset close (force optional — see ArmController).
        if not self._arm.close_gripper():
            return self._fail("Failed to close gripper.", target, pose)

        self._enter(GraspState.LIFT)
        if not self._arm.lift():
            return self._fail("Failed to lift object.", target, pose)

        # 6. Verify (hook for re-detect / gripper-load check — success stub for now)
        self._enter(GraspState.VERIFY)
        self._enter(GraspState.DONE, f"Picked '{target.label}'.")
        return GraspResult(
            True, GraspState.DONE, f"Picked '{target.label}'.",
            list(self._states), target, pose,
        )
