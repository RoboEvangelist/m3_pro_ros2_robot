"""Unit tests for the grasp pipeline — standard-library unittest (no extra deps).

Run on the Mac or the Jetson with NO installation:
    cd grasp_overlay
    PYTHONPATH=. python3 -m unittest discover -s tests -v

These also run under ROS 2 tooling (`colcon test` / ament), which discovers
unittest.TestCase classes — so no pytest is required.
"""
import unittest

from grasp_overlay.adapters.mock_adapters import (
    MockCamera,
    MockDepthSensor,
    MockDetector,
    MockTracker,
    MockVLM,
    RecordingArm,
)
from grasp_overlay.core.grasp_pipeline import GraspPipeline
from grasp_overlay.core.models import BBox, Detection, GraspState, Pose3D


def _make(detections, arm=None, depth_pose=None):
    arm = arm or RecordingArm()
    pipe = GraspPipeline(
        vlm=MockVLM(),
        detector=MockDetector(detections),
        tracker=MockTracker(),
        camera=MockCamera(),
        depth=MockDepthSensor(depth_pose),
        arm=arm,
    )
    return pipe, arm


class GraspPipelineTests(unittest.TestCase):
    def test_happy_path_picks_object(self):
        det = Detection("flip flop", 0.90, BBox(100, 100, 200, 200))
        pipe, arm = _make([det])
        result = pipe.pick("grab the flip flop")

        self.assertTrue(result.success)
        self.assertEqual(result.final_state, GraspState.DONE)
        self.assertIsNotNone(result.target)
        self.assertEqual(result.target.label, "flip flop")
        # full grip sequence executed, in order
        self.assertEqual(
            arm.calls,
            ["move_to_pregrasp", "open_gripper", "move_to_grasp", "close_gripper", "lift"],
        )
        self.assertIn(GraspState.GRIP, result.states)

    def test_no_detection_fails_without_gripping(self):
        pipe, arm = _make([])  # detector returns nothing
        result = pipe.pick("grab the flip flop")

        self.assertFalse(result.success)
        self.assertEqual(result.final_state, GraspState.FAILED)
        self.assertEqual(arm.calls, [])  # never touches the arm if nothing found

    def test_low_confidence_is_rejected(self):
        det = Detection("flip flop", 0.05, BBox(100, 100, 200, 200))
        pipe, arm = _make([det])
        result = pipe.pick("grab the flip flop")

        self.assertFalse(result.success)
        self.assertEqual(arm.calls, [])

    def test_out_of_workspace_fails_before_grip(self):
        det = Detection("flip flop", 0.90, BBox(100, 100, 200, 200))
        pipe, arm = _make([det], depth_pose=Pose3D(0.10, 0.0, 5.0))  # z=5m: too far
        result = pipe.pick("grab the flip flop")

        self.assertFalse(result.success)
        self.assertEqual(result.final_state, GraspState.FAILED)
        self.assertNotIn("close_gripper", arm.calls)

    def test_arm_failure_propagates(self):
        det = Detection("flip flop", 0.90, BBox(100, 100, 200, 200))
        pipe, arm = _make([det], arm=RecordingArm(fail_on="move_to_grasp"))
        result = pipe.pick("grab the flip flop")

        self.assertFalse(result.success)
        self.assertEqual(result.final_state, GraspState.FAILED)
        self.assertNotIn("close_gripper", arm.calls)  # never grips if align failed

    def test_intent_parsing_extracts_label(self):
        self.assertEqual(MockVLM().parse_intent("grab the flip flop").target_label, "flip flop")
        self.assertEqual(MockVLM().parse_intent("pick up the red cup").target_label, "red cup")
        self.assertEqual(MockVLM().parse_intent("get the bottle").target_label, "bottle")


if __name__ == "__main__":
    unittest.main()
