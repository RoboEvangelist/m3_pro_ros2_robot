"""Unit tests for traceability — no ROS, no network.

Verifies the Tracer port, in-memory capture, shared trace ids, and that a single
request is traceable end-to-end through both the pipeline and the coordinator.

    cd grasp_overlay
    PYTHONPATH=. python3 -m unittest discover -s tests -v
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
from grasp_overlay.core.bbox_targeting import PromptTargetCoordinator
from grasp_overlay.core.grasp_pipeline import GraspPipeline
from grasp_overlay.core.models import BBox, Detection, Intent
from grasp_overlay.core.tracing import (
    ListTracer,
    NullTracer,
    Trace,
    TraceEvent,
)


class TraceCoreTests(unittest.TestCase):
    def test_null_tracer_is_noop(self):
        NullTracer().record(TraceEvent("t", 0, 0.0, "c", "s"))  # must not raise

    def test_list_tracer_captures_in_order(self):
        tr = ListTracer()
        t = Trace(tr, "comp")
        t.emit("a", "m1", x=1)
        t.emit("b", "m2")
        self.assertEqual(tr.stages(), ["a", "b"])
        self.assertEqual([e.seq for e in tr.events], [0, 1])
        self.assertEqual(tr.events[0].data, {"x": 1})

    def test_all_events_share_one_trace_id(self):
        tr = ListTracer()
        t = Trace(tr, "comp")
        t.emit("a")
        t.emit("b")
        ids = {e.trace_id for e in tr.events}
        self.assertEqual(len(ids), 1)

    def test_child_shares_trace_id(self):
        tr = ListTracer()
        parent = Trace(tr, "p")
        parent.emit("x")
        child = parent.child("c")
        child.emit("y")
        self.assertEqual(tr.events[0].trace_id, tr.events[1].trace_id)
        self.assertEqual(tr.events[1].component, "c")

    def test_event_format_is_single_line_with_id(self):
        e = TraceEvent("abcdef123456", 2, 0.0, "coord", "detect", "hi", {"count": 3})
        s = e.format()
        self.assertIn("abcdef12", s)      # short id
        self.assertIn("coord/detect", s)
        self.assertIn("count", s)
        self.assertNotIn("\n", s)


class PipelineTraceTests(unittest.TestCase):
    def test_full_pick_is_traced_end_to_end(self):
        tr = ListTracer()
        det = Detection("green block", 0.9, BBox(100, 100, 200, 200))
        pipe = GraspPipeline(
            vlm=MockVLM(), detector=MockDetector([det]), tracker=MockTracker(),
            camera=MockCamera(), depth=MockDepthSensor(), arm=RecordingArm(),
            tracer=tr,
        )
        result = pipe.pick("grab the green block")
        self.assertTrue(result.success)
        # every visited state produced a trace event, in order, one trace id
        self.assertEqual(tr.stages(), [s.value for s in result.states])
        self.assertEqual(len({e.trace_id for e in tr.events}), 1)

    def test_each_pick_gets_a_fresh_trace_id(self):
        tr = ListTracer()
        det = Detection("green block", 0.9, BBox(1, 1, 2, 2))
        pipe = GraspPipeline(
            vlm=MockVLM(), detector=MockDetector([det]), tracker=MockTracker(),
            camera=MockCamera(), depth=MockDepthSensor(), arm=RecordingArm(),
            tracer=tr,
        )
        pipe.pick("grab the green block")
        first_ids = {e.trace_id for e in tr.events}
        pipe.pick("grab the green block")
        all_ids = {e.trace_id for e in tr.events}
        self.assertEqual(len(all_ids), 2)  # two distinct traces
        self.assertTrue(first_ids.issubset(all_ids))


class _FakeDetector:
    def __init__(self, detections):
        self._d = detections

    def detect(self, image, query):
        return list(self._d)


class _FakeVLM:
    def parse_intent(self, command):
        return Intent("pick", command.lower().replace("grab the", "").strip())


class CoordinatorTraceTests(unittest.TestCase):
    def test_command_to_publish_is_traced(self):
        tr = ListTracer()
        det = _FakeDetector([Detection("green block", 0.9, BBox(10, 10, 50, 50))])
        coord = PromptTargetCoordinator(
            detector=det, publish=lambda x: None, vlm=_FakeVLM(), tracer=tr,
        )
        coord.set_command("grab the green block")
        coord.on_image("frame")
        stages = tr.stages()
        self.assertEqual(stages[0], "command")
        self.assertIn("parse_intent", stages)
        self.assertIn("detect", stages)
        self.assertIn("publish_corner_xy", stages)
        self.assertEqual(len({e.trace_id for e in tr.events}), 1)

    def test_no_match_is_traced(self):
        tr = ListTracer()
        det = _FakeDetector([Detection("green block", 0.05, BBox(0, 0, 5, 5))])
        coord = PromptTargetCoordinator(
            detector=det, publish=lambda x: None, min_confidence=0.30, tracer=tr,
        )
        coord.set_label("green block")
        coord.on_image("frame")
        self.assertIn("no_match", tr.stages())
        self.assertNotIn("publish_corner_xy", tr.stages())


if __name__ == "__main__":
    unittest.main()
