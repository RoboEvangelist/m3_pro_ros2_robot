"""Unit tests for the open-vocab targeting path — no ROS, no torch, no cv2, no net.

Covers:
  * core/targeting.py     (best_detection + bbox_to_corner_xy)
  * core/bbox_targeting.py (PromptTargetCoordinator)
  * adapters/yoloworld_detector.py (with a fake model backend)

    cd grasp_overlay
    PYTHONPATH=. python3 -m unittest discover -s tests -v
"""
import unittest

from grasp_overlay.adapters.detector_factory import available_detectors, create_object_detector
from grasp_overlay.adapters.rtdetr_detector import RtDetrDetector
from grasp_overlay.adapters.yoloworld_detector import YoloWorldDetector
from grasp_overlay.core.bbox_targeting import PromptTargetCoordinator
from grasp_overlay.core.models import BBox, Detection, Intent
from grasp_overlay.core.targeting import best_detection, bbox_to_corner_xy


# --------------------------------------------------------------------------- #
# targeting helpers
# --------------------------------------------------------------------------- #
class TargetingTests(unittest.TestCase):
    def test_best_detection_prefers_label_match_then_confidence(self):
        dets = [
            Detection("sandal", 0.95, BBox(0, 0, 10, 10)),
            Detection("flip flop", 0.60, BBox(1, 1, 11, 11)),
            Detection("flip flop", 0.80, BBox(2, 2, 12, 12)),
        ]
        best = best_detection(dets, "flip flop", 0.30)
        self.assertEqual(best.label, "flip flop")
        self.assertEqual(best.confidence, 0.80)  # most confident among label matches

    def test_best_detection_filters_low_confidence(self):
        dets = [Detection("flip flop", 0.10, BBox(0, 0, 10, 10))]
        self.assertIsNone(best_detection(dets, "flip flop", 0.30))

    def test_best_detection_falls_back_when_no_label_match(self):
        dets = [Detection("cup", 0.90, BBox(0, 0, 10, 10))]
        best = best_detection(dets, "flip flop", 0.30)
        self.assertEqual(best.label, "cup")  # nothing matched -> most confident

    def test_bbox_to_corner_xy_rounds_to_ints(self):
        self.assertEqual(bbox_to_corner_xy(BBox(10.4, 20.6, 110.5, 220.4)), [10, 21, 110, 220])


# --------------------------------------------------------------------------- #
# coordinator
# --------------------------------------------------------------------------- #
class _FakeDetector:
    def __init__(self, detections):
        self._d = detections
        self.queries = []

    def detect(self, image, query):
        self.queries.append(query)
        return list(self._d)


class _FakeVLM:
    def parse_intent(self, command):
        # crude: drop a leading "grab the "
        label = command.lower().replace("grab the", "").strip()
        return Intent(task="pick", target_label=label)


class CoordinatorTests(unittest.TestCase):
    def _coord(self, detections, vlm=None):
        published = []
        det = _FakeDetector(detections)
        coord = PromptTargetCoordinator(
            detector=det, publish=published.append, vlm=vlm, min_confidence=0.30
        )
        return coord, published, det

    def test_no_target_means_no_detection_or_publish(self):
        coord, published, det = self._coord([Detection("flip flop", 0.9, BBox(0, 0, 10, 10))])
        self.assertIsNone(coord.on_image("frame"))  # no command set yet
        self.assertEqual(det.queries, [])
        self.assertEqual(published, [])

    def test_set_label_then_publishes_corner_xy(self):
        det_box = Detection("flip flop", 0.9, BBox(100, 100, 200, 200))
        coord, published, _ = self._coord([det_box])
        coord.set_label("flip flop")
        out = coord.on_image("frame")
        self.assertEqual(out, [100, 100, 200, 200])
        self.assertEqual(published, [[100, 100, 200, 200]])

    def test_one_shot_clears_target_after_publish(self):
        coord, published, _ = self._coord([Detection("flip flop", 0.9, BBox(0, 0, 10, 10))])
        coord.set_label("flip flop")
        coord.on_image("frame")
        self.assertIsNone(coord.target_label)          # cleared
        self.assertIsNone(coord.on_image("frame"))     # second frame is a no-op
        self.assertEqual(len(published), 1)

    def test_no_match_does_not_publish_or_clear(self):
        coord, published, _ = self._coord([Detection("flip flop", 0.05, BBox(0, 0, 10, 10))])
        coord.set_label("flip flop")
        self.assertIsNone(coord.on_image("frame"))
        self.assertEqual(published, [])
        self.assertEqual(coord.target_label, "flip flop")  # still active for next frame

    def test_set_command_uses_vlm_to_extract_label(self):
        coord, published, det = self._coord(
            [Detection("flip flop", 0.9, BBox(1, 2, 3, 4))], vlm=_FakeVLM()
        )
        coord.set_command("grab the flip flop")
        self.assertEqual(coord.target_label, "flip flop")
        coord.on_image("frame")
        self.assertEqual(det.queries, ["flip flop"])
        self.assertEqual(published, [[1, 2, 3, 4]])


# --------------------------------------------------------------------------- #
# YOLO-World adapter (fake model backend)
# --------------------------------------------------------------------------- #
class _FakeBox:
    def __init__(self, xyxy, conf):
        self.xyxy = [xyxy]   # Ultralytics nests: shape (1,4)
        self.conf = [conf]


class _FakeResult:
    def __init__(self, boxes):
        self.boxes = boxes


class _FakeModel:
    def __init__(self, boxes):
        self._boxes = boxes
        self.classes_set = []
        self.predict_calls = 0

    def set_classes(self, classes):
        self.classes_set.append(list(classes))

    def predict(self, image):
        self.predict_calls += 1
        return [_FakeResult(self._boxes)]


class YoloWorldDetectorTests(unittest.TestCase):
    def test_detect_sets_classes_and_parses_boxes(self):
        model = _FakeModel([_FakeBox([10.0, 20.0, 110.0, 220.0], 0.77)])
        det = YoloWorldDetector(model_factory=lambda: model, min_confidence=0.30)
        out = det.detect("frame", "flip flop")

        self.assertEqual(model.classes_set, [["flip flop"]])
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].label, "flip flop")
        self.assertAlmostEqual(out[0].confidence, 0.77)
        self.assertEqual(
            (out[0].bbox.x1, out[0].bbox.y1, out[0].bbox.x2, out[0].bbox.y2),
            (10.0, 20.0, 110.0, 220.0),
        )

    def test_detect_filters_below_min_confidence(self):
        model = _FakeModel([_FakeBox([0, 0, 10, 10], 0.10)])
        det = YoloWorldDetector(model_factory=lambda: model, min_confidence=0.30)
        self.assertEqual(det.detect("frame", "flip flop"), [])

    def test_classes_not_reset_when_query_unchanged(self):
        model = _FakeModel([_FakeBox([0, 0, 10, 10], 0.9)])
        det = YoloWorldDetector(model_factory=lambda: model)
        det.detect("f1", "flip flop")
        det.detect("f2", "flip flop")
        self.assertEqual(model.classes_set, [["flip flop"]])  # set once
        self.assertEqual(model.predict_calls, 2)

    def test_missing_weights_path_raises(self):
        with self.assertRaises(FileNotFoundError):
            YoloWorldDetector("/nonexistent/weights.pt")

    def test_no_weights_and_no_factory_raises(self):
        with self.assertRaises(ValueError):
            YoloWorldDetector()

    def test_coordinator_continuous_one_shot_false_and_clear(self):
        published = []
        class _FakeDet:
            def detect(self, _img, _label):
                return [Detection("red", 0.9, BBox(50, 40, 110, 80))]
        coord = PromptTargetCoordinator(
            detector=_FakeDet(),
            publish=lambda b: published.append(list(b)),
            vlm=None,
            min_confidence=0.1,
        )
        coord.set_command("red")
        self.assertIsNotNone(coord.on_image("frame1", one_shot=False))
        self.assertEqual(coord.target_label, "red")
        self.assertIsNotNone(coord.on_image("frame2", one_shot=False))
        self.assertEqual(len(published), 2)
        coord.clear()
        self.assertIsNone(coord.target_label)

    def test_rtdetr_adapter_and_detector_factory_swap(self):
        class _ClsBox:
            def __init__(self, xyxy, conf, cls_id):
                self.xyxy, self.conf, self.cls = [xyxy], [conf], [cls_id]
        class _Res:
            names = {0: "cup", 1: "bottle"}
            boxes = [_ClsBox([10, 20, 90, 120], 0.85, 0), _ClsBox([100, 20, 180, 120], 0.90, 1)]
        class _Model:
            def predict(self, _img): return [_Res()]

        for name in ("color", "rtdetr", "yolo", "yoloworld"):
            self.assertIn(name, available_detectors())
        det = create_object_detector("rtdetr", min_confidence=0.30, model_factory=_Model)
        self.assertIsInstance(det, RtDetrDetector)
        cups = det.detect("frame", "red cup")
        self.assertEqual(len(cups), 1)
        self.assertEqual(cups[0].label, "cup")
        with self.assertRaises(ValueError):
            create_object_detector("unknown_backend")
        with self.assertRaises(FileNotFoundError):
            RtDetrDetector("/nonexistent/rtdetr.pt")


if __name__ == "__main__":
    unittest.main()
