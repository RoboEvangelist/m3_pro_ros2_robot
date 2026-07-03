"""Unit tests for the KCFTracker adapter — no OpenCV, no hardware.

A fake OpenCV-style tracker backend is injected so we exercise the adapter's
bbox<->(x,y,w,h) conversion and lost-track handling without cv2 installed.

    cd grasp_overlay
    PYTHONPATH=. python3 -m unittest discover -s tests -v
"""
import unittest

from grasp_overlay.adapters.kcf_tracker import (
    KCFTracker,
    _bbox_to_xywh,
    _xywh_to_bbox,
)
from grasp_overlay.core.models import BBox


class FakeCVTracker:
    """Mimics an OpenCV tracker: records init, returns a scripted update result."""

    def __init__(self, update_result=None):
        # update_result: (ok, (x, y, w, h)). Defaults to echoing the init box.
        self._update_result = update_result
        self.init_calls = []
        self.update_calls = []
        self._seed_xywh = None

    def init(self, image, xywh):
        self.init_calls.append((image, xywh))
        self._seed_xywh = xywh
        return True

    def update(self, image):
        self.update_calls.append(image)
        if self._update_result is not None:
            return self._update_result
        return True, self._seed_xywh  # echo the seeded box


class ConversionTests(unittest.TestCase):
    def test_bbox_to_xywh_rounds_to_ints(self):
        self.assertEqual(_bbox_to_xywh(BBox(100.4, 50.6, 200.4, 150.6)), (100, 51, 100, 100))

    def test_xywh_to_bbox_roundtrip(self):
        bbox = BBox(10.0, 20.0, 110.0, 220.0)  # w=100, h=200
        x, y, w, h = _bbox_to_xywh(bbox)
        back = _xywh_to_bbox((x, y, w, h))
        self.assertEqual((back.x1, back.y1, back.x2, back.y2), (10.0, 20.0, 110.0, 220.0))


class KCFTrackerTests(unittest.TestCase):
    def test_factory_called_and_box_seeded_on_init(self):
        fake = FakeCVTracker()
        made = []

        def factory():
            made.append(1)
            return fake

        tracker = KCFTracker(tracker_factory=factory)
        tracker.init("frame0", BBox(100, 100, 200, 200))

        self.assertEqual(len(made), 1)  # a fresh backend was created
        self.assertEqual(fake.init_calls[0][1], (100, 100, 100, 100))  # (x,y,w,h)
        self.assertEqual(tracker.last_bbox, BBox(100, 100, 200, 200))

    def test_update_returns_tracked_bbox(self):
        fake = FakeCVTracker(update_result=(True, (110, 105, 100, 100)))
        tracker = KCFTracker(tracker_factory=lambda: fake)
        tracker.init("frame0", BBox(100, 100, 200, 200))

        out = tracker.update("frame1")
        self.assertEqual(out, BBox(110, 105, 210, 205))
        self.assertEqual(tracker.last_bbox, out)
        self.assertEqual(len(fake.update_calls), 1)

    def test_update_returns_none_when_track_lost(self):
        fake = FakeCVTracker(update_result=(False, (0, 0, 0, 0)))
        tracker = KCFTracker(tracker_factory=lambda: fake)
        tracker.init("frame0", BBox(100, 100, 200, 200))

        self.assertIsNone(tracker.update("frame1"))
        self.assertIsNone(tracker.last_bbox)  # cleared on loss

    def test_update_before_init_returns_none(self):
        tracker = KCFTracker(tracker_factory=lambda: FakeCVTracker())
        self.assertIsNone(tracker.update("frame"))

    def test_reinit_creates_fresh_backend(self):
        made = []

        def factory():
            made.append(1)
            return FakeCVTracker()

        tracker = KCFTracker(tracker_factory=factory)
        tracker.init("f0", BBox(0, 0, 10, 10))
        tracker.init("f1", BBox(5, 5, 25, 25))  # re-seed after a re-detect
        self.assertEqual(len(made), 2)

    def test_empty_bbox_rejected(self):
        tracker = KCFTracker(tracker_factory=lambda: FakeCVTracker())
        with self.assertRaises(ValueError):
            tracker.init("frame", BBox(100, 100, 100, 100))  # zero width/height


if __name__ == "__main__":
    unittest.main()
