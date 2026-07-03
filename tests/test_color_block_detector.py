"""Unit tests for ColorBlockDetector — no cv2, no image, no hardware.

A fake region backend returns known (bbox, area) regions so we test color-word
parsing, area filtering, confidence, and sorting without OpenCV.

    cd grasp_overlay
    PYTHONPATH=. python3 -m unittest discover -s tests -v
"""
import unittest

from grasp_overlay.adapters.color_block_detector import ColorBlockDetector
from grasp_overlay.core.models import Detection


def _detector(regions_by_color, **kw):
    """Build a detector whose segmentation returns scripted regions per color."""
    def region_fn(image, bands, min_sat, min_val):
        # `bands` identity tells us which color was requested via a marker band.
        return regions_by_color.get(image, [])
    return ColorBlockDetector(region_fn=region_fn, **kw)


class ColorBlockDetectorTests(unittest.TestCase):
    def test_unknown_color_returns_empty(self):
        det = ColorBlockDetector(region_fn=lambda *a: [(((0, 0, 1, 1), 9999.0))])
        self.assertEqual(det.detect("frame", "banana thing"), [])

    def test_matches_color_word_inside_phrase(self):
        # region_fn keyed by image; here we just assert a color was matched (non-empty)
        det = ColorBlockDetector(region_fn=lambda img, bands, s, v: [((10, 20, 60, 80), 3000.0)])
        out = det.detect("frame", "grab the green block")
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].label, "grab the green block")
        self.assertEqual((out[0].bbox.x1, out[0].bbox.y1, out[0].bbox.x2, out[0].bbox.y2),
                         (10.0, 20.0, 60.0, 80.0))

    def test_area_filter_drops_small_blobs(self):
        det = ColorBlockDetector(
            region_fn=lambda *a: [((0, 0, 5, 5), 100.0), ((10, 10, 60, 70), 2500.0)],
            min_area=800.0,
        )
        out = det.detect("frame", "green")
        self.assertEqual(len(out), 1)          # the 100-area blob is filtered
        self.assertEqual(out[0].bbox.area, 50 * 60)

    def test_confidence_scales_with_area_and_saturates(self):
        det = ColorBlockDetector(
            region_fn=lambda *a: [((0, 0, 10, 10), 1500.0), ((0, 0, 10, 10), 6000.0)],
            min_area=1.0, conf_area=3000.0,
        )
        out = det.detect("frame", "green")
        self.assertEqual(out[0].confidence, 1.0)          # 6000/3000 -> saturates
        self.assertAlmostEqual(out[1].confidence, 0.5)    # 1500/3000

    def test_results_sorted_most_confident_first(self):
        det = ColorBlockDetector(
            region_fn=lambda *a: [((0, 0, 10, 10), 1000.0), ((0, 0, 20, 20), 3000.0)],
            min_area=1.0,
        )
        out = det.detect("frame", "yellow")
        self.assertGreaterEqual(out[0].confidence, out[1].confidence)

    def test_known_colors_available(self):
        det = ColorBlockDetector(region_fn=lambda *a: [])
        for color in ("green", "yellow", "red", "blue"):
            self.assertEqual(det.detect("frame", color), [])  # no regions -> empty, no error


if __name__ == "__main__":
    unittest.main()
