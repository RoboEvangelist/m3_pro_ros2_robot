"""Unit tests for base-fixed camera geometry — pure math, no ROS/numpy.

    cd grasp_overlay
    PYTHONPATH=. python3 -m unittest discover -s tests -v
"""
import math
import unittest

from grasp_overlay.core.fixed_camera_geometry import (
    CameraExtrinsics,
    bbox_center,
    deproject_pixel,
    median_depth,
    pixel_to_base_pose,
    transform_to_base,
)
from grasp_overlay.core.models import CameraIntrinsics

INTR = CameraIntrinsics(fx=480.9, fy=480.8, cx=322.3, cy=240.8)
IDENTITY = CameraExtrinsics(rotation=((1, 0, 0), (0, 1, 0), (0, 0, 1)), translation=(0, 0, 0))


class DeprojectTests(unittest.TestCase):
    def test_center_pixel_projects_along_optical_axis(self):
        # a pixel at the principal point -> x=y=0, z=depth
        p = deproject_pixel(322.3, 240.8, 0.5, INTR)
        self.assertAlmostEqual(p[0], 0.0, places=4)
        self.assertAlmostEqual(p[1], 0.0, places=4)
        self.assertAlmostEqual(p[2], 0.5, places=6)

    def test_offset_pixel_scales_with_depth(self):
        # 480.9 px right of center at 1 m -> x = (480.9)*1/480.9 = 1.0 m
        p = deproject_pixel(322.3 + 480.9, 240.8, 1.0, INTR)
        self.assertAlmostEqual(p[0], 1.0, places=3)

    def test_invalid_depth_returns_none(self):
        self.assertIsNone(deproject_pixel(300, 200, 0.0, INTR))
        self.assertIsNone(deproject_pixel(300, 200, -1.0, INTR))
        self.assertIsNone(deproject_pixel(300, 200, None, INTR))


class TransformTests(unittest.TestCase):
    def test_identity_transform_is_passthrough(self):
        self.assertEqual(transform_to_base((0.1, 0.2, 0.3), IDENTITY), (0.1, 0.2, 0.3))

    def test_translation_only(self):
        ext = CameraExtrinsics(rotation=((1, 0, 0), (0, 1, 0), (0, 0, 1)),
                               translation=(0.09, 0.0, 0.093))
        self.assertEqual(transform_to_base((0.0, 0.0, 0.5), ext), (0.09, 0.0, 0.593))

    def test_rotation_90_about_x(self):
        # Rx(90deg): (x,y,z)->(x,-z,y). optical (0,0,1) -> (0,-1,0)
        c, s = math.cos(math.pi / 2), math.sin(math.pi / 2)
        Rx = ((1, 0, 0), (0, c, -s), (0, s, c))
        ext = CameraExtrinsics(rotation=Rx, translation=(0, 0, 0))
        bx, by, bz = transform_to_base((0.0, 0.0, 1.0), ext)
        self.assertAlmostEqual(bx, 0.0, places=6)
        self.assertAlmostEqual(by, -1.0, places=6)
        self.assertAlmostEqual(bz, 0.0, places=6)


class PoseAndHelperTests(unittest.TestCase):
    def test_pixel_to_base_pose_none_on_bad_depth(self):
        self.assertIsNone(pixel_to_base_pose(300, 200, 0.0, INTR, IDENTITY))

    def test_pixel_to_base_pose_frame_and_values(self):
        pose = pixel_to_base_pose(322.3, 240.8, 0.4, INTR,
                                  CameraExtrinsics(((1, 0, 0), (0, 1, 0), (0, 0, 1)), (0.09, 0, 0.093)))
        self.assertEqual(pose.frame, "base_link")
        self.assertAlmostEqual(pose.x, 0.09, places=4)
        self.assertAlmostEqual(pose.z, 0.493, places=4)

    def test_bbox_center(self):
        self.assertEqual(bbox_center([100, 100, 200, 300]), (150.0, 200.0))

    def test_median_depth_rejects_invalid(self):
        self.assertAlmostEqual(median_depth([0.0, 0.30, 0.32, 0.31, -1.0]), 0.31)
        self.assertIsNone(median_depth([0.0, -1.0, None]))


if __name__ == "__main__":
    unittest.main()
