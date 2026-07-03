"""Pure geometry for a BASE-FIXED depth camera — no ROS, no numpy, no I/O.

The ROSMASTER M3 Pro's depth camera is rigidly mounted to ``base_link`` (URDF
``Camera_Joint``, parent ``base_link``), so a detected pixel + depth maps to the
arm's base frame through a CONSTANT extrinsic transform — independent of arm
posture. This is the correct model for this robot (unlike the stock eye-in-hand
transform in ``grasp.py``, which routes through the end-effector pose).

Pipeline:
    (u, v) pixel + depth  --intrinsics-->  point in camera optical frame
    optical point         --extrinsics-->  point in arm base frame  -->  IK

Camera optical frame follows REP-103 (x right, y down, z forward). The extrinsic
(R, t) maps a point in the optical frame to base_link:  p_base = R @ p_cam + t.
Both intrinsics and extrinsics are injected so they can be calibrated/tested.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from grasp_overlay.core.models import CameraIntrinsics, Pose3D

Vec3 = Tuple[float, float, float]
Mat3 = Sequence[Sequence[float]]  # 3x3 row-major


@dataclass(frozen=True)
class CameraExtrinsics:
    """Rigid transform from camera optical frame to arm base frame.

    ``rotation`` is a 3x3 row-major matrix; ``translation`` is (x, y, z) metres.
    p_base = rotation @ p_optical + translation.
    """

    rotation: Mat3
    translation: Vec3


def deproject_pixel(
    u: float, v: float, depth: float, intr: CameraIntrinsics
) -> Optional[Vec3]:
    """Pinhole back-projection: pixel (u,v) + depth -> point in optical frame.

    Returns ``None`` for a non-positive/invalid depth (so callers skip bad
    readings instead of aiming at the camera origin).
    """
    if depth is None or depth <= 0.0:
        return None
    x = (u - intr.cx) * depth / intr.fx
    y = (v - intr.cy) * depth / intr.fy
    z = depth
    return (x, y, z)


def transform_to_base(p_cam: Vec3, ext: CameraExtrinsics) -> Vec3:
    """Apply the constant optical->base transform: p_base = R @ p_cam + t."""
    r = ext.rotation
    x, y, z = p_cam
    tx, ty, tz = ext.translation
    bx = r[0][0] * x + r[0][1] * y + r[0][2] * z + tx
    by = r[1][0] * x + r[1][1] * y + r[1][2] * z + ty
    bz = r[2][0] * x + r[2][1] * y + r[2][2] * z + tz
    return (bx, by, bz)


def pixel_to_base_pose(
    u: float,
    v: float,
    depth: float,
    intr: CameraIntrinsics,
    ext: CameraExtrinsics,
    frame: str = "base_link",
) -> Optional[Pose3D]:
    """Full base-fixed deprojection: pixel + depth -> Pose3D in the base frame.

    Returns ``None`` if the depth is invalid.
    """
    p_cam = deproject_pixel(u, v, depth, intr)
    if p_cam is None:
        return None
    bx, by, bz = transform_to_base(p_cam, ext)
    return Pose3D(bx, by, bz, frame=frame)


def bbox_center(corner_xy: "Sequence[float]") -> "Tuple[float, float]":
    """Center pixel (u, v) of a [x1,y1,x2,y2] box."""
    x1, y1, x2, y2 = corner_xy
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def median_depth(samples: "List[float]") -> Optional[float]:
    """Median of valid (>0) depth samples, or None if there are none.

    Sampling a small patch around the bbox center and taking the median rejects
    invalid/zero pixels and speckle far better than a single-pixel read.
    """
    vals = sorted(d for d in samples if d is not None and d > 0.0)
    if not vals:
        return None
    n = len(vals)
    mid = n // 2
    return vals[mid] if n % 2 else (vals[mid - 1] + vals[mid]) / 2.0
