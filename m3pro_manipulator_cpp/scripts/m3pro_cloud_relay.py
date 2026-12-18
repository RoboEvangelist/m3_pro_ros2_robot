#!/usr/bin/env python3
"""Jetson-local ROI-preserving PointCloud2 filter to keep Wi-Fi DDS <4 Mbps."""
from __future__ import annotations

import time
from typing import Optional

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, PointCloud2
from std_msgs.msg import Int16MultiArray

DEFAULT_STRIDE = 12
DEFAULT_MIN_Z_M = 0.08
DEFAULT_NEAR_Z_M = 0.68
DEFAULT_MAX_Z_M = 0.95
DEFAULT_MAX_POINTS = 1950
DEFAULT_MAX_ABS_X_M = 0.45
DEFAULT_ROI_MARGIN_PX = 24.0
DEFAULT_MAX_ROI_FRAC = 0.5
DEFAULT_ROI_STALE_SEC = 0.75
_NEAR_CAP_NUM = 3
_NEAR_CAP_DEN = 4
_PLANE_STRIDE = 16
_MIN_PLANE_PTS = 24
_PLANE_INLIER_M = 0.025
_FG_CLEARANCE_M = 0.007
_FG_BUDGET_NUM = 4
_FG_BUDGET_DEN = 5
MIN_POINT_STEP_BYTES = 12
MIN_CAP_POINTS = 64
MIN_ROI_CAP_POINTS = 16


def _read_f32_col(rows: np.ndarray, off: int) -> np.ndarray:
  """Read one little-endian float32 coordinate column via zero-copy view when 4B-aligned."""
  if rows.shape[1] % 4 == 0 and off % 4 == 0 and rows.flags["C_CONTIGUOUS"]:
    return rows.view("<f4")[:, off // 4]
  return np.ascontiguousarray(rows[:, off:off + 4]).view("<f4").ravel()


def _cap_rows(arr: np.ndarray, cap: int) -> np.ndarray:
  """Uniformly subsample array rows down to at most cap elements."""
  if cap <= 0:
    return arr[:0]
  if arr.shape[0] <= cap:
    return arr
  return arr[np.linspace(0, arr.shape[0] - 1, num=cap, dtype=np.intp)]


def _prioritize_above_floor(
    valid_rows: np.ndarray, x_off: int, y_off: int, z_off: int, cap: int,
) -> np.ndarray:
  """Reserve the configured foreground share of point budget for points elevated above a 2-pass LSTSQ floor plane."""
  if cap <= 0 or valid_rows.shape[0] <= cap:
    return _cap_rows(valid_rows, cap)
  x, y, z = _read_f32_col(valid_rows, x_off), _read_f32_col(valid_rows, y_off), _read_f32_col(valid_rows, z_off)
  sx, sy, sz = x[::_PLANE_STRIDE], y[::_PLANE_STRIDE], z[::_PLANE_STRIDE]
  if sx.size < _MIN_PLANE_PTS:
    return _cap_rows(valid_rows, cap)
  coef, *_ = np.linalg.lstsq(np.column_stack((sx, sz, np.ones_like(sx))), sy, rcond=None)
  inl = np.abs((coef[0] * sx + coef[1] * sz + coef[2]) - sy) < _PLANE_INLIER_M
  if int(np.count_nonzero(inl)) >= _MIN_PLANE_PTS:
    coef, *_ = np.linalg.lstsq(np.column_stack((sx[inl], sz[inl], np.ones(int(np.count_nonzero(inl))))), sy[inl], rcond=None)
  h_cam = (coef[0] * x + coef[1] * z + coef[2]) - y
  fg_mask = h_cam > _FG_CLEARANCE_M
  fg_kept = _cap_rows(valid_rows[fg_mask], (cap * _FG_BUDGET_NUM) // _FG_BUDGET_DEN)
  bg_kept = _cap_rows(valid_rows[~fg_mask], max(0, cap - int(fg_kept.shape[0])))
  return np.concatenate((fg_kept, bg_kept), axis=0)


def _decimate_no_roi(
    rows: np.ndarray, x_off: int, y_off: int, z_off: int, step: int,
    min_z: float, near_z_lim: float, max_z: float, max_abs_x: float, cap: int,
) -> np.ndarray:
  """Retain dense foreground-prioritized near points and strided far workspace coverage."""
  near_sub = rows[::max(1, step // 3)]
  nx, ny, nz = _read_f32_col(near_sub, x_off), _read_f32_col(near_sub, y_off), _read_f32_col(near_sub, z_off)
  near_mask = (np.isfinite(nx) & np.isfinite(ny) & np.isfinite(nz) &
               (nz >= min_z) & (nz <= near_z_lim) & (np.abs(nx) <= max_abs_x))
  near_kept = _prioritize_above_floor(near_sub[near_mask], x_off, y_off, z_off, (cap * _NEAR_CAP_NUM) // _NEAR_CAP_DEN)
  sub = rows[::step]
  x, y, z = _read_f32_col(sub, x_off), _read_f32_col(sub, y_off), _read_f32_col(sub, z_off)
  far_mask = (np.isfinite(x) & np.isfinite(y) & np.isfinite(z) &
              (z > near_z_lim) & (z <= max_z) & (np.abs(x) <= max_abs_x))
  far_kept = _cap_rows(sub[far_mask], max(0, cap - int(near_kept.shape[0])))
  return np.concatenate((near_kept, far_kept), axis=0)


def _decimate_with_roi(
    rows: np.ndarray, x_off: int, y_off: int, z_off: int, step: int,
    min_z: float, max_z: float, max_abs_x: float, cap: int,
    roi_xyxy: tuple[int, int, int, int], intrinsics: tuple[float, float, float, float],
    roi_margin_px: float,
) -> np.ndarray:
  """Project 2D ROI frustum to retain 1:1 target object points plus strided scene context."""
  x, y, z = _read_f32_col(rows, x_off), _read_f32_col(rows, y_off), _read_f32_col(rows, z_off)
  ws_mask = (np.isfinite(x) & np.isfinite(y) & np.isfinite(z) &
             (z >= min_z) & (z <= max_z) & (np.abs(x) <= max_abs_x))
  x1, y1, x2, y2 = roi_xyxy
  fx, fy, cx, cy = intrinsics
  kx_lo, kx_hi = (min(x1, x2) - roi_margin_px - cx) / fx, (max(x1, x2) + roi_margin_px - cx) / fx
  ky_lo, ky_hi = (min(y1, y2) - roi_margin_px - cy) / fy, (max(y1, y2) + roi_margin_px - cy) / fy
  roi_mask = ws_mask & (x >= kx_lo * z) & (x <= kx_hi * z) & (y >= ky_lo * z) & (y <= ky_hi * z)
  roi_idx = np.flatnonzero(roi_mask)
  roi_cap = max(MIN_ROI_CAP_POINTS, int(cap * DEFAULT_MAX_ROI_FRAC))
  if roi_idx.size > roi_cap:
    roi_idx = roi_idx[::max(1, (roi_idx.size + roi_cap - 1) // roi_cap)][:roi_cap]
  bg_kept = _cap_rows(rows[::step][ws_mask[::step] & (~roi_mask[::step])], max(0, cap - roi_idx.size))
  return np.concatenate((rows[roi_idx], bg_kept), axis=0)


def decimate_pointcloud_bytes(
    data: bytes, point_step: int, x_off: int, y_off: int, z_off: int,
    stride: int = DEFAULT_STRIDE, min_z: float = DEFAULT_MIN_Z_M, max_z: float = DEFAULT_MAX_Z_M,
    max_points: int = DEFAULT_MAX_POINTS, max_abs_x: float = DEFAULT_MAX_ABS_X_M,
    roi_xyxy: Optional[tuple[int, int, int, int]] = None,
    intrinsics: Optional[tuple[float, float, float, float]] = None,
    roi_margin_px: float = DEFAULT_ROI_MARGIN_PX, near_z: float = DEFAULT_NEAR_Z_M,
) -> tuple[bytes, int]:
  """Keep 1:1 finite points in active 2D ROI plus strided workspace/floor points."""
  if point_step < MIN_POINT_STEP_BYTES or len(data) < point_step or x_off < 0 or y_off < 0 or z_off < 0:
    return b"", 0
  n_pts = len(data) // point_step
  rows = np.frombuffer(data, dtype=np.uint8, count=n_pts * point_step).reshape((n_pts, point_step))
  step, cap = max(1, int(stride)), max(MIN_CAP_POINTS, int(max_points))
  if roi_xyxy is not None and intrinsics is not None and intrinsics[0] > 0.0 and intrinsics[1] > 0.0:
    kept = _decimate_with_roi(rows, x_off, y_off, z_off, step, min_z, max_z, max_abs_x, cap,
                              roi_xyxy, intrinsics, roi_margin_px)
  else:
    kept = _decimate_no_roi(rows, x_off, y_off, z_off, step, min_z, min(max_z, float(near_z)),
                            max_z, max_abs_x, cap)
  return (kept.tobytes(), int(kept.shape[0])) if kept.shape[0] > 0 else (b"", 0)


class CloudRelayNode(Node):
  """Republishes ROI-dense workspace-filtered colored PointCloud2 over RELIABLE QoS."""

  def __init__(self, *, parameter_overrides=None) -> None:
    super().__init__("m3pro_cloud_relay", parameter_overrides=parameter_overrides or [])
    p = lambda n, d: self.declare_parameter(n, d).value
    in_topic = str(p("input_topic", "/camera/depth_registered/points"))
    out_topic = str(p("output_topic", "/m3pro/workspace_points"))
    corner_topic = str(p("corner_xy_topic", "/corner_xy"))
    info_topic = str(p("color_info_topic", "/camera/color/camera_info"))
    self._stride = int(p("sample_stride", DEFAULT_STRIDE))
    self._min_z = float(p("min_z_m", DEFAULT_MIN_Z_M))
    self._near_z = float(p("near_z_m", DEFAULT_NEAR_Z_M))
    self._max_z = float(p("max_z_m", DEFAULT_MAX_Z_M))
    self._max_pts = int(p("max_points", DEFAULT_MAX_POINTS))
    self._max_abs_x = float(p("max_abs_x_m", DEFAULT_MAX_ABS_X_M))
    self._roi_margin_px = float(p("roi_margin_px", DEFAULT_ROI_MARGIN_PX))
    self._roi_stale_s = float(p("roi_stale_sec", DEFAULT_ROI_STALE_SEC))
    self._roi_xyxy: Optional[tuple[int, int, int, int]] = None
    self._roi_stamp_s = 0.0
    self._intrinsics: Optional[tuple[float, float, float, float]] = None

    rel_qos = QoSProfile(depth=2, reliability=ReliabilityPolicy.RELIABLE)
    self._pub = self.create_publisher(PointCloud2, out_topic, rel_qos)
    self.create_subscription(PointCloud2, in_topic, self._on_cloud, qos_profile_sensor_data)
    self.create_subscription(Int16MultiArray, corner_topic, self._on_corner, 10)
    self.create_subscription(CameraInfo, info_topic, self._on_info, qos_profile_sensor_data)

  def _on_corner(self, msg: Int16MultiArray) -> None:
    if len(msg.data) >= 4:
      self._roi_xyxy = (int(msg.data[0]), int(msg.data[1]), int(msg.data[2]), int(msg.data[3]))
      self._roi_stamp_s = time.monotonic()

  def _on_info(self, msg: CameraInfo) -> None:
    if len(msg.k) >= 6 and msg.k[0] > 0.0 and msg.k[4] > 0.0:
      self._intrinsics = (float(msg.k[0]), float(msg.k[4]), float(msg.k[2]), float(msg.k[5]))

  def _on_cloud(self, msg: PointCloud2) -> None:
    offs = {f.name: int(f.offset) for f in msg.fields}
    if not ("x" in offs and "y" in offs and "z" in offs):
      return
    roi = (self._roi_xyxy
           if (self._roi_xyxy is not None and (time.monotonic() - self._roi_stamp_s) <= self._roi_stale_s)
           else None)
    payload, count = decimate_pointcloud_bytes(
        bytes(msg.data), int(msg.point_step), offs["x"], offs["y"], offs["z"],
        self._stride, self._min_z, self._max_z, self._max_pts, self._max_abs_x,
        roi_xyxy=roi, intrinsics=self._intrinsics, roi_margin_px=self._roi_margin_px,
        near_z=self._near_z)
    if count <= 0:
      return
    out = PointCloud2()
    out.header = msg.header
    out.height = 1
    out.width = count
    out.fields = msg.fields
    out.is_bigendian = msg.is_bigendian
    out.point_step = msg.point_step
    out.row_step = count * int(msg.point_step)
    out.is_dense = True
    out.data = payload
    self._pub.publish(out)


def main() -> None:
  rclpy.init()
  node = CloudRelayNode()
  try:
    rclpy.spin(node)
  except KeyboardInterrupt:
    pass
  finally:
    node.destroy_node()
    if rclpy.ok():
      rclpy.shutdown()


if __name__ == "__main__":
  main()
