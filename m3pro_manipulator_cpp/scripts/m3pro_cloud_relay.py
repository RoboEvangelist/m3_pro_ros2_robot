#!/usr/bin/env python3
"""Jetson-local PointCloud2 workspace filter & strider to keep Wi-Fi DDS traffic <4 Mbps."""
from __future__ import annotations

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2


def decimate_pointcloud_bytes(
    data: bytes,
    point_step: int,
    x_off: int,
    y_off: int,
    z_off: int,
    stride: int = 4,
    min_z: float = 0.08,
    max_z: float = 0.95,
    max_points: int = 5500,
    max_abs_x: float = 0.45,
) -> tuple[bytes, int]:
  """Vectorized NumPy filter keeping finite workspace points at bounded count."""
  if point_step < 12 or len(data) < point_step or x_off < 0 or y_off < 0 or z_off < 0:
    return b"", 0
  n_pts = len(data) // point_step
  rows = np.frombuffer(data, dtype=np.uint8, count=n_pts * point_step).reshape((n_pts, point_step))
  step = max(1, int(stride))
  sub = rows[::step]
  if sub.shape[0] == 0:
    return b"", 0
  x = np.ascontiguousarray(sub[:, x_off:x_off + 4]).view("<f4").ravel()
  y = np.ascontiguousarray(sub[:, y_off:y_off + 4]).view("<f4").ravel()
  z = np.ascontiguousarray(sub[:, z_off:z_off + 4]).view("<f4").ravel()
  mask = (np.isfinite(x) & np.isfinite(y) & np.isfinite(z) &
          (z >= min_z) & (z <= max_z) & (np.abs(x) <= max_abs_x))
  kept = sub[mask]
  if kept.shape[0] == 0:
    return b"", 0
  cap = max(64, int(max_points))
  if kept.shape[0] > cap:
    kept = kept[::max(1, kept.shape[0] // cap)][:cap]
  return kept.tobytes(), int(kept.shape[0])


class CloudRelayNode(Node):
  """Republishes strided workspace-filtered colored PointCloud2 over RELIABLE QoS."""

  def __init__(self, *, parameter_overrides=None) -> None:
    super().__init__("m3pro_cloud_relay", parameter_overrides=parameter_overrides or [])
    p = lambda n, d: self.declare_parameter(n, d).value
    in_topic = str(p("input_topic", "/camera/depth_registered/points"))
    out_topic = str(p("output_topic", "/m3pro/workspace_points"))
    self._stride = int(p("sample_stride", 4))
    self._min_z = float(p("min_z_m", 0.08))
    self._max_z = float(p("max_z_m", 0.95))
    self._max_pts = int(p("max_points", 5500))
    self._max_abs_x = float(p("max_abs_x_m", 0.45))
    rel_qos = QoSProfile(depth=2, reliability=ReliabilityPolicy.RELIABLE)
    self._pub = self.create_publisher(PointCloud2, out_topic, rel_qos)
    self.create_subscription(PointCloud2, in_topic, self._on_cloud, qos_profile_sensor_data)

  def _on_cloud(self, msg: PointCloud2) -> None:
    offs = {f.name: int(f.offset) for f in msg.fields}
    if not ("x" in offs and "y" in offs and "z" in offs):
      return
    payload, count = decimate_pointcloud_bytes(
        bytes(msg.data), int(msg.point_step), offs["x"], offs["y"], offs["z"],
        self._stride, self._min_z, self._max_z, self._max_pts, self._max_abs_x)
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
