#!/usr/bin/env python3
"""Backward-compatible YOLO-World entrypoint delegating to Detector2DNode."""
from __future__ import annotations

import os
import sys

import rclpy

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
from m3pro_detector_adapters import (  # noqa: E402, F401
    DEFAULT_WEIGHTS, DetectionBox2D, Detector2DFactory, IDetector2D,
    decode_ros_image_bgr, normalize_target_classes, select_best_box,
)
from m3pro_detector_2d_node import Detector2DNode  # noqa: E402


class YoloWorldNode(Detector2DNode):
  """Legacy alias for Detector2DNode defaulting to the 'yoloworld' adapter."""

  def __init__(self, *, detector=None, detector_fn=None, parameter_overrides=None) -> None:
    super().__init__(
        node_name="m3pro_yoloworld_node", default_backend="yoloworld",
        detector=detector, detector_fn=detector_fn, parameter_overrides=parameter_overrides)


def main() -> None:
  rclpy.init()
  node = YoloWorldNode()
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
