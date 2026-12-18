#!/usr/bin/env python3
"""Model-agnostic ROS 2 2D camera object detector node (YOLO-World, RT-DETR, YOLO, HSV, custom)."""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Callable, Optional

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import Int16MultiArray, String

# M3PRO_INLINE_ADAPTERS_START
sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
from m3pro_detector_adapters import (
    DEFAULT_WEIGHTS, DetectionBox2D, Detector2DFactory, IDetector2D,
    decode_ros_image_bgr, normalize_target_classes, select_best_box,
)
# M3PRO_INLINE_ADAPTERS_END

_PAUSE_STATES = frozenset({
    "MOVE_PREGRASP", "DESCEND_GRASP", "CLOSE_GRIPPER", "LIFT", "VERIFY_JAWS",
    "HOLD_LIFTED", "PLACE_PREGRASP", "PLACE_DESCEND", "PLACE_RELEASE", "RETURN_HOME",
    "LOWER_ABANDON", "RELEASE_ABANDON", "RELEASE_RETRACT", "ABANDONED", "SUCCEEDED", "FAILED",
})
_RESUME_STATES = frozenset({"ACQUIRE_TARGET", "APPROACH_BASE", "SETTLE_REMEASURE"})


class _CallableAdapter(IDetector2D):
  """Lightweight IDetector2D wrapper adapting an injected unit-test callable."""

  def __init__(self, fn: Callable, name: str = "callable") -> None:
    self._fn, self._name = fn, name

  @property
  def backend_name(self) -> str: return self._name
  def validate_config(self) -> None: return None
  def warmup(self) -> None: return None

  def detect(self, frame_bgr: np.ndarray, target_classes: list[str], min_conf: float) -> list[DetectionBox2D]:
    raw = self._fn(frame_bgr, target_classes, min_conf)
    out: list[DetectionBox2D] = []
    for item in raw:
      if isinstance(item, DetectionBox2D):
        out.append(item)
      else:
        out.append(DetectionBox2D(int(round(item[0])), int(round(item[1])), int(round(item[2])), int(round(item[3])), float(item[4])))
    return out


class Detector2DNode(Node):
  """Transport-only ROS 2 node delegating 2D detection to any IDetector2D backend."""

  def __init__(
      self,
      *,
      node_name: str = "m3pro_detector_2d_node",
      default_backend: str = "yoloworld",
      detector: Optional[IDetector2D] = None,
      detector_fn: Optional[Callable] = None,
      parameter_overrides=None,
  ) -> None:
    super().__init__(node_name, parameter_overrides=parameter_overrides or [])
    p = lambda n, d: self.declare_parameter(n, d).value
    backend = str(p("detector_backend", default_backend))
    weights = str(p("weights_path", DEFAULT_WEIGHTS))
    self._min_conf = float(p("min_confidence", 0.18))
    self._min_period_s = 1.0 / max(0.5, float(p("max_inference_hz", 6.0)))
    self._classes = normalize_target_classes(str(p("initial_prompt", "")))
    warmup_on_start = bool(p("warmup_on_start", True))

    if detector is not None:
      detector.validate_config()
      self._detector = detector
    elif detector_fn is not None:
      self._detector = _CallableAdapter(detector_fn, backend)
    else:
      self._detector = Detector2DFactory.create(backend, weights_path=weights)

    self._paused = False
    self._ready = False
    self._last_infer_s = 0.0
    self._frames = 0
    self._detections = 0
    self._last_latency_ms = 0.0

    self._corner_pub = self.create_publisher(Int16MultiArray, str(p("corner_xy_topic", "/corner_xy")), 10)
    self._det_pub = self.create_publisher(String, str(p("detection_topic", "/m3pro/yolo_detection")), 10)
    self._generic_det_pub = self.create_publisher(String, "/m3pro/detections_2d", 10)
    self._status_pub = self.create_publisher(String, str(p("detector_status_topic", "/m3pro/detector_2d_status")), 10)
    self.create_subscription(String, str(p("prompt_topic", "/grasp_prompt")), self._on_prompt, 10)
    self.create_subscription(String, str(p("status_topic", "/m3pro/grasp_status")), self._on_status, 10)
    self.create_subscription(Image, str(p("image_topic", "/camera/color/image_raw")), self._on_image, qos_profile_sensor_data)

    if warmup_on_start:
      self._detector.warmup()
    self._ready = True
    self._publish_detector_status()
    self._status_timer = self.create_timer(1.0, self._publish_detector_status)

  def _publish_detector_status(self) -> None:
    payload = json.dumps({
        "backend": self._detector.backend_name,
        "ready": self._ready,
        "paused": self._paused,
        "frames": self._frames,
        "detections": self._detections,
        "last_latency_ms": round(self._last_latency_ms, 2),
    })
    self._status_pub.publish(String(data=payload))

  def _on_prompt(self, msg: String) -> None:
    self._classes = normalize_target_classes(msg.data)
    self._paused = False

  def _on_status(self, msg: String) -> None:
    try:
      st = json.loads(msg.data).get("state", "")
    except ValueError:
      return
    if st in _PAUSE_STATES:
      self._paused = True
    elif st in _RESUME_STATES and self._classes:
      self._paused = False

  def _on_image(self, msg: Image) -> None:
    """Rate-limit inference, pause during closing/lift, and publish highest-scoring ROI box."""
    if not self._classes or self._paused or not self._ready:
      return
    now_s = time.monotonic()
    if (now_s - self._last_infer_s) < self._min_period_s:
      return
    frame = decode_ros_image_bgr(msg.encoding, int(msg.width), int(msg.height), int(msg.step), msg.data)
    if frame is None:
      return
    self._last_infer_s = now_s
    t0 = time.monotonic()
    boxes = self._detector.detect(frame, self._classes, self._min_conf)
    self._last_latency_ms = (time.monotonic() - t0) * 1000.0
    self._frames += 1
    chosen = select_best_box([(b.x1, b.y1, b.x2, b.y2, b.conf) for b in boxes],
                             int(msg.width), int(msg.height), self._min_conf)
    if chosen is None:
      return
    box, conf = chosen
    self._detections += 1
    self._corner_pub.publish(Int16MultiArray(data=box))
    det_msg = String(data=json.dumps({
        "backend": self._detector.backend_name, "classes": self._classes,
        "corner_xy": box, "conf": round(conf, 3), "latency_ms": round(self._last_latency_ms, 1)}))
    self._det_pub.publish(det_msg)
    self._generic_det_pub.publish(det_msg)


def main() -> None:
  rclpy.init()
  node = Detector2DNode()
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
