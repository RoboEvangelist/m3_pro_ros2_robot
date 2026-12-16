#!/usr/bin/env python3
"""YOLO-World open-vocabulary ROS 2 node for M3 Pro (/corner_xy + /m3pro/yolo_detection)."""
from __future__ import annotations

import json
import math
import os
import time
from typing import Callable, Iterable, Optional

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import Int16MultiArray, String

DEFAULT_WEIGHTS = "/home/jetson/MODELS/yoloworld/yolov8s-worldv2.pt"
_ABORT_TOKENS = ("abort", "stop", "cancel", "put down", "place")
_PREFIXES = ("pick up", "grab", "grasp", "find", "fetch", "get", "the", "an", "a")
_COLORS = ("red", "blue", "green", "yellow", "orange", "black", "white")
_PAUSE_STATES = frozenset({
    "MOVE_PREGRASP", "DESCEND_GRASP", "CLOSE_GRIPPER", "LIFT", "VERIFY_JAWS",
    "HOLD_LIFTED", "PLACE_PREGRASP", "PLACE_DESCEND", "PLACE_RELEASE", "RETURN_HOME",
    "SUCCEEDED", "FAILED"})
_RESUME_STATES = frozenset({"IDLE", "ACQUIRE_TARGET", "APPROACH_BASE", "SETTLE_REMEASURE"})
_MAX_BOX_AREA_FRAC = 0.65
_CENTER_WEIGHT = 0.15


def normalize_target_classes(prompt: str) -> list[str]:
  """Convert a natural prompt into YOLO-World class aliases, or [] for stop/place."""
  text = " ".join(prompt.strip().lower().split())
  if not text or any(tok in text for tok in _ABORT_TOKENS):
    return []
  while True:
    for pfx in _PREFIXES:
      if text == pfx:
        return []
      if text.startswith(pfx + " "):
        text = text[len(pfx) + 1:].strip()
        break
    else:
      break
  if not text:
    return []
  classes = [text]
  if "cylinder" in text:
    words = set(text.split())
    for col in _COLORS:
      if col in words:
        classes.extend(a for a in (f"{col} block", f"{col} can") if a not in classes)
        break
  return classes

def decode_ros_image_bgr(
    encoding: str, width: int, height: int, step: int, data: bytes
) -> Optional[np.ndarray]:
  """Decode bgr8 or rgb8 sensor_msgs/Image payload into contiguous uint8 BGR array."""
  if width <= 0 or height <= 0 or step < width * 3 or len(data) < height * step:
    return None
  enc = encoding.lower()
  if enc not in ("bgr8", "rgb8"):
    return None
  rows = np.frombuffer(data, dtype=np.uint8, count=height * step).reshape((height, step))
  img = rows[:, : width * 3].reshape((height, width, 3))
  return img[:, :, ::-1].copy() if enc == "rgb8" else np.ascontiguousarray(img)

def select_best_box(
    boxes_xyxy_conf: Iterable[tuple[float, float, float, float, float]],
    img_w: int, img_h: int, min_conf: float,
) -> Optional[tuple[list[int], float]]:
  """Pick highest-scoring box above min_conf excluding oversized >65% frame boxes."""
  if img_w <= 0 or img_h <= 0:
    return None
  frame_area = float(img_w * img_h)
  half_diag = max(1.0, math.hypot(0.5 * img_w, 0.5 * img_h))
  best_score, best_result = -1.0, None
  for raw in boxes_xyxy_conf:
    x1, y1, x2, y2, conf = (float(v) for v in raw)
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2, conf)) or conf < min_conf:
      continue
    cx1, cx2 = max(0, min(img_w - 1, int(round(x1)))), max(0, min(img_w, int(round(x2))))
    cy1, cy2 = max(0, min(img_h - 1, int(round(y1)))), max(0, min(img_h, int(round(y2))))
    area = float((cx2 - cx1) * (cy2 - cy1))
    if cx2 <= cx1 or cy2 <= cy1 or area < 4.0 or (area / frame_area) > _MAX_BOX_AREA_FRAC:
      continue
    dist_norm = math.hypot(0.5 * (cx1 + cx2 - img_w), 0.5 * (cy1 + cy2 - img_h)) / half_diag
    score = conf * (1.0 - _CENTER_WEIGHT * dist_norm)
    if score > best_score:
      best_score, best_result = score, ([cx1, cy1, cx2, cy2], conf)
  return best_result

class _LazyYoloWorld:
  def __init__(self, weights_path: str) -> None:
    self._weights_path, self._model, self._last_classes = weights_path, None, ()

  def __call__(self, frame_bgr: np.ndarray, classes: list[str], min_conf: float) -> list[tuple]:
    if self._model is None:
      os.environ.setdefault("YOLO_OFFLINE", "1")
      from ultralytics import YOLOWorld
      self._model = YOLOWorld(self._weights_path)
    key = tuple(classes)
    if key != self._last_classes:
      self._model.set_classes(list(key))
      self._last_classes = key
    results = self._model.predict(frame_bgr, conf=min_conf, verbose=False)
    if not results or results[0].boxes is None or len(results[0].boxes) == 0:
      return []
    xyxy, confs = results[0].boxes.xyxy.cpu().numpy(), results[0].boxes.conf.cpu().numpy()
    return [(float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(c)) for b, c in zip(xyxy, confs)]

class YoloWorldNode(Node):
  """Publishes filtered /corner_xy ROIs from YOLO-World, pausing during grasp execution."""

  def __init__(self, *, detector_fn: Optional[Callable] = None, parameter_overrides=None) -> None:
    super().__init__("m3pro_yoloworld_node", parameter_overrides=parameter_overrides or [])
    p = lambda n, d: self.declare_parameter(n, d).value
    self._weights = str(p("weights_path", DEFAULT_WEIGHTS))
    self._min_conf = float(p("min_confidence", 0.18))
    self._min_period_s = 1.0 / max(0.5, float(p("max_inference_hz", 6.0)))
    self._classes = normalize_target_classes(str(p("initial_prompt", "")))
    self._detector = detector_fn if detector_fn is not None else _LazyYoloWorld(self._weights)
    self._paused, self._last_infer_s = False, 0.0
    self._corner_pub = self.create_publisher(Int16MultiArray, str(p("corner_xy_topic", "/corner_xy")), 10)
    self._det_pub = self.create_publisher(String, str(p("detection_topic", "/m3pro/yolo_detection")), 10)
    self.create_subscription(String, str(p("prompt_topic", "/grasp_prompt")), self._on_prompt, 10)
    self.create_subscription(String, str(p("status_topic", "/m3pro/grasp_status")), self._on_status, 10)
    self.create_subscription(Image, str(p("image_topic", "/camera/color/image_raw")), self._on_image, qos_profile_sensor_data)

  def _on_prompt(self, msg: String) -> None:
    self._classes, self._paused = normalize_target_classes(msg.data), False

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
    if not self._classes or self._paused:
      return
    now_s = time.monotonic()
    if (now_s - self._last_infer_s) < self._min_period_s:
      return
    frame = decode_ros_image_bgr(msg.encoding, int(msg.width), int(msg.height), int(msg.step), msg.data)
    if frame is None:
      return
    self._last_infer_s = now_s
    chosen = select_best_box(self._detector(frame, self._classes, self._min_conf),
                             int(msg.width), int(msg.height), self._min_conf)
    if chosen is None:
      return
    box, conf = chosen
    self._corner_pub.publish(Int16MultiArray(data=box))
    self._det_pub.publish(String(data=json.dumps(
        {"classes": self._classes, "corner_xy": box, "conf": round(conf, 3)})))

def main() -> None:
  rclpy.init()
  node = YoloWorldNode()
  try:
    rclpy.spin(node)
  except KeyboardInterrupt:
    pass
  finally:
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
  main()
