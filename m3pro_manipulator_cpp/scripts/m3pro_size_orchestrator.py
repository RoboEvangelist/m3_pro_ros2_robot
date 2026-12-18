#!/usr/bin/env python3
"""Size-ordered multi-object mission orchestrator using a swappable priority queue."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Optional

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node
from std_msgs.msg import String

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m3pro_size_scheduler import SceneCatalog, SceneObject3D, SchedulerFactory, SizeMetricFactory

_DEFAULTS = {
    "auto_start": True, "survey_only": False, "scheduler_type": "priority_queue",
    "size_metric": "bbox_volume", "min_height_m": 0.010, "max_objects": 4,
    "max_graspable_width_m": 0.060, "merge_radius_m": 0.065, "exclusion_radius_m": 0.075,
    "min_confirm_hits": 2, "survey_min_frames": 3, "survey_duration_sec": 1.2,
    "resurvey_duration_sec": 0.8, "pick_timeout_sec": 35.0, "place_timeout_sec": 18.0,
    "max_retries_per_object": 1, "return_to_origin": True, "return_kp_lin": 0.9,
    "return_kp_yaw": 1.4, "return_max_v_mps": 0.08, "return_max_w_rps": 0.35,
    "return_xy_tol_m": 0.025, "return_yaw_tol_rad": 0.06, "return_timeout_sec": 8.0,
    "tick_period_sec": 0.10, "ema_alpha": 0.45,
    "place_slots_flat_m": [0.145, 0.165, 0.032, 0.105, 0.190, 0.032, 0.180, 0.130, 0.032, 0.210, -0.075, 0.028],
    "scene_clusters_topic": "/m3pro/scene_clusters", "grasp_status_topic": "/m3pro/grasp_status",
    "prompt_topic": "/grasp_prompt", "odom_topic": "/odom",
    "cmd_vel_topic": "/cmd_vel", "orchestrator_status_topic": "/m3pro/orchestrator_status",
}
_TERMINAL_STATES = frozenset({"", "IDLE", "SUCCEEDED", "ABANDONED", "FAILED"})
_QUAT_TWO, _SURVEY_GRACE_MUL, _XYZ_STRIDE = 2.0, 2.0, 3


def _parse_json(raw: str) -> Optional[dict]:
  try:
    return json.loads(raw)
  except ValueError:
    return None


class SizeOrchestratorNode(Node):
  """Coordinates scene survey, biggest-first scheduling, pick/place, and origin return."""

  def __init__(self, *, parameter_overrides=None) -> None:
    super().__init__("m3pro_size_orchestrator", parameter_overrides=parameter_overrides or [])
    self._cfg = {k: self.declare_parameter(k, v).value for k, v in _DEFAULTS.items()}
    flat = [float(x) for x in self._cfg["place_slots_flat_m"]]
    self._slots = [(flat[i], flat[i + 1], flat[i + 2]) for i in range(0, len(flat) - 2, _XYZ_STRIDE)]
    self._metric = SizeMetricFactory.create(str(self._cfg["size_metric"]), float(self._cfg["min_height_m"]))
    self._scheduler = SchedulerFactory.create(str(self._cfg["scheduler_type"]))
    self._catalog = self._new_catalog()
    self._pose, self._origin = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
    self._has_odom, self._origin_latched = False, False
    self._phase, self._phase_t0, self._survey_frames = "WAIT_START", time.monotonic(), 0
    self._picked_count, self._skipped_count, self._last_trace_id, self._wait_min_trace = 0, 0, 0, 0
    self._last_state, self._last_status = "IDLE", {}
    self._active_obj: Optional[SceneObject3D] = None
    self._retries: dict[int, int] = {}
    self._history: list[dict] = []
    self._prompt_pub = self.create_publisher(String, str(self._cfg["prompt_topic"]), 10)
    self._cmd_pub = self.create_publisher(Twist, str(self._cfg["cmd_vel_topic"]), 10)
    self._status_pub = self.create_publisher(String, str(self._cfg["orchestrator_status_topic"]), 10)
    for msg_t, topic_key, cb in (
        (String, "scene_clusters_topic", self._on_clusters), (String, "grasp_status_topic", self._on_grasp_status),
        (String, "prompt_topic", self._on_prompt), (Odometry, "odom_topic", self._on_odom)):
      self.create_subscription(msg_t, str(self._cfg[topic_key]), cb, 10)
    self._timer = self.create_timer(float(self._cfg["tick_period_sec"]), self._on_tick)
    if bool(self._cfg["auto_start"]):
      self._start_mission()

  def _new_catalog(self) -> SceneCatalog:
    return SceneCatalog(float(self._cfg["merge_radius_m"]), float(self._cfg["ema_alpha"]),
                        int(self._cfg["min_confirm_hits"]))

  def _start_mission(self) -> None:
    self._catalog = self._new_catalog()
    self._scheduler = SchedulerFactory.create(str(self._cfg["scheduler_type"]))
    self._origin, self._origin_latched = self._pose, self._has_odom
    self._picked_count, self._skipped_count, self._survey_frames = 0, 0, 0
    self._active_obj, self._retries, self._history = None, {}, []
    self._phase, self._phase_t0 = "SURVEY", time.monotonic()
    self._prompt_pub.publish(String(data="survey"))

  def _on_odom(self, msg: Odometry) -> None:
    p, q = msg.pose.pose.position, msg.pose.pose.orientation
    yaw = math.atan2(_QUAT_TWO * (q.w * q.z + q.x * q.y), 1.0 - _QUAT_TWO * (q.y * q.y + q.z * q.z))
    self._pose, self._has_odom = (float(p.x), float(p.y), yaw), True
    if not self._origin_latched:
      self._origin, self._origin_latched = self._pose, True

  def _on_prompt(self, msg: String) -> None:
    txt = msg.data.strip().lower()
    if txt == "survey" or txt.startswith(("pick_xy:", "place_xy:")):
      return
    if "abort" in txt or "stop" in txt:
      if self._phase == "RETURN_SURVEY":
        self._cmd_pub.publish(Twist())
      self._active_obj, self._phase = None, "ABORTED"
    elif ("orchestrate" in txt or txt == "start") and self._phase in ("WAIT_START", "COMPLETED", "ABORTED"):
      self._start_mission()

  def _on_clusters(self, msg: String) -> None:
    data = _parse_json(msg.data) if self._phase in ("SURVEY", "RESURVEY") else None
    if data is None:
      return
    self._catalog.ingest_clusters(list(data.get("clusters", [])), self._pose)
    self._scheduler.rebuild(self._catalog.confirmed_pending(), self._metric, (self._pose[0], self._pose[1]))
    self._survey_frames += 1

  def _on_grasp_status(self, msg: String) -> None:
    st = _parse_json(msg.data)
    if st is None:
      return
    self._last_status = st
    self._last_trace_id = max(self._last_trace_id, int(st.get("trace_id", 0)))
    self._last_state = str(st.get("state", self._last_state))

  def _tick_survey(self, now: float) -> None:
    dur = float(self._cfg["survey_duration_sec"] if self._phase == "SURVEY" else self._cfg["resurvey_duration_sec"])
    elapsed = now - self._phase_t0
    if (elapsed >= dur and self._survey_frames >= int(self._cfg["survey_min_frames"])) or elapsed >= _SURVEY_GRACE_MUL * dur:
      self._scheduler.rebuild(self._catalog.confirmed_pending(), self._metric, (self._pose[0], self._pose[1]))
      self._phase = "COMPLETED"

  def _on_tick(self) -> None:
    if self._phase in ("SURVEY", "RESURVEY"):
      self._tick_survey(time.monotonic())
    aid = self._active_obj.obj_id if self._active_obj else 0
    queue = [q for q in self._scheduler.ordered_pending() if q["id"] != aid]
    payload = {"phase": self._phase, "scheduler": self._scheduler.name, "size_metric": self._metric.name,
               "detected_count": self._catalog.total_known_count(), "remaining_count": len(queue),
               "picked_count": self._picked_count, "skipped_count": self._skipped_count,
               "active_target": aid, "queue": queue, "history": self._history}
    self._status_pub.publish(String(data=json.dumps(payload)))


def main(args=None) -> int:
  rclpy.init(args=args)
  node = SizeOrchestratorNode()
  try:
    rclpy.spin(node)
  except KeyboardInterrupt:
    pass
  finally:
    node.destroy_node()
    if rclpy.ok():
      rclpy.shutdown()
  return 0


if __name__ == "__main__" and os.environ.get("M3PRO_SKIP_MAIN") != "1":
  raise SystemExit(main())
