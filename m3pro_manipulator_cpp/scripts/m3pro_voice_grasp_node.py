#!/usr/bin/env python3
"""ROS 2 coordinator bridging /asr + camera -> Gemma 4 -> /grasp_prompt + Piper TTS."""
from __future__ import annotations

import json
import os
import queue
import sys
import threading
import time
from typing import Optional

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, String

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
from m3pro_voice_planner import (
    GemmaVoicePlanner, IVoicePlanner, VoiceDecision, check_immediate_stop, encode_rgb_png_bytes,
)


class VoiceGraspNode(Node):
  """Routes voice utterances through Gemma 4 multimodal intent to /grasp_prompt and TTS."""

  def __init__(self, *, planner: Optional[IVoicePlanner] = None, parameter_overrides=None) -> None:
    super().__init__("m3pro_voice_grasp_node", parameter_overrides=parameter_overrides or [])
    p = lambda n, d: self.declare_parameter(n, d).value
    self._dry_run = bool(p("dry_run", True))
    self._attach_vision = bool(p("attach_vision", True))
    self._announce_outcome = bool(p("announce_grasp_outcome", True))
    base_url = str(p("gemma_base_url", "")).strip() or os.environ.get("GEMMA_API_URL", "http://127.0.0.1:8080")
    model = str(p("gemma_model", "local-gemma")).strip() or "local-gemma"
    timeout_s = max(1.0, float(p("gemma_timeout_sec", 30.0)))
    self._planner = planner or GemmaVoicePlanner(base_url=base_url, model=model, timeout_sec=timeout_s)

    self._img_lock, self._cv = threading.Lock(), threading.Condition()
    self._latest_img, self._pending_task = None, None
    self._voice_epoch, self._stop_worker = 0, False
    self._result_q: queue.SimpleQueue = queue.SimpleQueue()
    self._latest_trace_id, self._baseline_trace_id = 0, 0
    self._awaiting_outcome, self._active_target = False, ""

    self._prompt_pub = self.create_publisher(String, str(p("prompt_topic", "/grasp_prompt")), 10)
    self._tts_pub = self.create_publisher(String, str(p("tts_topic", "/m3pro/tts_say")), 10)
    self._status_pub = self.create_publisher(String, str(p("voice_status_topic", "/m3pro/voice_status")), 10)
    self.create_subscription(String, str(p("asr_topic", "/asr")), self._on_asr, 10)
    self.create_subscription(Bool, str(p("wakeup_topic", "/wakeup")), self._on_wakeup, 10)
    self.create_subscription(Image, str(p("image_topic", "/camera/color/image_raw")), self._on_image, qos_profile_sensor_data)
    self.create_subscription(String, str(p("grasp_status_topic", "/m3pro/grasp_status")), self._on_grasp_status, 10)
    self._timer = self.create_timer(0.05, self._drain_results)
    self._worker = threading.Thread(target=self._worker_loop, daemon=True)
    self._worker.start()

  def _on_image(self, msg: Image) -> None:
    with self._img_lock:
      self._latest_img = (msg.encoding, int(msg.width), int(msg.height), int(msg.step), bytes(msg.data))

  def _on_wakeup(self, msg: Bool) -> None:
    if msg.data:
      with self._cv:
        self._voice_epoch += 1
        self._pending_task = None

  def _snapshot_png(self) -> Optional[bytes]:
    if not self._attach_vision:
      return None
    with self._img_lock:
      img = self._latest_img
    return encode_rgb_png_bytes(*img) if img is not None else None

  def _on_asr(self, msg: String) -> None:
    text = msg.data.strip()
    if not text or text.lower() == "error":
      return
    stop = check_immediate_stop(text)
    if stop is not None:
      with self._cv:
        self._voice_epoch += 1
        self._pending_task = None
      self._dispatch_decision(text, stop)
      return
    png = self._snapshot_png()
    with self._cv:
      self._voice_epoch += 1
      self._pending_task = (self._voice_epoch, text, png)
      self._cv.notify()

  def _worker_loop(self) -> None:
    while True:
      with self._cv:
        while self._pending_task is None and not self._stop_worker:
          self._cv.wait(timeout=0.5)
        if self._stop_worker:
          return
        epoch, text, png = self._pending_task
        self._pending_task = None
      decision = self._planner.plan(text, png)
      with self._cv:
        if epoch == self._voice_epoch:
          self._result_q.put((text, decision))

  def _drain_results(self) -> None:
    while not self._result_q.empty():
      text, decision = self._result_q.get_nowait()
      self._dispatch_decision(text, decision)

  def _dispatch_decision(self, utterance: str, d: VoiceDecision) -> None:
    """Publish /grasp_prompt (when actuating), Piper TTS reply, and structured status JSON."""
    actionable = d.intent in ("pick_target", "pick_all", "place")
    if d.intent in ("pick_target", "pick_all"):
      self._active_target = d.target_query if d.intent == "pick_target" else "all objects"
      self._awaiting_outcome = (not self._dry_run)
      self._baseline_trace_id = self._latest_trace_id
    elif d.intent in ("place", "abort"):
      self._awaiting_outcome = False
    prompt_map = {"pick_target": d.target_query, "pick_all": "orchestrate", "place": "put down", "abort": "abort"}
    if d.intent in prompt_map:
      self._prompt_pub.publish(String(data=prompt_map[d.intent]))
    reply = d.spoken_reply
    if reply and self._dry_run and actionable:
      reply = f"{reply} Dry run mode is enabled, so I will plan without moving."
    if reply:
      self._tts_pub.publish(String(data=reply))
    status = {"utterance": utterance, "intent": d.intent, "target_query": d.target_query, "dry_run": self._dry_run,
              "used_vision": d.used_vision, "latency_ms": round(d.latency_ms, 1),
              "status": f"[Dry run] {d.intent}" if (self._dry_run and actionable) else d.intent, "ts": round(time.time(), 2)}
    self._status_pub.publish(String(data=json.dumps(status)))

  def _on_grasp_status(self, msg: String) -> None:
    try:
      data = json.loads(msg.data)
    except ValueError:
      return
    tid = int(data.get("trace_id", 0))
    self._latest_trace_id = max(self._latest_trace_id, tid)
    if not (self._announce_outcome and self._awaiting_outcome and tid > self._baseline_trace_id):
      return
    outcome, state = str(data.get("outcome", "")), str(data.get("state", ""))
    if outcome not in ("PICKED", "SKIPPED", "FAULT_HOLD") or state not in ("SUCCEEDED", "ABANDONED", "FAILED"):
      return
    self._awaiting_outcome = False
    target = self._active_target or "object"
    text = f"I picked up the {target}." if outcome == "PICKED" else f"I could not safely grasp the {target}, so I left it in place."
    self._tts_pub.publish(String(data=text))

  def destroy_node(self) -> bool:
    with self._cv:
      self._stop_worker = True
      self._cv.notify_all()
    if self._worker.is_alive():
      self._worker.join(timeout=1.0)
    return super().destroy_node()


def main() -> None:
  rclpy.init()
  node = VoiceGraspNode()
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
