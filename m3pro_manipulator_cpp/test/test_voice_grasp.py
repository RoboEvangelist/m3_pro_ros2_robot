#!/usr/bin/env python3
"""Offline unit tests for Gemma 4 voice planner, query cleaning, PNG encoding, and safety stop."""
from __future__ import annotations

import importlib.util
import io
import json
import os
import sys
import unittest

os.environ.setdefault("ROS_DOMAIN_ID", "98")
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.parameter import Parameter
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, String

SCRIPTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")


def _load_mod(name: str, path: str):
  spec = importlib.util.spec_from_file_location(name, path)
  assert spec is not None and spec.loader is not None
  mod = importlib.util.module_from_spec(spec)
  sys.modules[name] = mod
  spec.loader.exec_module(mod)
  return mod


VP = _load_mod("m3pro_voice_planner", os.path.join(SCRIPTS_DIR, "m3pro_voice_planner.py"))
VN = _load_mod("m3pro_voice_grasp_node", os.path.join(SCRIPTS_DIR, "m3pro_voice_grasp_node.py"))


class _FakeHttpResp(io.BytesIO):
  def __enter__(self): return self
  def __exit__(self, *_a): return False


class VoicePlannerTest(unittest.TestCase):
  def test_immediate_stop_and_query_cleaning(self) -> None:
    self.assertEqual(VP.check_immediate_stop("Emergency stop now!").intent, "abort")
    self.assertIsNone(VP.check_immediate_stop("Please do not stop picking"))
    self.assertEqual(VP.clean_detector_query("Pick up the green toy in front of you!"), "green toy")
    self.assertEqual(VP.clean_detector_query("grab a yellow cup please"), "yellow cup")

  def test_encode_rgb_png_bytes_header_and_channels(self) -> None:
    bgr = bytes([10, 20, 250] * (8 * 4))
    png = VP.encode_rgb_png_bytes("bgr8", 8, 4, 24, bgr, max_width=4)
    self.assertIsNotNone(png)
    self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
    self.assertIn(b"IHDR", png[:24])
    self.assertIsNone(VP.encode_rgb_png_bytes("mono8", 8, 4, 24, bgr))

  def test_fallback_utterance_parsing(self) -> None:
    fb_pick = VP.fallback_parse_utterance("pick the yellow cup over there")
    self.assertEqual((fb_pick.intent, fb_pick.target_query), ("pick_target", "yellow cup"))
    self.assertEqual(VP.fallback_parse_utterance("pick up all the toys").intent, "pick_all")
    self.assertEqual(VP.fallback_parse_utterance("put down").intent, "place")
    self.assertEqual(VP.fallback_parse_utterance("what color is the sky").intent, "chat")

  def test_gemma_voice_planner_multimodal_and_fallback(self) -> None:
    seen = []
    def fake_ok(req, timeout=30.0):
      seen.append(json.loads(req.data.decode("utf-8")))
      body = {"choices": [{"message": {"content": "```json\n{\"intent\":\"pick_target\",\"target_query\":\"the green block please\",\"spoken_reply\":\"Picking up the green block.\"}\n```"}}]}
      return _FakeHttpResp(json.dumps(body).encode("utf-8"))

    planner = VP.GemmaVoicePlanner(base_url="http://127.0.0.1:8080", transport=fake_ok)
    dec = planner.plan("Pick up the green toy in front of you", image_png_bytes=b"\x89PNGfake")
    self.assertEqual((dec.intent, dec.target_query, dec.used_vision), ("pick_target", "green block", True))
    self.assertIn("image_url", seen[0]["messages"][1]["content"][1])
    self.assertEqual(planner.plan("stop!").intent, "abort")
    self.assertEqual(len(seen), 1)
    bad = VP.GemmaVoicePlanner(transport=lambda *_a, **_kw: (_ for _ in ()).throw(OSError("down")))
    self.assertEqual(bad.plan("pick the yellow cup over there").target_query, "yellow cup")
    self.assertEqual(bad.plan("hello").intent, "chat")


class VoiceGraspNodeRosTest(unittest.TestCase):
  @classmethod
  def setUpClass(cls) -> None: rclpy.init()

  @classmethod
  def tearDownClass(cls) -> None:
    if rclpy.ok(): rclpy.shutdown()

  def _make_harness(self):
    calls = []
    class FakePlanner(VP.IVoicePlanner):
      def plan(self, utt, png=None):
        calls.append((utt, bool(png)))
        if "green" in utt:
          return VP.VoiceDecision("pick_target", "green toy", "Picking the green toy.", bool(png))
        return VP.VoiceDecision("chat", "", "I see a green toy.", bool(png))
    node = VN.VoiceGraspNode(planner=FakePlanner(), parameter_overrides=[Parameter("dry_run", Parameter.Type.BOOL, False)])
    obs = rclpy.create_node("voice_test_obs")
    got = {"prompt": [], "tts": []}
    obs.create_subscription(String, "/grasp_prompt", lambda m: got["prompt"].append(m.data), 10)
    obs.create_subscription(String, "/m3pro/tts_say", lambda m: got["tts"].append(m.data), 10)
    ex = SingleThreadedExecutor(); ex.add_node(node); ex.add_node(obs)
    return node, obs, ex, got, calls

  def _spin_until(self, ex, pred, steps=30) -> None:
    for _ in range(steps):
      ex.spin_once(timeout_sec=0.02)
      if pred(): return

  def test_chat_pick_and_sync_stop(self) -> None:
    node, obs, ex, got, calls = self._make_harness()
    img = Image(); img.width, img.height, img.step, img.encoding = 4, 2, 12, "bgr8"; img.data = bytes(24)
    node._on_image(img); node._on_asr(String(data="what do you see"))
    self._spin_until(ex, lambda: bool(got["tts"]))
    self.assertEqual(got["prompt"], [])
    node._on_asr(String(data="pick up the green toy")); node._on_asr(String(data="error"))
    self._spin_until(ex, lambda: bool(got["prompt"]) and len(got["tts"]) >= 2)
    node._on_asr(String(data="stop now"))
    self._spin_until(ex, lambda: "abort" in got["prompt"], steps=10)
    self.assertEqual(got["prompt"], ["green toy", "abort"])
    self.assertTrue(all(v for _, v in calls))
    ex.shutdown(); obs.destroy_node(); node.destroy_node()

  def test_grasp_outcome_and_wakeup(self) -> None:
    node, obs, ex, got, _ = self._make_harness()
    node._on_asr(String(data="pick up the green toy"))
    self._spin_until(ex, lambda: bool(got["prompt"]))
    node._on_grasp_status(String(data=json.dumps({"trace_id": 1, "outcome": "PICKED", "state": "SUCCEEDED"})))
    self._spin_until(ex, lambda: any("I picked up the green toy." in t for t in got["tts"]), steps=10)
    self.assertTrue(any("I picked up the green toy." in t for t in got["tts"]))
    got["tts"].clear()
    node._on_asr(String(data="pick up the green toy"))
    self._spin_until(ex, lambda: bool(got["tts"]))
    node._on_grasp_status(String(data=json.dumps({"trace_id": 2, "outcome": "SKIPPED", "state": "ABANDONED"})))
    node._on_wakeup(Bool(data=True))
    self._spin_until(ex, lambda: any("could not safely grasp" in t for t in got["tts"]), steps=10)
    self.assertTrue(any("could not safely grasp the green toy" in t for t in got["tts"]))
    ex.shutdown(); obs.destroy_node(); node.destroy_node()


if __name__ == "__main__":
  unittest.main()
