#!/usr/bin/env python3
"""Offline unit tests for Gemma 4 voice planner, query cleaning, PNG encoding, and safety stop."""
from __future__ import annotations

import importlib.util
import io
import json
import os
import sys
import unittest

SCRIPTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")


def _load_mod(name: str, path: str):
  spec = importlib.util.spec_from_file_location(name, path)
  assert spec is not None and spec.loader is not None
  mod = importlib.util.module_from_spec(spec)
  sys.modules[name] = mod
  spec.loader.exec_module(mod)
  return mod


VP = _load_mod("m3pro_voice_planner", os.path.join(SCRIPTS_DIR, "m3pro_voice_planner.py"))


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


if __name__ == "__main__":
  unittest.main()
