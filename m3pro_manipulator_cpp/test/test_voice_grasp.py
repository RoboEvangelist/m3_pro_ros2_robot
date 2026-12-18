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


if __name__ == "__main__":
  unittest.main()
