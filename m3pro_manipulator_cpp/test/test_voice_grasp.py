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
ST = _load_mod("m3pro_ssh_transport", os.path.join(SCRIPTS_DIR, "m3pro_ssh_transport.py"))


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


def setUpModule() -> None:
  if not rclpy.ok(): rclpy.init()


def tearDownModule() -> None:
  if rclpy.ok(): rclpy.shutdown()


class VoiceGraspNodeRosTest(unittest.TestCase):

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


class SshCdrTransportTest(unittest.TestCase):
  def test_cdr_codec_resync_and_fragments(self) -> None:
    f1 = ST.pack_cdr_frame("/asr", b"\x00\x01\x02hello")
    f2 = ST.pack_cdr_frame("/m3pro/tts_say", b"world")
    raw = b"log noise before magic" + b"M3PR\x99\x99\xff\xff" + f1 + f2
    dec, got = ST.CdrStreamDecoder(), []
    for i in range(0, len(raw), 3):
      got.extend(dec.feed(raw[i:i + 3]))
    self.assertEqual(got, [("/asr", b"\x00\x01\x02hello"), ("/m3pro/tts_say", b"world")])

  def test_ssh_cdr_bridge_pipe_roundtrip(self) -> None:
    r_fd, w_fd = os.pipe()
    w_stream, r_stream = os.fdopen(w_fd, "wb", buffering=0), os.fdopen(r_fd, "rb")
    n_tx, n_rx = rclpy.create_node("cdr_tx_test"), rclpy.create_node("cdr_rx_test")
    spec = (("/asr", "std_msgs.msg", "String"),)
    tx_b = ST.SshCdrBridge(n_tx, w_stream, None, tx_specs=spec, rx_specs=())
    rx_b = ST.SshCdrBridge(n_rx, None, r_stream, tx_specs=(), rx_specs=(("/asr", "std_msgs.msg", "String", 0.0, False),), rx_period_s=0.005)
    got = []
    n_rx.create_subscription(String, "/asr", lambda m: got.append(m.data), 10)
    pub = n_tx.create_publisher(String, "/asr", 10)
    ex = SingleThreadedExecutor(); ex.add_node(n_tx); ex.add_node(n_rx)
    for _ in range(20):
      ex.spin_once(timeout_sec=0.01)
      if pub.get_subscription_count() >= 1: break
    pub.publish(String(data="pick the green toy"))
    for _ in range(40):
      ex.spin_once(timeout_sec=0.01)
      if got: break
    self.assertEqual(got, ["pick the green toy"])
    tx_b.close(); rx_b.close(); ex.shutdown(); n_tx.destroy_node(); n_rx.destroy_node()

  def test_remote_voice_and_bridge_sources_compile_cleanly(self) -> None:
    import re
    tts_src, bridge_src = ST.build_remote_voice_and_bridge_sources("/tmp/voice.onnx")
    for src in (tts_src, bridge_src):
      compile(src, "<remote_voice_helper>", "exec")
      self.assertNotIn("@", src)
      self.assertIsNone(re.search(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", src))
    self.assertIn("m3pro_piper_tts", tts_src)
    self.assertIn("paplay", tts_src)
    self.assertIn("M3PRO_CDR_OUT_FD", bridge_src)
    self.assertIn("/m3pro/voice_rgb_image", bridge_src)
    self.assertIn("/asr", bridge_src)

  def test_bringup_supervisor_voice_and_cdr_compiles(self) -> None:
    import re
    br = _load_mod("m3pro_robot_bringup", os.path.join(SCRIPTS_DIR, "m3pro_robot_bringup.py"))
    script = br.build_remote_supervisor_script(
        30, True, "/tmp/w.pt", "", "p", "y", enable_voice=True,
        piper_tts_src="print('tts')", cdr_bridge_src="print('cdr')")
    compile(script, "<supervisor_voice_cdr>", "exec")
    for tok in ("except OSError", "M3PRO_CDR_OUT_FD", "largemodel asr", "m3pro_piper_tts"):
      self.assertIn(tok, script)
    self.assertNotIn("@", script)
    self.assertIsNone(re.search(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", script))

  def test_autonomous_launch_enable_voice_and_dedup(self) -> None:
    import yaml
    pkg_dir = os.path.dirname(SCRIPTS_DIR)
    al = _load_mod("m3pro_autonomous_grasp", os.path.join(pkg_dir, "launch", "m3pro_autonomous_grasp.launch.py"))
    acts = al.select_autonomous_nodes(
        pkg_dir, "true", "any", "", "<user>@<host>", True, al.DEFAULT_WEIGHTS, True,
        use_remote_relay=True, enable_voice="true", enable_orchestrator="false",
        use_ssh_cdr_bridge="true", running_nodes=set())
    names = [getattr(a, "_Node__node_name", None) for a in acts if type(a).__name__ == "Node"]
    self.assertIn("m3pro_voice_grasp_node", names)
    flat = lambda x: "".join(getattr(t, "text", str(t)) for t in x) if isinstance(x, tuple) else x
    node_map = {getattr(a, "_Node__node_name", None): {
        flat(k): yaml.safe_load(flat(v)) if isinstance(flat(v), str) else flat(v)
        for e in a._Node__parameters if isinstance(e, dict) for k, v in e.items()}
        for a in acts if type(a).__name__ == "Node"}
    self.assertEqual(node_map["m3pro_voice_grasp_node"].get("image_topic"), "/m3pro/voice_rgb_image")
    for k in ("dry_run", "enable_voice", "use_ssh_cdr_bridge"):
      self.assertIs(node_map["m3pro_robot_bringup"].get(k), True)
    dedup = al.select_autonomous_nodes(
        pkg_dir, False, "any", "", "<user>@<host>", True, al.DEFAULT_WEIGHTS, True,
        use_remote_relay=True, enable_voice=True, running_nodes={"/m3pro_voice_grasp_node"})
    self.assertFalse(any(getattr(a, "_Node__node_name", None) == "m3pro_voice_grasp_node" for a in dedup))


if __name__ == "__main__":
  unittest.main()
