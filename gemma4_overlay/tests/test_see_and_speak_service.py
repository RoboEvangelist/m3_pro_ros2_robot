"""Offline unit tests for see_and_speak_service.py Engine, HTTP handler, and CLI."""
import json, sys, tempfile, threading, unittest, wave
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import helpers  # noqa: E402
import see_and_speak_service as svc  # noqa: E402


def _fake_cv2(*, opened=True, fail_after=None):
    caps = []

    class _Cap:
        def __init__(self, idx):
            self.idx, self.reads, self.released = idx, 0, False
            caps.append(self)
        def isOpened(self): return opened
        def set(self, _k, _v): pass
        def read(self):
            self.reads += 1
            if fail_after is not None and self.reads > fail_after:
                return False, None
            return True, object()
        def release(self): self.released = True

    def _imwrite(path, _frame):
        Path(path).write_bytes(helpers.make_solid_rect_png(4, 4))
        return True

    return SimpleNamespace(CAP_PROP_FRAME_WIDTH=3, CAP_PROP_FRAME_HEIGHT=4, VideoCapture=_Cap, imwrite=_imwrite), caps


def _fake_piper():
    class _Voice:
        config = SimpleNamespace(sample_rate=16000)
        def synthesize(self, _text, wav_file): wav_file.writeframes(b"\x00\x00" * 8)

    return SimpleNamespace(PiperVoice=SimpleNamespace(load=lambda *a, **kw: _Voice()))


def _pipe_cfg(tmp_dir, voice_path):
    return {
        "camera": {"width": 320, "height": 240, "warmup_frames": 1, "warmup_delay_s": 0.0, "flush_frames": 2},
        "paths": {"oneshot_frame": f"{tmp_dir}/o.png", "oneshot_wav": f"{tmp_dir}/o.wav",
                  "service_frame": f"{tmp_dir}/svc.png", "service_wav": f"{tmp_dir}/svc.wav"},
        "audio": {"channels": 1, "sample_width_bytes": 2, "players": ["paplay", "aplay"]},
        "languages": {"en": {"voice": str(voice_path), "prompt": "Describe scene."}},
    }


def _http_get_json(port, path):
    try:
        with urlopen(f"http://127.0.0.1:{port}{path}", timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


class EngineAndHelpersTests(unittest.TestCase):
    def test_engine_init_grab_synth_describe_and_play(self):
        with tempfile.TemporaryDirectory() as tmp:
            voice = Path(tmp) / "en.onnx"
            voice.write_bytes(b"onnx")
            cfg = _pipe_cfg(tmp, voice)
            cv2_ok, caps = _fake_cv2()
            with mock.patch.dict(sys.modules, {"cv2": cv2_ok, "piper": _fake_piper()}):
                eng = svc.Engine(0, False, pipe_cfg=cfg)
                self.assertIn("en", eng.voices)
                self.assertEqual(eng.grab(), cfg["paths"]["service_frame"])
                wav_path = eng.synth("en", "A cup")
                with wave.open(wav_path, "rb") as wf:
                    self.assertEqual((wf.getnchannels(), wf.getsampwidth(), wf.getframerate()), (1, 2, 16000))
                with self.assertRaisesRegex(RuntimeError, "not loaded"):
                    eng.synth("zz", "hi")

                cv2_ok.VideoCapture = _fake_cv2(opened=False)[0].VideoCapture
                with self.assertRaisesRegex(RuntimeError, "cannot open camera"):
                    svc.Engine(3, False, pipe_cfg=cfg)
            self.assertEqual(caps[0].reads, 3)

            cv2_fail, _ = _fake_cv2(fail_after=1)
            with mock.patch.dict(sys.modules, {"cv2": cv2_fail, "piper": _fake_piper()}):
                eng2 = svc.Engine(0, False, pipe_cfg=cfg)
                with self.assertRaisesRegex(RuntimeError, "no frame"):
                    eng2.grab()

            t = helpers.RecordingTransport((200, {"choices": [{"message": {"content": " Text. "}}]}))
            with mock.patch.object(svc, "urlopen", side_effect=t):
                self.assertEqual(svc.describe(cfg["paths"]["service_frame"], "See?"), "Text.")

            with mock.patch("shutil.which", side_effect=lambda c: "/usr/bin/aplay" if c == "aplay" else None), \
                 mock.patch("subprocess.run") as mock_run:
                svc.play("/tmp/a.wav", players=["paplay", "aplay"])
            mock_run.assert_called_once_with(["aplay", "/tmp/a.wav"], check=False)
            with mock.patch("shutil.which", return_value=None), mock.patch("subprocess.run") as mock_none:
                svc.play("/tmp/a.wav", players=["paplay"])
            mock_none.assert_not_called()


class ServiceHttpEndpointsTests(unittest.TestCase):
    def test_http_health_seeandspeak_errors_and_404(self):
        with tempfile.TemporaryDirectory() as tmp:
            voice = Path(tmp) / "en.onnx"
            voice.write_bytes(b"onnx")
            cfg = _pipe_cfg(tmp, voice)
            cv2_ok, _ = _fake_cv2()
            with mock.patch.dict(sys.modules, {"cv2": cv2_ok, "piper": _fake_piper()}):
                eng = svc.Engine(0, False, pipe_cfg=cfg, gemma_url="http://127.0.0.1:8080/v1/chat/completions", gemma_model="local-gemma")

            srv = ThreadingHTTPServer(("127.0.0.1", 0), svc.Handler)
            port = srv.server_address[1]
            thread = threading.Thread(target=srv.serve_forever, daemon=True)
            prev_eng = svc.ENGINE
            svc.ENGINE = eng
            self.addCleanup(setattr, svc, "ENGINE", prev_eng)
            self.addCleanup(lambda: (srv.shutdown(), srv.server_close(), thread.join(timeout=2)))
            thread.start()

            st, body = _http_get_json(port, "/health")
            self.assertEqual((st, body["ok"], body["voices"]), (200, True, ["en"]))

            t = helpers.RecordingTransport(
                (200, {"choices": [{"message": {"content": " Desk. "}}], "timings": {"predicted_per_second": 44.0}}),
                (200, {"choices": [{"message": {"content": " Quiet. "}}]}),
                URLError("offline"),
            )
            with mock.patch.object(svc, "urlopen", side_effect=t), \
                 mock.patch("shutil.which", return_value="/usr/bin/paplay"), \
                 mock.patch("subprocess.run"):
                st1, b1 = _http_get_json(port, "/seeandspeak?lang=en")
                self.assertEqual((st1, b1["text"], b1["lang"]), (200, "Desk.", "en"))
                self.assertIn("synth_s", b1["timings"])
                self.assertEqual(b1["model_metrics"]["predicted_per_second"], 44.0)

                st2, b2 = _http_get_json(port, "/seeandspeak?speak=0&prompt=Hello")
                self.assertEqual((st2, b2["text"]), (200, "Quiet."))
                self.assertNotIn("synth_s", b2["timings"])

                st400, _ = _http_get_json(port, "/seeandspeak?lang=zz")
                self.assertEqual(st400, 400)

                st500, b500 = _http_get_json(port, "/seeandspeak?speak=0")
                self.assertEqual(st500, 500)
                self.assertIn("Gemma unreachable", b500["error"])

                st404, _ = _http_get_json(port, "/unknown")
                self.assertEqual(st404, 404)


class ServiceMainTests(unittest.TestCase):
    def test_main_validate_invalid_lang_and_serve_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            gemma_yml = Path(tmp) / "gemma.yaml"
            gemma_yml.write_text(
                "server:\n  binary: llama-server\n  hf_model: m\n  alias: svc-m\n  context_length: 1024\n  n_gpu_layers: -1\n  reasoning: off\n  allowed_reasoning: [off]\n"
                "client:\n  model: svc-m\n  timeout_s: 10\n  health_timeout_s: 1\n  models_timeout_s: 1\n  startup_timeout_s: 5\n  poll_interval_s: 0.1\n  temperature: 0.2\n  max_tokens: 50\n"
                "  endpoints:\n    health: /health\n    models: /v1/models\n    chat: /v1/chat/completions\n",
                encoding="utf-8",
            )
            t = helpers.RecordingTransport((200, {"status": "ok"}), (200, {"data": [{"id": "svc-m"}]}))
            with mock.patch.object(svc, "urlopen", side_effect=t):
                svc.main(["--validate-only", "--gemma-config", str(gemma_yml), "--gemma-host", "127.0.0.1", "--gemma-port", "8089"])
            self.assertEqual(t.calls[0][0], "http://127.0.0.1:8089/health")

        with self.assertRaises(SystemExit) as ctx:
            svc.main(["--default-lang", "zz"])
        self.assertEqual(ctx.exception.code, 2)

        cv2_ok, caps = _fake_cv2()
        fake_srv = mock.MagicMock()
        fake_srv.serve_forever.side_effect = KeyboardInterrupt()
        prev_eng = svc.ENGINE
        try:
            with mock.patch.dict(sys.modules, {"cv2": cv2_ok, "piper": _fake_piper()}), \
                 mock.patch.object(svc, "ThreadingHTTPServer", return_value=fake_srv) as mock_srv:
                svc.main(["--host", "127.0.0.1", "--port", "0", "--camera", "0"])
            mock_srv.assert_called_once_with(("127.0.0.1", 0), svc.Handler)
            self.assertTrue(caps[0].released)
        finally:
            svc.ENGINE = prev_eng
