"""Offline unit tests for see_and_speak.py capture, describe, TTS, playback, and CLI."""
import sys, tempfile, unittest, wave
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import helpers  # noqa: E402
import see_and_speak  # noqa: E402


class _FakeFrame:
    shape = (480, 640, 3)


def _make_fake_cv2(*, opened=True, read_ok=True, write_ok=True):
    caps = []

    class _Cap:
        def __init__(self, idx):
            self.idx, self.props, self.reads, self.released = idx, {}, 0, False
            caps.append(self)
        def isOpened(self): return opened
        def set(self, k, v): self.props[k] = v
        def read(self):
            self.reads += 1
            return (True, _FakeFrame()) if read_ok else (False, None)
        def release(self): self.released = True

    writes = []
    mod = SimpleNamespace(
        CAP_PROP_FRAME_WIDTH=3, CAP_PROP_FRAME_HEIGHT=4,
        VideoCapture=_Cap,
        imwrite=lambda path, frame: (writes.append(path) or True) if write_ok else False,
    )
    return mod, caps, writes


def _make_fake_piper():
    loaded = []

    class _Voice:
        config = SimpleNamespace(sample_rate=22050)
        def synthesize(self, text, wav_file):
            loaded.append(text)
            wav_file.writeframes(b"\x00\x00" * 16)

    mod = SimpleNamespace(PiperVoice=SimpleNamespace(load=lambda vp, config_path, use_cuda: _Voice()))
    return mod, loaded


class CaptureFrameTests(unittest.TestCase):
    def test_capture_frame_happy_path_and_errors(self):
        cv2_ok, caps, writes = _make_fake_cv2()
        with mock.patch.dict(sys.modules, {"cv2": cv2_ok}), tempfile.NamedTemporaryFile(suffix=".png") as tmp:
            out = see_and_speak.capture_frame(2, tmp.name, cam_cfg={"width": 640, "height": 480, "warmup_frames": 2, "warmup_delay_s": 0.0})
            self.assertEqual(out, tmp.name)
        self.assertEqual((caps[0].idx, caps[0].reads, caps[0].released), (2, 2, True))
        self.assertEqual(caps[0].props, {3: 640, 4: 480})
        self.assertEqual(writes, [tmp.name])

        cv2_closed, _, _ = _make_fake_cv2(opened=False)
        with mock.patch.dict(sys.modules, {"cv2": cv2_closed}), self.assertRaisesRegex(RuntimeError, "Could not open"):
            see_and_speak.capture_frame(9, "/tmp/unused.png")

        cv2_bad_read, caps_r, _ = _make_fake_cv2(read_ok=False)
        with mock.patch.dict(sys.modules, {"cv2": cv2_bad_read}), self.assertRaisesRegex(RuntimeError, "returned no frame"):
            see_and_speak.capture_frame(0, "/tmp/unused.png", cam_cfg={"width": 640, "height": 480, "warmup_frames": 1, "warmup_delay_s": 0.0})
        self.assertTrue(caps_r[0].released)

        cv2_bad_write, caps_w, _ = _make_fake_cv2(write_ok=False)
        with mock.patch.dict(sys.modules, {"cv2": cv2_bad_write}), self.assertRaisesRegex(RuntimeError, "Failed to write"):
            see_and_speak.capture_frame(0, "/tmp/unused.png", cam_cfg={"width": 640, "height": 480, "warmup_frames": 1, "warmup_delay_s": 0.0})
        self.assertTrue(caps_w[0].released)


class SynthesizeAndPlayTests(unittest.TestCase):
    def test_synthesize_and_play_fallback(self):
        fake_piper, texts = _make_fake_piper()
        with mock.patch.dict(sys.modules, {"piper": fake_piper}), tempfile.NamedTemporaryFile(suffix=".wav") as wav:
            out = see_and_speak.synthesize("Hello robot", wav.name, "/tmp/v.onnx")
            self.assertEqual(out, wav.name)
            with wave.open(wav.name, "rb") as wf:
                self.assertEqual((wf.getnchannels(), wf.getsampwidth(), wf.getframerate()), (1, 2, 22050))
        self.assertEqual(texts, ["Hello robot"])

        with mock.patch("shutil.which", side_effect=lambda c: "/usr/bin/aplay" if c == "aplay" else None), \
             mock.patch("subprocess.run") as mock_run:
            see_and_speak.play("/tmp/out.wav", players=["paplay", "aplay"])
        mock_run.assert_called_once_with(["aplay", "/tmp/out.wav"], check=True)

        with mock.patch("shutil.which", return_value=None), self.assertRaisesRegex(RuntimeError, "No audio player"):
            see_and_speak.play("/tmp/out.wav", players=["paplay", "aplay"])


class SeeAndSpeakCliTests(unittest.TestCase):
    def test_cli_validate_only_nospeak_and_full_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            gemma_yml = Path(tmp) / "gemma.yaml"
            gemma_yml.write_text(
                "server:\n  binary: llama-server\n  hf_model: m\n  alias: custom-m\n  context_length: 1024\n  n_gpu_layers: -1\n  reasoning: off\n  allowed_reasoning: [off]\n"
                "client:\n  model: custom-m\n  timeout_s: 10\n  health_timeout_s: 1\n  models_timeout_s: 1\n  startup_timeout_s: 5\n  poll_interval_s: 0.1\n  temperature: 0.2\n  max_tokens: 50\n"
                "  endpoints:\n    health: /health\n    models: /v1/models\n    chat: /v1/chat/completions\n",
                encoding="utf-8",
            )
            val_t = helpers.RecordingTransport((200, {"status": "ok"}), (200, {"data": [{"id": "custom-m"}]}))
            with mock.patch.object(see_and_speak, "urlopen", side_effect=val_t):
                see_and_speak.main(["--validate-only", "--gemma-config", str(gemma_yml), "--host", "127.0.0.1", "--port", "9099"])
            self.assertEqual(val_t.calls[0][0], "http://127.0.0.1:9099/health")

            with self.assertRaises(SystemExit) as ctx:
                see_and_speak.main(["--lang", "zz"])
            self.assertEqual(ctx.exception.code, 2)

            frame_p, wav_p = Path(tmp) / "frame.png", Path(tmp) / "out.wav"
            pipe_yml = Path(tmp) / "pipe.yaml"
            pipe_yml.write_text(
                f"camera:\n  width: 320\n  height: 240\n  warmup_frames: 1\n  warmup_delay_s: 0.0\n  flush_frames: 1\n"
                f"paths:\n  oneshot_frame: {frame_p}\n  oneshot_wav: {wav_p}\n  service_frame: {frame_p}\n  service_wav: {wav_p}\n"
                f"audio:\n  channels: 1\n  sample_width_bytes: 2\n  players: [paplay]\n"
                f"languages:\n  en:\n    voice: /tmp/en.onnx\n    prompt: EN\n  es:\n    voice: /tmp/es.onnx\n    prompt: ES\n",
                encoding="utf-8",
            )
            cv2_ok, caps, _ = _make_fake_cv2()
            fake_piper, texts = _make_fake_piper()
            t = helpers.RecordingTransport(
                (200, {"choices": [{"message": {"content": "Hola"}}], "timings": {"predicted_per_second": 42.0}}),
                (200, {"choices": [{"message": {"content": "Full run"}}]}),
            )
            def fake_imwrite(path, _frame):
                Path(path).write_bytes(helpers.make_solid_rect_png(4, 4))
                return True
            cv2_ok.imwrite = fake_imwrite
            with mock.patch.dict(sys.modules, {"cv2": cv2_ok, "piper": fake_piper}), \
                 mock.patch.object(see_and_speak, "urlopen", side_effect=t), \
                 mock.patch("shutil.which", return_value="/usr/bin/paplay"), \
                 mock.patch("subprocess.run") as mock_play:
                see_and_speak.main(["--config", str(pipe_yml), "--no-speak", "--camera", "2", "--lang", "es"])
                self.assertEqual(caps[0].idx, 2)
                self.assertEqual(texts, [])
                mock_play.assert_not_called()

                see_and_speak.main(["--config", str(pipe_yml), "--prompt", "Custom?"])
                self.assertEqual(texts, ["Full run"])
                mock_play.assert_called_once_with(["paplay", str(wav_p)], check=True)
