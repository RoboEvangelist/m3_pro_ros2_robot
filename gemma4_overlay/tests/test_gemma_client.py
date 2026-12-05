"""Unit tests for shared GemmaConfig validation, GemmaClient, and tracing events."""
import sys, tempfile, unittest
from pathlib import Path
from urllib.error import URLError

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import helpers  # noqa: E402
from gemma_client import GemmaClient, GemmaConfig  # noqa: E402


class GemmaConfigTests(unittest.TestCase):
    def test_from_env_normalizes_chat_url(self):
        cfg = GemmaConfig.from_env({"GEMMA_API_URL": " http://127.0.0.1:9090/v1/chat/completions/ ", "GEMMA_MODEL": " custom "}).validate()
        self.assertEqual(cfg.base_url, "http://127.0.0.1:9090")
        self.assertEqual(cfg.model, "custom")
        self.assertEqual(cfg.health_url, "http://127.0.0.1:9090/health")
        self.assertEqual(cfg.models_url, "http://127.0.0.1:9090/v1/models")
        self.assertEqual(cfg.chat_url, "http://127.0.0.1:9090/v1/chat/completions")

    def test_validate_rejects_invalid_fields(self):
        bad_cases = [
            GemmaConfig(base_url="ftp://127.0.0.1:8080"),
            GemmaConfig(base_url="http://"),
            GemmaConfig(model="   "),
            GemmaConfig(timeout_s=0),
            GemmaConfig(max_tokens=0),
            GemmaConfig(temperature=-0.1),
            GemmaConfig(temperature=2.5),
        ]
        for cfg in bad_cases:
            with self.subTest(cfg=cfg):
                with self.assertRaises(ValueError):
                    cfg.validate()


class GemmaClientTests(unittest.TestCase):
    def test_validate_ready_happy_path_and_failures(self):
        ok_t = helpers.RecordingTransport((200, {"status": "ok"}), (200, {"data": [{"id": "local-gemma"}]}))
        self.assertEqual(GemmaClient(transport=ok_t).validate_ready(), ["local-gemma"])
        self.assertEqual([c[:2] for c in ok_t.calls], [("http://127.0.0.1:8080/health", "GET"), ("http://127.0.0.1:8080/v1/models", "GET")])

        unhealthy_t = helpers.RecordingTransport((503, {"status": "loading"}))
        with self.assertRaises(RuntimeError) as ctx:
            GemmaClient(transport=unhealthy_t).validate_ready()
        self.assertIn("unhealthy", str(ctx.exception))

        missing_model_t = helpers.RecordingTransport((200, {"status": "ok"}), (200, {"data": [{"id": "other-model"}]}))
        with self.assertRaises(RuntimeError) as ctx2:
            GemmaClient(transport=missing_model_t).validate_ready()
        self.assertIn("local-gemma", str(ctx2.exception))

    def test_describe_image_validation_and_mime_detection(self):
        client = GemmaClient(transport=helpers.RecordingTransport())
        with self.assertRaises(FileNotFoundError):
            client.describe_image("/nonexistent/frame.png", "describe")
        with self.assertRaises(ValueError):
            client.describe_image_bytes(b"", "describe")
        with self.assertRaises(ValueError):
            client.describe_image_bytes(b"img", "   ")

        bad_resp_client = GemmaClient(transport=helpers.RecordingTransport((200, {"choices": []}), (200, {"choices": [{"message": {"content": "  "}}]})))
        for _ in range(2):
            with self.assertRaises(RuntimeError):
                bad_resp_client.describe_image_bytes(helpers.make_solid_rect_png(4, 4), "describe")

        jpeg_t = helpers.RecordingTransport((200, {"choices": [{"message": {"content": "A table."}}]}))
        with tempfile.NamedTemporaryFile(suffix=".bin") as tmp:
            tmp.write(b"\xff\xd8\xff\xe0fakejpeg")
            tmp.flush()
            res = GemmaClient(transport=jpeg_t).describe_image(tmp.name, "What?")
        self.assertEqual(res.text, "A table.")
        url = jpeg_t.calls[0][2]["messages"][0]["content"][0]["image_url"]["url"]
        self.assertTrue(url.startswith("data:image/jpeg;base64,"))

    def test_observability_events_and_url_error_trace(self):
        events = []
        payload = {"choices": [{"message": {"content": " Red box. "}}],
                   "usage": {"prompt_tokens": 90, "completion_tokens": 7},
                   "timings": {"prompt_per_second": 310.5, "predicted_per_second": 48.2}}
        client = GemmaClient(transport=helpers.RecordingTransport((200, payload), URLError("refused")), on_event=events.append)
        res = client.describe_image_bytes(helpers.make_solid_rect_png(8, 8), "See?")
        self.assertEqual(res.text, "Red box.")
        self.assertEqual([e["event"] for e in events], ["chat_start", "chat_ok"])
        self.assertEqual(events[0]["trace_id"], events[1]["trace_id"])
        self.assertEqual(events[1]["prompt_tokens"], 90)
        self.assertEqual(events[1]["completion_tokens"], 7)
        self.assertEqual(events[1]["prompt_per_second"], 310.5)
        self.assertEqual(events[1]["predicted_per_second"], 48.2)
        self.assertGreaterEqual(events[1]["elapsed_s"], 0.0)

        with self.assertRaises(RuntimeError) as ctx:
            client.chat([{"role": "user", "content": "hi"}], trace_id="errtrace1")
        self.assertIn("Gemma unreachable", str(ctx.exception))
        self.assertEqual(events[-1]["event"], "chat_error")
        self.assertEqual(events[-1]["trace_id"], "errtrace1")
