"""Unit tests for shared GemmaConfig validation, GemmaClient, and tracing events."""
import contextlib, io, json, os, sys, tempfile, unittest
from pathlib import Path
from unittest import mock
from urllib.error import HTTPError, URLError

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import helpers  # noqa: E402
import gemma_client  # noqa: E402
import overlay_config  # noqa: E402
from gemma_client import GemmaClient, GemmaConfig, resolve_cli_base_url  # noqa: E402
from overlay_config import load_gemma_yaml, load_pipeline_yaml, resolve_server_settings  # noqa: E402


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
            GemmaConfig(health_path=""),
        ]
        for cfg in bad_cases:
            with self.subTest(cfg=cfg):
                with self.assertRaises(ValueError):
                    cfg.validate()

    def test_resolve_cli_base_url_variants(self):
        self.assertIsNone(resolve_cli_base_url())
        self.assertEqual(resolve_cli_base_url("http://127.0.0.9:7000"), "http://127.0.0.9:7000")
        self.assertEqual(resolve_cli_base_url(host="127.0.0.2"), "http://127.0.0.2:8080")
        self.assertEqual(resolve_cli_base_url(port=9090), "http://127.0.0.1:9090")
        self.assertEqual(resolve_cli_base_url(host="127.0.0.2", port=9090), "http://127.0.0.2:9090")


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

    def test_error_paths_webp_wait_and_cli_main(self):
        # WEBP header detection and extension fallback when bytes lack magic prefix.
        wt = helpers.RecordingTransport((200, {"choices": [{"message": {"content": "webp"}}]}), (200, {"choices": [{"message": {"content": "ext"}}]}))
        wc = GemmaClient(transport=wt)
        with tempfile.NamedTemporaryFile(suffix=".bin") as f1, tempfile.NamedTemporaryFile(suffix=".webp") as f2:
            f1.write(b"RIFF\x00\x00\x00\x00WEBPvp8"); f1.flush()
            f2.write(b"nonmagic-bytes"); f2.flush()
            self.assertEqual(wc.describe_image(f1.name, "q").text, "webp")
            self.assertEqual(wc.describe_image(f2.name, "q").text, "ext")
        self.assertTrue(wt.calls[0][2]["messages"][0]["content"][0]["image_url"]["url"].startswith("data:image/webp;base64,"))
        self.assertTrue(wt.calls[1][2]["messages"][0]["content"][0]["image_url"]["url"].startswith("data:image/webp;base64,"))

        # HTTPError, URLError, and malformed responses in list_models/chat/is_healthy.
        http_err = HTTPError("http://127.0.0.1:8080", 502, "Bad Gateway", {}, io.BytesIO(b"upstream down"))
        ec = GemmaClient(transport=helpers.RecordingTransport(http_err, URLError("down"), (200, {"not_data": []})))
        with self.assertRaisesRegex(RuntimeError, "HTTP 502: upstream down"):
            ec.list_models()
        with self.assertRaisesRegex(RuntimeError, "Gemma unreachable"):
            ec.list_models()
        with self.assertRaisesRegex(RuntimeError, "missing 'data' list"):
            ec.list_models()

        ev = []
        hc = GemmaClient(transport=helpers.RecordingTransport(
            HTTPError("http://127.0.0.1:8080", 500, "Err", {}, io.BytesIO(b"boom")),
            URLError("down"),
            (503, {"status": "loading"}),
            (200, {"status": "ok"}),
        ), on_event=ev.append)
        with self.assertRaisesRegex(RuntimeError, "HTTP 500: boom"):
            hc.chat([{"role": "user", "content": "hi"}])
        self.assertFalse(hc.is_healthy())
        self.assertGreaterEqual(hc.wait_until_ready(timeout_s=1.0, poll_interval_s=0.001), 0.0)
        with self.assertRaises(ValueError):
            hc.chat([])
        with self.assertRaisesRegex(RuntimeError, "early abort"):
            hc.wait_until_ready(timeout_s=1.0, poll_interval_s=0.001, abort_check=lambda: "early abort")
        tc = GemmaClient(transport=helpers.RecordingTransport((503, None), (503, None), (503, None)))
        with self.assertRaisesRegex(RuntimeError, "Timed out"):
            tc.wait_until_ready(timeout_s=0.005, poll_interval_s=0.002)

        # gemma_client.main() CLI returns 0 on valid models and 1 on failure.
        buf_ok, buf_fail = io.StringIO(), io.StringIO()
        ok_t = helpers.RecordingTransport((200, {"status": "ok"}), (200, {"data": [{"id": "m1"}]}))
        with contextlib.redirect_stdout(buf_ok):
            rc_ok = gemma_client.main(["--validate", "--host", "127.0.0.1", "--port", "8088", "--model", "m1"], transport=ok_t)
        self.assertEqual(rc_ok, 0)
        self.assertTrue(json.loads(buf_ok.getvalue())["ok"])
        with contextlib.redirect_stdout(buf_fail):
            rc_fail = gemma_client.main(["--validate"], transport=helpers.RecordingTransport(URLError("offline")))
        self.assertEqual(rc_fail, 1)
        self.assertFalse(json.loads(buf_fail.getvalue())["ok"])


class OverlayConfigTests(unittest.TestCase):
    def test_default_yaml_configs_load_and_validate(self):
        raw_gemma = load_gemma_yaml(environ={})
        self.assertNotIn("bind_host", raw_gemma["server"])
        self.assertNotIn("port", raw_gemma["server"])
        self.assertNotIn("base_url", raw_gemma["client"])

        srv = resolve_server_settings(environ={})
        self.assertEqual(srv["alias"], "local-gemma")
        self.assertEqual(srv["bind_host"], "0.0.0.0")
        self.assertEqual(srv["port"], 8080)

        pipe = load_pipeline_yaml(environ={})
        self.assertNotIn("service", pipe)
        self.assertNotIn("default_language", pipe)
        self.assertNotIn("index", pipe["camera"])
        self.assertIn("en", pipe["languages"])

    def test_custom_yaml_overrides_and_validation_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            gemma_yml = Path(tmp) / "gemma.yaml"
            gemma_yml.write_text(
                "server:\n  binary: llama-server\n  hf_model: org/m:Q8_0\n  alias: custom-a\n"
                "  context_length: 4096\n  n_gpu_layers: 12\n  reasoning: auto\n  allowed_reasoning: [on, off, auto]\n"
                "client:\n  model: custom-a\n"
                "  timeout_s: 30\n  health_timeout_s: 1\n  models_timeout_s: 2\n"
                "  startup_timeout_s: 10\n  poll_interval_s: 0.2\n  temperature: 0.1\n  max_tokens: 64\n"
                "  endpoints:\n    health: /health\n    models: /v1/models\n    chat: /v1/chat/completions\n",
                encoding="utf-8",
            )
            cfg = GemmaConfig.from_env(environ={}, config_path=gemma_yml, base_url="http://127.0.0.1:9091").validate()
            self.assertEqual(cfg.base_url, "http://127.0.0.1:9091")
            self.assertEqual(cfg.model, "custom-a")
            self.assertEqual(cfg.max_tokens, 64)
            srv = resolve_server_settings(config_path=gemma_yml, environ={}, bind_host="127.0.0.1", port=9091)
            self.assertEqual((srv["bind_host"], srv["port"]), ("127.0.0.1", 9091))

            pipe_yml = Path(tmp) / "pipe.yaml"
            pipe_yml.write_text(
                "camera:\n  width: 320\n  height: 240\n  warmup_frames: 1\n  warmup_delay_s: 0.0\n  flush_frames: 1\n"
                "paths:\n  oneshot_frame: /tmp/a.png\n  oneshot_wav: /tmp/a.wav\n"
                "  service_frame: /tmp/b.png\n  service_wav: /tmp/b.wav\n"
                "audio:\n  channels: 1\n  sample_width_bytes: 2\n  players: [aplay]\n"
                "languages:\n  fr:\n    voice: /tmp/fr.onnx\n    prompt: Bonjour\n",
                encoding="utf-8",
            )
            self.assertEqual(load_pipeline_yaml(config_path=pipe_yml)["camera"]["width"], 320)

            for bad_port in (0, 70000):
                with self.assertRaises(ValueError):
                    resolve_server_settings(config_path=gemma_yml, environ={}, port=bad_port)
            bad_yml = Path(tmp) / "bad.yaml"
            bad_yml.write_text("server:\n  context_length: 0\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                resolve_server_settings(config_path=bad_yml, environ={})
            with self.assertRaises(ValueError):
                resolve_server_settings(config_path=gemma_yml, environ={"GEMMA_REASONING": "bogus"})

            bad_pipe = Path(tmp) / "bad_pipe.yaml"
            bad_pipe.write_text(pipe_yml.read_text(encoding="utf-8").replace("prompt: Bonjour", "prompt: ''"), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_pipeline_yaml(config_path=bad_pipe)
            with self.assertRaises(FileNotFoundError):
                load_pipeline_yaml(config_path=Path(tmp) / "missing.yaml")

            # Bool/non-int port, empty allowed_reasoning, empty audio.players, and non-dict YAML root.
            for bad_port in (True, "abc"):
                with self.assertRaises(ValueError):
                    resolve_server_settings(config_path=gemma_yml, environ={}, port=bad_port)
            no_reason = Path(tmp) / "no_reason.yaml"
            no_reason.write_text(gemma_yml.read_text(encoding="utf-8").replace("[on, off, auto]", "[]"), encoding="utf-8")
            with self.assertRaises(ValueError):
                resolve_server_settings(config_path=no_reason, environ={})
            no_players = Path(tmp) / "no_players.yaml"
            no_players.write_text(pipe_yml.read_text(encoding="utf-8").replace("[aplay]", "[]"), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_pipeline_yaml(config_path=no_players)
            list_yml = Path(tmp) / "list.yaml"
            list_yml.write_text("- item\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_gemma_yaml(config_path=list_yml)

            # overlay_config.main() CLI paths: validate, --print-server-lines, missing bin, missing file.
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(overlay_config.main([]), 0)
            out2 = io.StringIO()
            with mock.patch.dict(os.environ, {"GEMMA_SERVER_BIN": sys.executable}), contextlib.redirect_stdout(out2):
                self.assertEqual(overlay_config.main(["--print-server-lines", "--host", "127.0.0.1", "--port", "9001"]), 0)
            self.assertEqual(out2.getvalue().splitlines()[3:5], ["127.0.0.1", "9001"])
            with mock.patch.dict(os.environ, {"GEMMA_SERVER_BIN": "/nonexistent/bin"}), contextlib.redirect_stderr(err):
                self.assertEqual(overlay_config.main(["--print-server-lines"]), 2)
            self.assertIn("[start-gemma] ERROR:", err.getvalue())
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(overlay_config.main(["--config", str(Path(tmp) / "missing.yaml")]), 2)

    def test_resolve_llama_cpp_directory_and_home_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "custom_llama"
            cmake_bin = root / "build" / "bin" / "llama-server"
            cmake_bin.parent.mkdir(parents=True)
            cmake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            cmake_bin.chmod(0o755)
            self.assertEqual(overlay_config.resolve_llama_server_binary("llama-server", llama_cpp_dir=root, environ={}), str(cmake_bin))
            self.assertEqual(overlay_config.resolve_llama_server_binary("llama-server", environ={"LLAMA_CPP_DIR": str(root), "PATH": "/nonexistent"}), str(cmake_bin))
            self.assertEqual(overlay_config.resolve_llama_server_binary("~/custom_llama", environ={"HOME": tmp, "PATH": "/nonexistent"}), str(cmake_bin))

            legacy_root = Path(tmp) / "llama.cpp"
            (legacy_root / "build" / "bin").mkdir(parents=True)
            legacy_bin = legacy_root / "llama-server"
            legacy_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            legacy_bin.chmod(0o755)
            self.assertEqual(overlay_config.resolve_llama_server_binary("llama-server", environ={"HOME": tmp, "PATH": "/nonexistent"}), str(legacy_bin))

            empty_dir = Path(tmp) / "empty"
            empty_dir.mkdir()
            for bad_kw in ({"llama_cpp_dir": empty_dir}, {"environ": {"LLAMA_CPP_DIR": "~/missing", "HOME": tmp}}):
                with self.assertRaises(ValueError):
                    overlay_config.resolve_llama_server_binary("llama-server", **bad_kw)
            with self.assertRaises(ValueError):
                overlay_config.resolve_llama_server_binary(str(empty_dir), environ={})
