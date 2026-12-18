"""Offline unit tests and opt-in live server smoke test for gemma4_overlay."""
import base64
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from urllib.error import URLError

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import helpers  # noqa: E402
from helpers import OVERLAY_DIR, START_SCRIPT  # noqa: E402
import see_and_speak  # noqa: E402
import see_and_speak_service  # noqa: E402


class StartGemmaScriptTests(unittest.TestCase):
    def _run_with_stub(self, extra_env=None, cli_args=()):
        with tempfile.TemporaryDirectory() as tmp:
            stub = Path(tmp) / "fake_llama_server.py"
            stub.write_text("#!/usr/bin/env python3\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n", encoding="utf-8")
            stub.chmod(0o755)
            env = {k: v for k, v in os.environ.items() if not k.startswith("GEMMA_")}
            env["GEMMA_SERVER_BIN"] = str(stub)
            if extra_env:
                env.update(extra_env)
            proc = subprocess.run([str(START_SCRIPT), *cli_args], env=env, capture_output=True, text=True, check=True)
            return json.loads(proc.stdout.strip())

    def test_default_flags(self):
        argv = self._run_with_stub()
        self.assertEqual(argv, [
            "-hf", "ggml-org/gemma-4-12B-it-GGUF:Q4_0",
            "--alias", "local-gemma",
            "--host", "0.0.0.0",
            "--port", "8080",
            "-c", "32768",
            "--n-gpu-layers", "-1",
            "--reasoning", "off",
        ])

    def test_env_overrides(self):
        argv = self._run_with_stub({
            "GEMMA_HF_MODEL": "org/custom:Q8_0",
            "GEMMA_ALIAS": "custom-gemma",
            "GEMMA_BIND_HOST": "127.0.0.1",
            "GEMMA_PORT": "9090",
            "GEMMA_CTX": "8192",
            "GEMMA_NGL": "20",
            "GEMMA_REASONING": "on",
        })
        self.assertEqual(argv, [
            "-hf", "org/custom:Q8_0",
            "--alias", "custom-gemma",
            "--host", "127.0.0.1",
            "--port", "9090",
            "-c", "8192",
            "--n-gpu-layers", "20",
            "--reasoning", "on",
        ])

    def test_extra_cli_args_forwarded(self):
        argv = self._run_with_stub(cli_args=("--offline", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0"))
        self.assertEqual(argv[-7:], ["--offline", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0"])

    def test_startup_log_and_validation_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            stub = Path(tmp) / "fake_llama_server.py"
            stub.write_text("#!/usr/bin/env python3\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n", encoding="utf-8")
            stub.chmod(0o755)
            base_env = {k: v for k, v in os.environ.items() if not k.startswith("GEMMA_")}
            ok = subprocess.run([str(START_SCRIPT)], env={**base_env, "GEMMA_SERVER_BIN": str(stub)}, capture_output=True, text=True, check=True)
            self.assertIn("[start-gemma] ", ok.stderr)
            self.assertIn("bind=0.0.0.0:8080", ok.stderr)
            self.assertIsInstance(json.loads(ok.stdout), list)

            for bad in [{"GEMMA_PORT": "abc"}, {"GEMMA_CTX": "0"}, {"GEMMA_REASONING": "invalid"}, {"GEMMA_SERVER_BIN": "/nonexistent/llama-server"}]:
                env = {**base_env, "GEMMA_SERVER_BIN": str(stub), **bad}
                with self.subTest(bad=bad):
                    proc = subprocess.run([str(START_SCRIPT)], env=env, capture_output=True, text=True)
                    self.assertEqual(proc.returncode, 2)
                    self.assertIn("ERROR:", proc.stderr)

    def test_custom_yaml_config_and_env_precedence(self):
        with tempfile.TemporaryDirectory() as tmp:
            stub = Path(tmp) / "fake_llama_server.py"
            stub.write_text("#!/usr/bin/env python3\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n", encoding="utf-8")
            stub.chmod(0o755)
            yml = Path(tmp) / "custom_gemma.yaml"
            yml.write_text(
                f"server:\n  binary: {stub}\n  hf_model: org/yaml:Q4_0\n  alias: yaml-gemma\n"
                "  context_length: 2048\n  n_gpu_layers: 10\n  reasoning: auto\n  allowed_reasoning: [on, off, auto]\n"
                "client:\n  model: yaml-gemma\n"
                "  endpoints:\n    health: /health\n    models: /v1/models\n    chat: /v1/chat/completions\n",
                encoding="utf-8",
            )
            base_env = {k: v for k, v in os.environ.items() if not k.startswith("GEMMA_")}
            from_yaml = subprocess.run([str(START_SCRIPT), "--config", str(yml)], env=base_env, capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(from_yaml.stdout), ["-hf", "org/yaml:Q4_0", "--alias", "yaml-gemma", "--host", "0.0.0.0", "--port", "8080", "-c", "2048", "--n-gpu-layers", "10", "--reasoning", "auto"])
            env_wins = subprocess.run([str(START_SCRIPT), "--config", str(yml)], env={**base_env, "GEMMA_BIND_HOST": "127.0.0.1", "GEMMA_PORT": "9292"}, capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(env_wins.stdout)[4:8], ["--host", "127.0.0.1", "--port", "9292"])
            cli_wins = subprocess.run([str(START_SCRIPT), "--config", str(yml), "--host", "127.0.0.1", "--port", "9393", "--offline"], env={**base_env, "GEMMA_BIND_HOST": "0.0.0.0", "GEMMA_PORT": "9292"}, capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(cli_wins.stdout)[4:8], ["--host", "127.0.0.1", "--port", "9393"])
            self.assertEqual(json.loads(cli_wins.stdout)[-1], "--offline")

    def test_cli_missing_values_and_double_dash_passthrough(self):
        with tempfile.TemporaryDirectory() as tmp:
            stub = Path(tmp) / "fake_llama_server.py"
            stub.write_text("#!/usr/bin/env python3\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n", encoding="utf-8")
            stub.chmod(0o755)
            env = {k: v for k, v in os.environ.items() if not k.startswith("GEMMA_")}
            env["GEMMA_SERVER_BIN"] = str(stub)
            for bad_args in (["--config"], ["--host", ""], ["--port"], ["--llama-cpp-dir"]):
                proc = subprocess.run([str(START_SCRIPT), *bad_args], env=env, capture_output=True, text=True)
                self.assertEqual(proc.returncode, 2)
                self.assertIn("ERROR:", proc.stderr)
            passthru = subprocess.run([str(START_SCRIPT), "--", "--offline", "--port", "9999"], env=env, capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(passthru.stdout)[-3:], ["--offline", "--port", "9999"])

    def test_llama_cpp_dir_flag_and_home_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            bin_path = Path(tmp) / "llama.cpp" / "build" / "bin" / "llama-server"
            bin_path.parent.mkdir(parents=True)
            bin_path.write_text("#!/usr/bin/env python3\nimport json, os, sys\nprint(json.dumps({'ld': os.environ.get('LD_LIBRARY_PATH', ''), 'argv': sys.argv[1:]}))\n", encoding="utf-8")
            bin_path.chmod(0o755)
            base_env = {"PATH": "/usr/bin:/bin", "HOME": tmp}
            via_flag = subprocess.run([str(START_SCRIPT), "--llama-cpp-dir", str(Path(tmp) / "llama.cpp")], env=base_env, capture_output=True, text=True, check=True)
            payload_flag = json.loads(via_flag.stdout)
            self.assertEqual(payload_flag["ld"].split(":")[0], str(bin_path.parent))
            self.assertEqual(payload_flag["argv"][:2], ["-hf", "ggml-org/gemma-4-12B-it-GGUF:Q4_0"])
            via_home = subprocess.run([str(START_SCRIPT)], env=base_env, capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(via_home.stdout)["ld"].split(":")[0], str(bin_path.parent))


class DescribeFrameTests(unittest.TestCase):
    def test_describe_frame_sends_multimodal_payload(self):
        with tempfile.NamedTemporaryFile(suffix=".png") as img:
            img.write(helpers.make_solid_rect_png(8, 8))
            img.flush()
            captured = {}

            def fake_urlopen(req, timeout=0):
                captured["body"] = json.loads(req.data.decode("utf-8"))
                captured["timeout"] = timeout
                resp = io.BytesIO(json.dumps({"choices": [{"message": {"content": "  A green cube.  "}}]}).encode("utf-8"))
                resp.__enter__ = lambda s: s
                resp.__exit__ = lambda s, *a: False
                return resp

            with mock.patch.object(see_and_speak, "urlopen", side_effect=fake_urlopen):
                reply = see_and_speak.describe_frame(img.name, "What do you see?", timeout=42)

            self.assertEqual(reply, "A green cube.")
            self.assertEqual(captured["timeout"], 42)
            self.assertEqual(captured["body"]["model"], see_and_speak.GEMMA_MODEL)
            content = captured["body"]["messages"][0]["content"]
            self.assertTrue(content[0]["image_url"]["url"].startswith("data:image/png;base64,"))
            raw_b64 = content[0]["image_url"]["url"].split(",", 1)[1]
            self.assertEqual(base64.b64decode(raw_b64)[:8], b"\x89PNG\r\n\x1a\n")
            self.assertEqual(content[1], {"type": "text", "text": "What do you see?"})

    def test_describe_frame_raises_on_url_error(self):
        with tempfile.NamedTemporaryFile(suffix=".png") as img:
            img.write(b"fake")
            img.flush()
            with mock.patch.object(see_and_speak, "urlopen", side_effect=URLError("refused")):
                with self.assertRaises(RuntimeError) as ctx:
                    see_and_speak.describe_frame(img.name, "hi")
            self.assertIn("Gemma unreachable", str(ctx.exception))


class SeeAndSpeakReuseTests(unittest.TestCase):
    def test_validate_only_and_service_shared_metrics(self):
        self.assertIs(see_and_speak_service.LANGUAGES, see_and_speak.LANGUAGES)
        val_t = helpers.RecordingTransport((200, {"status": "ok"}), (200, {"data": [{"id": "local-gemma"}]}))
        with mock.patch.object(see_and_speak, "urlopen", side_effect=val_t):
            see_and_speak.main(["--validate-only"])
        self.assertEqual(len(val_t.calls), 2)

        cli_t = helpers.RecordingTransport((200, {"status": "ok"}), (200, {"data": [{"id": "cli-model"}]}))
        with mock.patch.object(see_and_speak, "urlopen", side_effect=cli_t):
            see_and_speak.main(["--validate-only", "--base-url", "http://127.0.0.1:9999", "--model", "cli-model"])
        self.assertEqual(cli_t.calls[0][0], "http://127.0.0.1:9999/health")

        svc_t = helpers.RecordingTransport((200, {
            "choices": [{"message": {"content": " Blue mat. "}}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 3},
            "timings": {"predicted_per_second": 51.0},
        }))
        with tempfile.NamedTemporaryFile(suffix=".png") as img:
            img.write(helpers.make_solid_rect_png(8, 8))
            img.flush()
            with mock.patch.object(see_and_speak_service, "urlopen", side_effect=svc_t):
                res = see_and_speak_service.describe_with_metrics(img.name, "What do you see?")
        self.assertEqual(res.text, "Blue mat.")
        self.assertTrue(res.trace_id)
        self.assertEqual(res.to_metrics()["predicted_per_second"], 51.0)


@unittest.skipUnless(os.environ.get("RUN_GEMMA_SMOKE") == "1", "Set RUN_GEMMA_SMOKE=1 for live server smoke test")
class LiveGemmaServerSmokeTests(unittest.TestCase):
    def test_offline_multimodal_vision_roundtrip(self):
        events = []
        with helpers.running_gemma_server(on_event=events.append) as (client, _log):
            self.assertIn("local-gemma", client.validate_ready())
            res = client.describe_image_bytes(
                helpers.make_solid_rect_png(),
                "What colors and shape do you see? Reply in one short sentence.",
            )
            self.assertIn("red", res.text.lower())
            self.assertIn("blue", res.text.lower())
            self.assertGreater(res.predicted_per_second, 0.0)
            self.assertIn("chat_ok", [e["event"] for e in events])

            cli_env = dict(os.environ, GEMMA_API_URL=client.config.base_url)
            proc = subprocess.run(
                [sys.executable, str(OVERLAY_DIR / "gemma_client.py"), "--validate"],
                env=cli_env, capture_output=True, text=True, check=True,
            )
            self.assertTrue(json.loads(proc.stdout)["ok"])
