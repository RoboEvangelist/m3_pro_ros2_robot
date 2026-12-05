"""Offline unit tests and opt-in live server smoke test for gemma4_overlay."""
import base64
import io
import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import time
import unittest
import zlib
from pathlib import Path
from unittest import mock
from urllib.error import URLError
from urllib.request import urlopen

OVERLAY_DIR = Path(__file__).resolve().parents[1]
START_SCRIPT = OVERLAY_DIR / "start-gemma.sh"
if str(OVERLAY_DIR) not in sys.path:
    sys.path.insert(0, str(OVERLAY_DIR))

import see_and_speak  # noqa: E402


def _make_png(w=320, h=240):
    rows = []
    for y in range(h):
        row = bytearray([0])
        in_y = h // 4 <= y < (3 * h) // 4
        for x in range(w):
            rgb = (235, 20, 20) if (in_y and w // 4 <= x < (3 * w) // 4) else (0, 60, 220)
            row.extend(rgb)
        rows.append(bytes(row))

    def chunk(tag, data):
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)

    ihdr = struct.pack("!IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(b"".join(rows), 6)) + chunk(b"IEND", b"")


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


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


class DescribeFrameTests(unittest.TestCase):
    def test_describe_frame_sends_multimodal_payload(self):
        with tempfile.NamedTemporaryFile(suffix=".png") as img:
            img.write(_make_png(8, 8))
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


@unittest.skipUnless(os.environ.get("RUN_GEMMA_SMOKE") == "1", "Set RUN_GEMMA_SMOKE=1 for live server smoke test")
class LiveGemmaServerSmokeTests(unittest.TestCase):
    def test_offline_multimodal_vision_roundtrip(self):
        port = _free_port()
        env = dict(os.environ, GEMMA_BIND_HOST="127.0.0.1", GEMMA_PORT=str(port))
        with tempfile.TemporaryFile(mode="w+") as log_f:
            proc = subprocess.Popen([str(START_SCRIPT), "--offline"], env=env, stdout=log_f, stderr=subprocess.STDOUT)

            def _stop():
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()

            try:
                for _ in range(60):
                    if proc.poll() is not None:
                        log_f.seek(0)
                        self.fail(f"llama-server exited early ({proc.returncode}):\n{log_f.read()}")
                    try:
                        with urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                            if r.status == 200:
                                break
                    except Exception:
                        time.sleep(1)
                else:
                    log_f.seek(0)
                    self.fail(f"Timed out waiting for llama-server /health:\n{log_f.read()}")

                with urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5) as r:
                    models = [m["id"] for m in json.loads(r.read().decode("utf-8")).get("data", [])]
                self.assertIn("local-gemma", models)

                with tempfile.NamedTemporaryFile(suffix=".png") as img:
                    img.write(_make_png(320, 240))
                    img.flush()
                    with mock.patch.object(see_and_speak, "GEMMA_URL", f"http://127.0.0.1:{port}/v1/chat/completions"):
                        reply = see_and_speak.describe_frame(img.name, "What colors and shape do you see? Reply in one short sentence.")
                self.assertIn("red", reply.lower())
                self.assertIn("blue", reply.lower())
            finally:
                _stop()
