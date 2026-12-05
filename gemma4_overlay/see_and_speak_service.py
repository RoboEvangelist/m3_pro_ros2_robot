#!/usr/bin/env python3
"""
see_and_speak_service.py — persistent see-and-speak daemon.

Removes the cold-start costs measured in the baseline benchmark:
  - camera open + 10-frame warm-up (~5s)  -> camera opened ONCE at startup
  - Piper voice load (~2s)                 -> voice loaded ONCE at startup

Then each request only pays for: grab-current-frame + Gemma describe +
Piper synth + playback. A tiny HTTP control surface triggers a run.

Start on the Jetson:
  export XDG_RUNTIME_DIR=/run/user/$(id -u)
  export GEMMA_API_URL=http://<local-computer-lan-ip>:8080
  python3 see_and_speak_service.py --port 8770 &

Trigger:
  curl -s 'http://127.0.0.1:8770/seeandspeak?lang=en'
  curl -s 'http://127.0.0.1:8770/seeandspeak?prompt=How+many+adults+do+you+see%3F'
  curl -s 'http://127.0.0.1:8770/seeandspeak?speak=0'      # describe only, timings
  curl -s 'http://127.0.0.1:8770/health'

SECURITY NOTE: this binds to 127.0.0.1 only (loopback) and has NO auth.
Keep it loopback-only; do not expose it on 0.0.0.0 without adding auth.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlparse
from urllib.request import urlopen

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from gemma_client import GemmaClient, GemmaConfig, resolve_cli_base_url  # noqa: E402
from overlay_config import load_gemma_yaml, load_pipeline_yaml  # noqa: E402
from see_and_speak import LANGUAGES  # noqa: E402

_CLIENT_CFG = load_gemma_yaml()["client"]
_PIPE_CFG = load_pipeline_yaml()
_DEFAULT_GEMMA = GemmaConfig.from_env()

GEMMA_URL = _DEFAULT_GEMMA.chat_url
GEMMA_MODEL = _DEFAULT_GEMMA.model
FRAME_PATH = str(_PIPE_CFG["paths"]["service_frame"])
WAV_PATH = str(_PIPE_CFG["paths"]["service_wav"])


def now():
    return time.perf_counter()


class Engine:
    """Holds the resident camera handle and Piper voices."""

    def __init__(self, camera_index, use_cuda, pipe_cfg=None, gemma_url=None, gemma_model=None, default_lang="en"):
        # Lazy imports allow --validate-only and unit tests to run off-robot.
        import cv2
        self.cv2 = cv2
        # ThreadingHTTPServer handles requests concurrently; lock protects camera & WAV I/O.
        self.lock = threading.Lock()
        self.use_cuda = use_cuda
        self.pipe_cfg = pipe_cfg or _PIPE_CFG
        self.languages = self.pipe_cfg["languages"]
        self.default_lang = default_lang
        self.frame_path = str(self.pipe_cfg["paths"]["service_frame"])
        self.wav_path = str(self.pipe_cfg["paths"]["service_wav"])
        self.gemma_url = gemma_url
        self.gemma_model = gemma_model
        self.voices = {}  # lang -> PiperVoice

        cam_cfg = self.pipe_cfg["camera"]
        t0 = now()
        self.cap = cv2.VideoCapture(camera_index)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open camera {camera_index}")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(cam_cfg["width"]))
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(cam_cfg["height"]))
        # One-time warm-up so auto-exposure settles before serving requests.
        for _ in range(int(cam_cfg["warmup_frames"])):
            self.cap.read()
            time.sleep(float(cam_cfg["warmup_delay_s"]))
        self.cam_init_s = now() - t0

        # preload all voices once
        import piper
        t1 = now()
        for lang, cfg in self.languages.items():
            vp = cfg["voice"]
            if os.path.isfile(vp):
                self.voices[lang] = piper.PiperVoice.load(
                    vp, config_path=vp + ".json", use_cuda=use_cuda)
        self.voice_init_s = now() - t1
        print(f"[svc] camera warm in {self.cam_init_s:.2f}s; "
              f"voices {list(self.voices)} loaded in {self.voice_init_s:.2f}s",
              flush=True)

    def grab(self):
        """Grab a fresh frame from the already-open camera (flush buffered frames)."""
        flush_n = int(self.pipe_cfg["camera"]["flush_frames"])
        with self.lock:
            frame = None
            # Drain stale V4L2 ring-buffer frames queued since the previous request.
            for _ in range(flush_n):
                ok, frame = self.cap.read()
                if not ok:
                    frame = None
            if frame is None:
                raise RuntimeError("camera returned no frame")
            self.cv2.imwrite(self.frame_path, frame)
        return self.frame_path

    def synth(self, lang, text):
        voice = self.voices.get(lang)
        if voice is None:
            raise RuntimeError(f"voice for lang '{lang}' not loaded")
        audio_cfg = self.pipe_cfg["audio"]
        with self.lock:
            with wave.open(self.wav_path, "wb") as w:
                w.setnchannels(int(audio_cfg["channels"]))
                w.setsampwidth(int(audio_cfg["sample_width_bytes"]))
                w.setframerate(voice.config.sample_rate)
                voice.synthesize(text, w)
        return self.wav_path


def describe_with_metrics(image_path, prompt, timeout=None, *, base_url=None, model=None):
    eff_timeout = float(_CLIENT_CFG["timeout_s"]) if timeout is None else float(timeout)
    cfg = GemmaConfig(base_url=base_url or GEMMA_URL, model=model or GEMMA_MODEL, timeout_s=eff_timeout)
    return GemmaClient(cfg, transport=urlopen).describe_image(image_path, prompt)


def describe(image_path, prompt, timeout=None):
    return describe_with_metrics(image_path, prompt, timeout=timeout).text


def play(wav_path, players=None):
    for cmd in (players or _PIPE_CFG["audio"]["players"]):
        if shutil.which(cmd):
            subprocess.run([cmd, wav_path], check=False)
            return


ENGINE = None  # set in main


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # quiet default logging
        pass

    def _json(self, code, obj):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if u.path == "/health":
            self._json(200, {"ok": True,
                             "cam_init_s": round(ENGINE.cam_init_s, 2),
                             "voice_init_s": round(ENGINE.voice_init_s, 2),
                             "voices": list(ENGINE.voices)})
            return
        if u.path == "/seeandspeak":
            langs = ENGINE.languages
            lang = q.get("lang", [ENGINE.default_lang])[0]
            custom_prompt = q.get("prompt", [None])[0]
            speak = q.get("speak", ["1"])[0] != "0"
            try:
                if not custom_prompt and lang not in langs:
                    raise ValueError(f"Unsupported lang {lang!r}; choose from {sorted(langs)}")
                prompt = custom_prompt or langs[lang]["prompt"]
                t = {}
                s = now(); frame = ENGINE.grab(); t["grab_s"] = round(now() - s, 3)
                s = now(); res = describe_with_metrics(frame, prompt, base_url=ENGINE.gemma_url, model=ENGINE.gemma_model); t["describe_s"] = round(now() - s, 3)
                if speak:
                    s = now(); wav = ENGINE.synth(lang, res.text); t["synth_s"] = round(now() - s, 3)
                    s = now(); play(wav, players=ENGINE.pipe_cfg["audio"]["players"]); t["play_s"] = round(now() - s, 3)
                t["total_s"] = round(sum(t.values()), 3)
                self._json(200, {"text": res.text, "lang": lang, "trace_id": res.trace_id,
                                 "timings": t, "model_metrics": res.to_metrics()})
            except ValueError as e:
                self._json(400, {"error": f"{type(e).__name__}: {e}"})
            except (HTTPError, URLError, RuntimeError) as e:
                self._json(500, {"error": f"{type(e).__name__}: {e}"})
            return
        self._json(404, {"error": "unknown path"})


def main(argv=None):
    global ENGINE
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="Path to see_and_speak.yaml override")
    ap.add_argument("--gemma-config", default=None, help="Path to gemma.yaml override")
    ap.add_argument("--base-url", default=None, help="Override Gemma server base URL")
    ap.add_argument("--gemma-host", default=None, help="Override Gemma server host/IP")
    ap.add_argument("--gemma-port", type=int, default=None, help="Override Gemma server port")
    ap.add_argument("--model", default=None, help="Override Gemma model alias")
    ap.add_argument("--camera", type=int, default=0, help="UVC camera index at launch")
    ap.add_argument("--default-lang", default="en", help="Default language when ?lang= is omitted")
    ap.add_argument("--host", default="127.0.0.1", help="HTTP bind host (keep loopback-only)")
    ap.add_argument("--port", type=int, default=8770, help="Local HTTP service port")
    ap.add_argument("--use-cuda", action="store_true")
    ap.add_argument("--validate-only", action="store_true",
                    help="verify Gemma endpoint and model readiness, then exit")
    args = ap.parse_args(argv)

    cli_url = resolve_cli_base_url(args.base_url, args.gemma_host, args.gemma_port)
    if args.gemma_config:
        g_cfg = GemmaConfig.from_env(config_path=args.gemma_config, base_url=cli_url)
        eff_url, eff_model = g_cfg.chat_url, args.model or g_cfg.model
    else:
        eff_url, eff_model = cli_url or GEMMA_URL, args.model or GEMMA_MODEL

    if args.validate_only:
        cfg = GemmaConfig(base_url=eff_url, model=eff_model)
        models = GemmaClient(cfg, transport=urlopen).validate_ready()
        print(f"[svc] validated {cfg.base_url} (model={cfg.model}, advertised={models})", flush=True)
        return

    pipe_cfg = load_pipeline_yaml(args.config) if args.config else _PIPE_CFG
    if args.default_lang not in pipe_cfg["languages"]:
        ap.error(f"Unsupported --default-lang {args.default_lang!r}")

    ENGINE = Engine(args.camera, args.use_cuda, pipe_cfg=pipe_cfg, gemma_url=eff_url, gemma_model=eff_model, default_lang=args.default_lang)
    # Bind strictly to loopback (default 127.0.0.1) because the HTTP API has no auth.
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[svc] listening on http://{args.host}:{args.port} "
          f"(endpoints: /seeandspeak, /health)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        ENGINE.cap.release()


if __name__ == "__main__":
    main()
