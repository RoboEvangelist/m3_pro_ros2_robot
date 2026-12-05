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

from gemma_client import GemmaClient, GemmaConfig  # noqa: E402
from see_and_speak import LANGUAGES  # noqa: E402

GEMMA_URL = os.environ.get("GEMMA_API_URL", "http://127.0.0.1:8080") + "/v1/chat/completions"
GEMMA_MODEL = os.environ.get("GEMMA_MODEL", "local-gemma")
FRAME_PATH = "/tmp/svc_frame.png"
WAV_PATH = "/tmp/svc_out.wav"


def now():
    return time.perf_counter()


class Engine:
    """Holds the resident camera handle and Piper voices."""

    def __init__(self, camera_index, use_cuda):
        import cv2
        self.cv2 = cv2
        self.lock = threading.Lock()
        self.use_cuda = use_cuda
        self.voices = {}  # lang -> PiperVoice

        t0 = now()
        self.cap = cv2.VideoCapture(camera_index)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open camera {camera_index}")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        # one-time warm-up so auto-exposure settles
        for _ in range(10):
            self.cap.read()
            time.sleep(0.05)
        self.cam_init_s = now() - t0

        # preload all voices once
        import piper
        t1 = now()
        for lang, cfg in LANGUAGES.items():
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
        with self.lock:
            frame = None
            for _ in range(3):  # flush stale buffered frames
                ok, frame = self.cap.read()
                if not ok:
                    frame = None
            if frame is None:
                raise RuntimeError("camera returned no frame")
            self.cv2.imwrite(FRAME_PATH, frame)
        return FRAME_PATH

    def synth(self, lang, text):
        voice = self.voices.get(lang)
        if voice is None:
            raise RuntimeError(f"voice for lang '{lang}' not loaded")
        with self.lock:
            with wave.open(WAV_PATH, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(voice.config.sample_rate)
                voice.synthesize(text, w)
        return WAV_PATH


def describe_with_metrics(image_path, prompt, timeout=180):
    cfg = GemmaConfig(base_url=GEMMA_URL, model=GEMMA_MODEL, timeout_s=timeout)
    return GemmaClient(cfg, transport=urlopen).describe_image(image_path, prompt)


def describe(image_path, prompt, timeout=180):
    return describe_with_metrics(image_path, prompt, timeout=timeout).text


def play(wav_path):
    if subprocess.run(["which", "paplay"], capture_output=True).returncode == 0:
        subprocess.run(["paplay", wav_path], check=False)
    else:
        subprocess.run(["aplay", wav_path], check=False)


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
            lang = q.get("lang", ["en"])[0]
            custom_prompt = q.get("prompt", [None])[0]
            speak = q.get("speak", ["1"])[0] != "0"
            try:
                if not custom_prompt and lang not in LANGUAGES:
                    raise ValueError(f"Unsupported lang {lang!r}; choose from {sorted(LANGUAGES)}")
                prompt = custom_prompt or LANGUAGES[lang]["prompt"]
                t = {}
                s = now(); ENGINE.grab(); t["grab_s"] = round(now() - s, 3)
                s = now(); res = describe_with_metrics(FRAME_PATH, prompt); t["describe_s"] = round(now() - s, 3)
                if speak:
                    s = now(); ENGINE.synth(lang, res.text); t["synth_s"] = round(now() - s, 3)
                    s = now(); play(WAV_PATH); t["play_s"] = round(now() - s, 3)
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
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--use-cuda", action="store_true")
    ap.add_argument("--validate-only", action="store_true",
                    help="verify Gemma endpoint and model readiness, then exit")
    args = ap.parse_args(argv)

    if args.validate_only:
        cfg = GemmaConfig(base_url=GEMMA_URL, model=GEMMA_MODEL)
        models = GemmaClient(cfg, transport=urlopen).validate_ready()
        print(f"[svc] validated {cfg.base_url} (model={cfg.model}, advertised={models})", flush=True)
        return

    ENGINE = Engine(args.camera, args.use_cuda)
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"[svc] listening on http://127.0.0.1:{args.port} "
          f"(endpoints: /seeandspeak, /health)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        ENGINE.cap.release()


if __name__ == "__main__":
    main()
