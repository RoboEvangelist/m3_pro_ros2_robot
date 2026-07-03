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
import base64
import json
import os
import threading
import time
import wave
import subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

GEMMA_URL = os.environ.get("GEMMA_API_URL", "http://127.0.0.1:8080") + "/v1/chat/completions"
GEMMA_MODEL = os.environ.get("GEMMA_MODEL", "local-gemma")
FRAME_PATH = "/tmp/svc_frame.png"
WAV_PATH = "/tmp/svc_out.wav"

LANGUAGES = {
    "en": {
        "voice": "/home/jetson/MODELS/tts/en_gb/en_GB-cori-high.onnx",
        "prompt": ("You are a robot's eyes. Look at what you see and describe it in "
                   "2-3 short, natural spoken sentences. Be concrete about objects, "
                   "people, and the setting. Reply ONLY in English. Do not mention "
                   "that it is an image or a photo."),
    },
    "es": {
        "voice": "/home/jetson/MODELS/tts/es/es_ES-davefx-medium.onnx",
        "prompt": ("Eres los ojos de un robot. Describe lo que ves en 2 o 3 frases "
                   "cortas y naturales. Responde UNICAMENTE en espanol. No menciones "
                   "que es una imagen o una foto."),
    },
}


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


def describe(image_path, prompt, timeout=180):
    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    payload = {
        "model": GEMMA_MODEL,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            {"type": "text", "text": prompt},
        ]}],
        "temperature": 0.2, "max_tokens": 200, "stream": False,
    }
    data = json.dumps(payload).encode("utf-8")
    req = Request(GEMMA_URL, data=data,
                  headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(req, timeout=timeout) as resp:
        parsed = json.loads(resp.read().decode("utf-8"))
    return parsed["choices"][0]["message"]["content"].strip()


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
            prompt = q.get("prompt", [None])[0] or LANGUAGES.get(lang, LANGUAGES["en"])["prompt"]
            speak = q.get("speak", ["1"])[0] != "0"
            try:
                t = {}
                s = now(); ENGINE.grab(); t["grab_s"] = round(now() - s, 3)
                s = now(); text = describe(FRAME_PATH, prompt); t["describe_s"] = round(now() - s, 3)
                if speak:
                    s = now(); ENGINE.synth(lang, text); t["synth_s"] = round(now() - s, 3)
                    s = now(); play(WAV_PATH); t["play_s"] = round(now() - s, 3)
                t["total_s"] = round(sum(t.values()), 3)
                self._json(200, {"text": text, "lang": lang, "timings": t})
            except (HTTPError, URLError, RuntimeError) as e:
                self._json(500, {"error": f"{type(e).__name__}: {e}"})
            return
        self._json(404, {"error": "unknown path"})


def main():
    global ENGINE
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--use-cuda", action="store_true")
    args = ap.parse_args()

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
