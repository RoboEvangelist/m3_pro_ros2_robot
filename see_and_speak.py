#!/usr/bin/env python3
"""
see_and_speak.py  —  Robot sees, describes, and speaks (fully offline-on-device).

Pipeline:
  1. Grab one frame from the Orbbec RGB camera (UVC /dev/video0) with OpenCV.
  2. Send the frame (base64) to Gemma 4 on the model-server computer for a short description.
     -> OpenAI-compatible /v1/chat/completions, multimodal image_url block.
  3. Synthesize the description to speech locally with Piper (en_US-libritts-high).
  4. Play the WAV through the robot speaker (paplay -> default PulseAudio sink).

No ROS, no Dify, no online TTS. Reuses the same components the largemodel
stack uses (LocalGemmaClient transport pattern + Piper voice).

Usage:
  python3 see_and_speak.py
  python3 see_and_speak.py --camera 0 --prompt "What do you see?"
"""
import argparse
import base64
import json
import os
import subprocess
import sys
import time
import wave
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

# ---- defaults (match the robot's existing config) -------------------------
# Defaults to loopback (same-host). When running on the Jetson, point this at
# the model-server computer's LAN address, e.g.:
#   export GEMMA_API_URL=http://<local-computer-lan-ip>:8080
GEMMA_URL = os.environ.get("GEMMA_API_URL", "http://127.0.0.1:8080") + "/v1/chat/completions"
GEMMA_MODEL = os.environ.get("GEMMA_MODEL", "local-gemma")
FRAME_PATH = "/tmp/seewhat.png"
WAV_PATH = "/tmp/see_and_speak.wav"

# Per-language Piper voice + describe prompt. Each voice is a local .onnx file,
# so TTS runs fully offline on the Jetson.
LANGUAGES = {
    "en": {
        "voice": "/home/jetson/MODELS/tts/en_gb/en_GB-cori-high.onnx",
        "prompt": (
            "You are a robot's eyes. Look at this camera image and describe what "
            "you see in 2-3 short, natural spoken sentences. Be concrete about "
            "objects, people, and the setting. Reply ONLY in English. Do not "
            "mention that it is an image or a photo."
        ),
    },
    "es": {
        "voice": "/home/jetson/MODELS/tts/es/es_ES-davefx-medium.onnx",
        "prompt": (
            "Eres los ojos de un robot. Mira esta imagen de la cámara y describe "
            "lo que ves en 2 o 3 frases cortas y naturales, como si hablaras. Sé "
            "concreto sobre los objetos, las personas y el entorno. Responde "
            "ÚNICAMENTE en español. No menciones que es una imagen o una foto."
        ),
    },
}


def log(msg):
    print(f"[see_and_speak] {msg}", flush=True)


def capture_frame(camera_index, path):
    """Grab a single frame from the UVC camera, discarding warm-up frames."""
    import cv2

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {camera_index}")
    try:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        frame = None
        # Discard the first frames so auto-exposure/white-balance settles.
        for _ in range(10):
            ok, frame = cap.read()
            if not ok:
                frame = None
            time.sleep(0.05)
        if frame is None:
            raise RuntimeError("Camera opened but returned no frame")
        if not cv2.imwrite(path, frame):
            raise RuntimeError(f"Failed to write frame to {path}")
        h, w = frame.shape[:2]
        log(f"captured frame {w}x{h} -> {path}")
        return path
    finally:
        cap.release()


def describe_frame(image_path, prompt, timeout=180):
    """Send the frame to Gemma 4 and return the text description."""
    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    payload = {
        "model": GEMMA_MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
        "temperature": 0.2,
        "max_tokens": 200,
        "stream": False,
    }
    data = json.dumps(payload).encode("utf-8")
    req = Request(GEMMA_URL, data=data,
                  headers={"Content-Type": "application/json"}, method="POST")
    log(f"asking Gemma 4 at {GEMMA_URL} ...")
    try:
        with urlopen(req, timeout=timeout) as resp:
            parsed = json.loads(resp.read().decode("utf-8"))
    except HTTPError as e:
        raise RuntimeError(f"Gemma HTTP {e.code}: {e.read().decode('utf-8', 'replace')}")
    except URLError as e:
        raise RuntimeError(f"Gemma unreachable: {e}")
    text = parsed["choices"][0]["message"]["content"].strip()
    return text


def synthesize(text, wav_path, voice_path):
    """Synthesize text to a WAV file with the given local Piper voice."""
    import piper

    voice = piper.PiperVoice.load(voice_path, config_path=voice_path + ".json",
                                  use_cuda=False)
    with wave.open(wav_path, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(voice.config.sample_rate)
        voice.synthesize(text, wav_file)
    log(f"synthesized speech -> {wav_path}")
    return wav_path


def play(wav_path):
    """Play the WAV through the default PulseAudio sink (robot speaker)."""
    if subprocess.run(["which", "paplay"], capture_output=True).returncode == 0:
        subprocess.run(["paplay", wav_path], check=True)
    else:
        subprocess.run(["aplay", wav_path], check=True)
    log("playback done")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--lang", choices=sorted(LANGUAGES.keys()), default="en",
                    help="language for the spoken description (en or es)")
    ap.add_argument("--prompt", default=None,
                    help="override the description prompt sent to Gemma")
    ap.add_argument("--no-speak", action="store_true", help="describe only, skip TTS")
    args = ap.parse_args()

    lang = LANGUAGES[args.lang]
    prompt = args.prompt or lang["prompt"]

    capture_frame(args.camera, FRAME_PATH)
    description = describe_frame(FRAME_PATH, prompt)
    print(f"\n========== Gemma 4 sees ({args.lang}) ==========")
    print(description)
    print("==================================\n", flush=True)

    if args.no_speak:
        return
    synthesize(description, WAV_PATH, lang["voice"])
    play(WAV_PATH)


if __name__ == "__main__":
    main()
