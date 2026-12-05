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
import shutil
import subprocess
import sys
import time
import wave
from pathlib import Path
from urllib.request import urlopen

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from gemma_client import GemmaClient, GemmaConfig, resolve_cli_base_url  # noqa: E402
from overlay_config import load_gemma_yaml, load_pipeline_yaml  # noqa: E402

# Load static defaults from YAML; CLI flags and GEMMA_* env vars override at launch.
_CLIENT_CFG = load_gemma_yaml()["client"]
_PIPE_CFG = load_pipeline_yaml()
_DEFAULT_GEMMA = GemmaConfig.from_env()

# Module-level attributes remain overridable by callers and unit-test mocks.
GEMMA_URL = _DEFAULT_GEMMA.chat_url
GEMMA_MODEL = _DEFAULT_GEMMA.model
FRAME_PATH = str(_PIPE_CFG["paths"]["oneshot_frame"])
WAV_PATH = str(_PIPE_CFG["paths"]["oneshot_wav"])
LANGUAGES = _PIPE_CFG["languages"]


def log(msg):
    print(f"[see_and_speak] {msg}", flush=True)


def capture_frame(camera_index, path, cam_cfg=None):
    """Grab a single frame from the UVC camera, discarding warm-up frames."""
    # Lazy import keeps CLI --validate-only and offline unit tests free of OpenCV.
    import cv2

    cfg = cam_cfg or _PIPE_CFG["camera"]
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {camera_index}")
    try:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(cfg["width"]))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(cfg["height"]))
        frame = None
        # Discard initial UVC frames so auto-exposure/white-balance settles.
        for _ in range(int(cfg["warmup_frames"])):
            ok, frame = cap.read()
            if not ok:
                frame = None
            time.sleep(float(cfg["warmup_delay_s"]))
        if frame is None:
            raise RuntimeError("Camera opened but returned no frame")
        if not cv2.imwrite(path, frame):
            raise RuntimeError(f"Failed to write frame to {path}")
        h, w = frame.shape[:2]
        log(f"captured frame {w}x{h} -> {path}")
        return path
    finally:
        cap.release()


def _log_gemma_event(ev):
    kind = ev.get("event")
    if kind == "chat_start":
        log(f"asking Gemma 4 at {ev['base_url']}{_CLIENT_CFG['endpoints']['chat']} (trace={ev['trace_id']}) ...")
    elif kind == "chat_ok":
        log(f"Gemma replied in {ev['elapsed_s']:.2f}s ({ev['predicted_per_second']:.1f} tok/s, trace={ev['trace_id']})")


def describe_frame(image_path, prompt, timeout=None, *, base_url=None, model=None):
    """Send the frame to Gemma 4 and return the text description."""
    # Build GemmaConfig per call so CLI flags and unit-test patches take effect.
    eff_timeout = float(_CLIENT_CFG["timeout_s"]) if timeout is None else float(timeout)
    cfg = GemmaConfig(base_url=base_url or GEMMA_URL, model=model or GEMMA_MODEL, timeout_s=eff_timeout)
    return GemmaClient(cfg, transport=urlopen, on_event=_log_gemma_event).describe_image(image_path, prompt).text


def synthesize(text, wav_path, voice_path, audio_cfg=None):
    """Synthesize text to a WAV file with the given local Piper voice."""
    # Lazy import so validation and model-server tests work without piper installed.
    import piper

    cfg = audio_cfg or _PIPE_CFG["audio"]
    voice = piper.PiperVoice.load(voice_path, config_path=voice_path + ".json",
                                  use_cuda=False)
    with wave.open(wav_path, "wb") as wav_file:
        wav_file.setnchannels(int(cfg["channels"]))
        wav_file.setsampwidth(int(cfg["sample_width_bytes"]))
        wav_file.setframerate(voice.config.sample_rate)
        voice.synthesize(text, wav_file)
    log(f"synthesized speech -> {wav_path}")
    return wav_path


def play(wav_path, players=None):
    """Play the WAV through the first available local audio player."""
    candidates = players or _PIPE_CFG["audio"]["players"]
    for cmd in candidates:
        if shutil.which(cmd):
            subprocess.run([cmd, wav_path], check=True)
            log("playback done")
            return
    raise RuntimeError(f"No audio player found among {candidates}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="Path to see_and_speak.yaml override")
    ap.add_argument("--gemma-config", default=None, help="Path to gemma.yaml override")
    ap.add_argument("--base-url", default=None, help="Override Gemma server base URL")
    ap.add_argument("--host", default=None, help="Override Gemma server host/IP")
    ap.add_argument("--port", type=int, default=None, help="Override Gemma server port")
    ap.add_argument("--model", default=None, help="Override Gemma model alias")
    ap.add_argument("--camera", type=int, default=0, help="UVC camera index at launch")
    ap.add_argument("--lang", default="en", help="Language key from see_and_speak.yaml")
    ap.add_argument("--prompt", default=None, help="Override description prompt sent to Gemma")
    ap.add_argument("--no-speak", action="store_true", help="Describe only, skip TTS")
    ap.add_argument("--validate-only", action="store_true",
                    help="Verify Gemma endpoint and model readiness, then exit")
    args = ap.parse_args(argv)

    cli_url = resolve_cli_base_url(args.base_url, args.host, args.port)
    if args.gemma_config:
        g_cfg = GemmaConfig.from_env(config_path=args.gemma_config, base_url=cli_url)
        eff_url, eff_model = g_cfg.chat_url, args.model or g_cfg.model
    else:
        eff_url, eff_model = cli_url or GEMMA_URL, args.model or GEMMA_MODEL

    if args.validate_only:
        cfg = GemmaConfig(base_url=eff_url, model=eff_model)
        models = GemmaClient(cfg, transport=urlopen).validate_ready()
        log(f"validated {cfg.base_url} (model={cfg.model}, advertised={models})")
        return

    pipe_cfg = load_pipeline_yaml(args.config) if args.config else _PIPE_CFG
    langs = pipe_cfg["languages"]
    lang_key = args.lang
    if lang_key not in langs:
        ap.error(f"Unsupported --lang {lang_key!r}; choose from {sorted(langs)}")

    lang = langs[lang_key]
    prompt = args.prompt or lang["prompt"]
    frame_path = str(pipe_cfg["paths"]["oneshot_frame"])
    wav_path = str(pipe_cfg["paths"]["oneshot_wav"])
    cam_idx = args.camera

    capture_frame(cam_idx, frame_path, cam_cfg=pipe_cfg["camera"])
    description = describe_frame(frame_path, prompt, base_url=eff_url, model=eff_model)
    print(f"\n========== Gemma 4 sees ({lang_key}) ==========")
    print(description)
    print("==================================\n", flush=True)

    if args.no_speak:
        return
    synthesize(description, wav_path, lang["voice"], audio_cfg=pipe_cfg["audio"])
    play(wav_path, players=pipe_cfg["audio"]["players"])


if __name__ == "__main__":
    main()
