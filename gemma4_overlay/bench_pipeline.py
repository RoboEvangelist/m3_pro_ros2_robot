#!/usr/bin/env python3
"""
bench_pipeline.py — per-stage timing for the see_and_speak pipeline.

Measures, on the Jetson:
  - camera capture latency
  - Gemma 4 describe latency (network + inference), repeated to show warm vs cold,
    plus llama.cpp server-side token timings if present
  - Piper voice load time (cold-start cost) for CPU and CUDA
  - Piper synthesis time for CPU and CUDA
  - WAV duration / playback length
  - ONNX Runtime available providers

Run on the Jetson:
  export GEMMA_API_URL=http://<local-computer-lan-ip>:8080
  python3 bench_pipeline.py [--runs 3] [--no-cuda]
"""
import argparse
import base64
import json
import os
import time
import wave
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

GEMMA_URL = os.environ.get("GEMMA_API_URL", "http://127.0.0.1:8080") + "/v1/chat/completions"
GEMMA_MODEL = os.environ.get("GEMMA_MODEL", "local-gemma")
VOICE = os.environ.get("PIPER_VOICE", "/home/jetson/MODELS/tts/en_gb/en_GB-cori-high.onnx")
FRAME = "/tmp/bench_frame.png"
WAV = "/tmp/bench_out.wav"
PROMPT = ("You are a robot's eyes. Describe what you see in 2-3 short spoken "
          "sentences. Reply only in English. Do not mention image or photo.")
SAMPLE_TEXT = ("A man and a woman are sitting on a couch with a small child "
               "between them. The man is waving while the woman smiles.")


def now():
    return time.perf_counter()


def bench_capture(camera_index=0):
    import cv2
    t0 = now()
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open camera {camera_index}")
    try:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        frame = None
        for _ in range(10):
            ok, frame = cap.read()
            if not ok:
                frame = None
            time.sleep(0.05)
        if frame is None:
            raise RuntimeError("no frame")
        cv2.imwrite(FRAME, frame)
    finally:
        cap.release()
    return now() - t0


def bench_describe(image_path, timeout=180):
    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    payload = {
        "model": GEMMA_MODEL,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            {"type": "text", "text": PROMPT},
        ]}],
        "temperature": 0.2,
        "max_tokens": 200,
        "stream": False,
        "timings_per_token": True,
    }
    data = json.dumps(payload).encode("utf-8")
    req = Request(GEMMA_URL, data=data,
                  headers={"Content-Type": "application/json"}, method="POST")
    t0 = now()
    with urlopen(req, timeout=timeout) as resp:
        parsed = json.loads(resp.read().decode("utf-8"))
    dt = now() - t0
    text = parsed["choices"][0]["message"]["content"].strip()
    usage = parsed.get("usage", {})
    timings = parsed.get("timings", {})
    return dt, text, usage, timings


def bench_piper(use_cuda):
    import piper
    t0 = now()
    voice = piper.PiperVoice.load(VOICE, config_path=VOICE + ".json", use_cuda=use_cuda)
    load_dt = now() - t0
    # provider check
    sess = getattr(voice, "session", None) or getattr(voice, "model", None)
    prov = sess.get_providers() if hasattr(sess, "get_providers") else "?"
    t1 = now()
    with wave.open(WAV, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(voice.config.sample_rate)
        voice.synthesize(SAMPLE_TEXT, w)
    synth_dt = now() - t1
    # wav duration
    with wave.open(WAV, "rb") as w:
        dur = w.getnframes() / float(w.getframerate())
    return load_dt, synth_dt, dur, prov


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--no-cuda", action="store_true")
    args = ap.parse_args()

    print("=" * 60)
    print("PIPELINE BENCHMARK")
    print("  GEMMA_URL =", GEMMA_URL)
    print("  VOICE     =", VOICE)
    print("=" * 60)

    try:
        import onnxruntime as ort
        print("ORT providers available:", ort.get_available_providers())
    except Exception as e:
        print("ORT import failed:", e)

    # 1) capture
    try:
        cap_dt = bench_capture(args.camera)
        print(f"\n[capture]   {cap_dt:6.2f}s  (one frame, incl. 10-frame warm-up)")
    except Exception as e:
        print(f"\n[capture]   FAILED: {e}; using existing /tmp/seewhat.png if present")
        global FRAME
        if os.path.isfile("/tmp/seewhat.png"):
            FRAME = "/tmp/seewhat.png"

    # 2) describe (repeat)
    print(f"\n[describe]  {args.runs} runs against Gemma 4:")
    desc_times = []
    for i in range(args.runs):
        try:
            dt, text, usage, timings = bench_describe(FRAME)
            desc_times.append(dt)
            ct = usage.get("completion_tokens", "?")
            pps = timings.get("predicted_per_second")
            pps_s = f"{pps:.1f} tok/s" if isinstance(pps, (int, float)) else "n/a"
            print(f"   run {i+1}: {dt:6.2f}s  ({ct} tok, {pps_s})  -> {text[:60]!r}")
        except (HTTPError, URLError) as e:
            print(f"   run {i+1}: FAILED {e}")
    if desc_times:
        print(f"   describe min={min(desc_times):.2f}s  avg={sum(desc_times)/len(desc_times):.2f}s")

    # 3) piper CPU
    print("\n[synthesize] Piper:")
    try:
        load, synth, dur, prov = bench_piper(False)
        print(f"   CPU : load={load:6.2f}s  synth={synth:6.2f}s  audio={dur:5.2f}s  providers={prov}")
    except Exception as e:
        print(f"   CPU : FAILED -> {type(e).__name__}: {e}")

    # 4) piper CUDA
    if not args.no_cuda:
        try:
            load, synth, dur, prov = bench_piper(True)
            print(f"   CUDA: load={load:6.2f}s  synth={synth:6.2f}s  audio={dur:5.2f}s  providers={prov}")
        except Exception as e:
            print(f"   CUDA: FAILED -> {type(e).__name__}: {e}")

    print("\n" + "=" * 60)
    print("Notes:")
    print("  - 'describe run 1' includes any server-side image cache cold-start.")
    print("  - Piper 'load' is the cold-start cost a persistent service removes.")
    print("=" * 60)


if __name__ == "__main__":
    main()
