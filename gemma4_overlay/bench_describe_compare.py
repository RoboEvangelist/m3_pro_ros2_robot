#!/usr/bin/env python3
"""Compare describe latency of two llama-server endpoints on the same image."""
import base64, json, sys, time
from urllib.request import Request, urlopen

IMG = "/tmp/bench_frame.png"
PROMPT = ("You are a robot's eyes. Describe what you see in 2-3 short spoken "
          "sentences. Reply only in English. Do not mention image or photo.")
TARGETS = [
    ("12B Q4_K_M", "http://127.0.0.1:8080/v1/chat/completions", "local-gemma"),
    ("E4B Q4_K_M", "http://127.0.0.1:8081/v1/chat/completions", "gemma-e4b"),
]

with open(IMG, "rb") as f:
    B64 = base64.b64encode(f.read()).decode()


def run(url, model):
    payload = {"model": model, "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{B64}"}},
        {"type": "text", "text": PROMPT}]}],
        "temperature": 0.2, "max_tokens": 200, "stream": False}
    req = Request(url, data=json.dumps(payload).encode(),
                  headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    with urlopen(req, timeout=180) as r:
        d = json.loads(r.read().decode())
    dt = time.perf_counter() - t0
    usage = d.get("usage", {})
    timings = d.get("timings", {})
    return dt, d["choices"][0]["message"]["content"].strip(), usage, timings


for name, url, model in TARGETS:
    print(f"\n=== {name} ===")
    times = []
    for i in range(3):
        try:
            dt, text, usage, timings = run(url, model)
            times.append(dt)
            ct = usage.get("completion_tokens", "?")
            pps = timings.get("predicted_per_second")
            pps_s = f"{pps:.1f} tok/s" if isinstance(pps, (int, float)) else "n/a"
            print(f"  run {i+1}: {dt:5.2f}s  ({ct} tok, {pps_s})")
            if i == 0:
                print(f"    text: {text}")
        except Exception as e:
            print(f"  run {i+1}: FAILED {type(e).__name__}: {e}")
    if times:
        print(f"  -> min={min(times):.2f}s avg={sum(times)/len(times):.2f}s")
