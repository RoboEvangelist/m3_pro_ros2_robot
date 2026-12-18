# Gemma 4 Robot — Local Multimodal Vision + Voice (Yahboom ROSMASTER M3 PRO ROS2)

Scripts and helpers for running a robot that can **see through its camera, reason
about what it sees with Gemma 4, and answer out loud** — running entirely on
hardware you own, on your own local network.

A Jetson NX 16GB (the robot's onboard computer) captures camera frames and plays speech;
a separate model-server computer on the same LAN runs the Gemma 4
vision-language model. Nothing leaves your router.

https://www.yahboom.net/study/ROSMASTER-M3PRO

---

## Why this design: fully local, fully private

This system is deliberately built so that **no images, no voice, and no text ever
leave the local network**. There is no cloud API, no external inference service,
and no third-party account in the data path.

- **No external servers.** Gemma 4 runs on the model-server computer via
  [llama.cpp](https://github.com/ggml-org/llama.cpp); speech is synthesized on the
  Jetson with [Piper](https://github.com/OHF-Voice/piper1-gpl). Both are local
  processes.
- **Your data stays yours.** Camera images, the questions you ask, the model's
  text answers, and the synthesized audio are all processed and discarded
  on-device. None of it is uploaded, logged to a cloud, or used to train anyone's
  model.
- **Network boundary.** The only traffic is between the Jetson and the
  model-server computer, both on your LAN (and loopback within each machine). The
  single exception is a one-time **model download** from Hugging Face when you
  first fetch the weights (see below) — that transfers model files *to* you and
  sends none of your data out. After the model is cached you can run completely
  offline.

Gemma 4 was chosen because it is an open-weights, multimodal (vision + text)
model small enough to run locally on a single workstation while still describing
scenes well — making private, on-premises robot vision practical without a
datacenter.

> Privacy note: the model servers bind to the LAN so the Jetson can reach the
> model-server computer. They have **no authentication** — keep them on a trusted
> home network and do not port-forward them to the public internet.

---

## Architecture

```
┌──────────────────── Model-server computer (on your LAN) ──────────────────────┐
│  start-gemma.sh  →  llama-server  (Gemma 4 12B, port 8080, multimodal)         │
└────────────────────────────────────────────────────────────────────────────────┘
                                  ▲  http://$GEMMA_HOST:8080   (LAN only)
                                  │
┌─────────────────────────────────── Jetson NX 16GB M3 Pro ────────────────────────────────────┐
│  see_and_speak.py / see_and_speak_service.py                                   │
│     camera → Gemma 4 (describe) → Piper (TTS) → speaker                         │
│  gemma_http_proxy.py   (listen :18080 → target $GEMMA_HOST:8080)  [ROS path]   │
│  micro_ros_agent       (serial /dev/myserial — motors/arm bridge)              │
│  largemodel stack      (model_service + action_service + camera)               │
│  Dify (Docker stack)   (local low-code LLM orchestration — all on-device)      │
│  ROS_DOMAIN_ID = 30                                                             │
└────────────────────────────────────────────────────────────────────────────────┘
```

`$GEMMA_HOST` is the model-server computer's LAN IP or hostname. The code defaults
to `127.0.0.1` (loopback); you set the real address at runtime — it is never
committed to this repo.

---

## Prerequisites

**On the model-server computer:**
- A machine capable of running `llama.cpp` with GPU acceleration
  (≥ 12 GB GPU VRAM or ≥ 16 GB unified memory recommended for the 12B `Q4_0`
  model + multimodal projector; uses ~9.5 GB VRAM at 32k context).
- `llama.cpp` with `llama-server` on `PATH` or built under `~/llama.cpp`
  (auto-detected in `build/bin/`, `bin/`, or root; or override with
  `--llama-cpp-dir` / `LLAMA_CPP_DIR`), built with GPU acceleration (CUDA, Metal,
  Vulkan, or ROCm) and OpenSSL (`-DLLAMA_OPENSSL=ON`) for `-hf` downloads. See the
  [llama.cpp build docs](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md).
- Python 3.10 + `PyYAML` (`python3-yaml`, preinstalled on Ubuntu / ROS 2 Humble)
  to load `config/gemma.yaml`.

**On the Jetson NX (robot):**
- JetPack 6.x (L4T r36), Python 3.10, and `PyYAML` (`python3-yaml`).
- Piper, opencv, onnxruntime comes with the yahboom M3 Pro ROS2 robot already
- A UVC camera at `/dev/video0` and a working PulseAudio output (`paplay`).
- Piper voice models downloaded locally (see "File locations").

---

## Download the model

The Gemma 4 GGUF weights are fetched from Hugging Face (`ggml-org/gemma-4-12B-it-GGUF`
publishes `Q4_0`, `Q8_0`, and `BF16` — omitting the quant tag selects `BF16`, and
`Q4_K_M` is not published in that repository). `llama-server` can download and
cache the `Q4_0` weights (~6.8 GiB) and `mmproj` projector (~152 MiB)
automatically the first time it starts (this is what `start-gemma.sh` does):

```bash
# Auto-download + cache on first run (default in start-gemma.sh):
llama-server -hf ggml-org/gemma-4-12B-it-GGUF:Q4_0 --alias local-gemma \
  --host 0.0.0.0 --port 8080 -c 32768 --n-gpu-layers -1 --reasoning off
```

The model (incl. the multimodal `mmproj` projector) is cached under
`~/.cache/huggingface/hub/` (overridable via `LLAMA_CACHE`, `HF_HUB_CACHE`, or
`HF_HOME`). After the first download you can run **fully offline** by passing
`--offline` (or setting `LLAMA_ARG_OFFLINE=1`, e.g. `./start-gemma.sh --offline`),
or by pointing `llama-server` at the cached files directly with
`--model <path-to>.gguf --mmproj <path-to-mmproj>.gguf`.

Download the Piper voices separately (one `.onnx` + matching `.onnx.json` per
voice) from the [Piper voices repo](https://huggingface.co/rhasspy/piper-voices)
and place them as shown below.

---

## File locations

| Thing | Location (default) |
|-------|--------------------|
| Gemma 4 GGUF + mmproj | `~/.cache/huggingface/hub/` (model-server computer) |
| Piper voices | `/home/jetson/MODELS/tts/<lang>/<voice>.onnx` (+ `.onnx.json`) |
| Captured frame (scratch) | `/tmp/*.png` |
| Synthesized audio (scratch) | `/tmp/*.wav` |
| Dify stack | `/home/jetson/dify` (Docker Compose) |

Audio and frame files live in `/tmp` and are intentionally **not** committed.

---

## Running the local programs

`config/gemma.yaml` and `config/see_and_speak.yaml` store only **launch-invariant**
defaults (model repo/alias, context length, timeouts, sampling params, endpoint
paths, camera resolution/warmup, scratch `/tmp` paths, audio format, and
voice/prompt templates). Launch-time targets (`--host`, `--port`, `--base-url`,
`--camera`, `--lang`, `--prompt`) are passed via CLI flags or `GEMMA_*` env vars
(precedence: `CLI > env > YAML`).

### 1. Model-server computer — start Gemma 4 (llama.cpp)
```bash
./start-gemma.sh --host 0.0.0.0 --port 8080             # launch llama-server
./start-gemma.sh --host 0.0.0.0 --port 8080 --offline   # run strictly from local cache

# verify it is up (in another terminal):
curl -s http://127.0.0.1:8080/v1/models | head -c 200
python3 gemma_client.py --validate --host 127.0.0.1 --port 8080
```

`start-gemma.sh` reads launch-invariant model/server defaults from
`config/gemma.yaml`, accepts CLI launch arguments (`--host`, `--port`,
`--llama-cpp-dir <dir>`, `--config <path>`, and `--` to stop wrapper flag
parsing) plus optional environment overrides (`GEMMA_HF_MODEL`,
`GEMMA_ALIAS`, `GEMMA_BIND_HOST`, `GEMMA_PORT`, `GEMMA_CTX`, `GEMMA_NGL`,
`GEMMA_REASONING`, `GEMMA_SERVER_BIN`, `LLAMA_CPP_DIR`, `GEMMA_CONFIG`), and forwards extra CLI
flags (such as `--offline`, or `-fa on -ctk q8_0 -ctv q8_0` to reduce KV-cache
VRAM usage on tighter GPUs).

### 2. See and speak (one-shot)
Runs on the Jetson. Captures a frame, asks Gemma 4, speaks the answer with Piper:
```bash
# point at the model-server computer running Gemma:
export GEMMA_API_URL=http://<local-computer-lan-ip>:8080

python3 see_and_speak.py                       # describe what it sees (English)
python3 see_and_speak.py --lang es             # answer in Spanish
python3 see_and_speak.py --prompt "How many adults do you see?"
python3 see_and_speak.py --no-speak            # print only, no audio
python3 see_and_speak.py --validate-only       # check Gemma server & model alias
python3 see_and_speak.py --host <local-computer-lan-ip> --port 8080 --camera 0 --lang en
python3 see_and_speak.py --base-url http://<local-computer-lan-ip>:8080 --lang en
```

### 3. See and speak (persistent service — faster)
Keeps the camera open and the Piper voices loaded so each request skips ~7s of
cold-start. Binds to **loopback only** (no auth — keep it that way).
```bash
python3 see_and_speak_service.py --validate-only --base-url http://<local-computer-lan-ip>:8080
python3 see_and_speak_service.py --host 127.0.0.1 --port 8770 \
  --base-url http://<local-computer-lan-ip>:8080 &

# trigger (JSON returns text, lang, trace_id, timings, and model_metrics):
curl -s 'http://127.0.0.1:8770/seeandspeak?lang=en'
curl -s 'http://127.0.0.1:8770/seeandspeak?prompt=What+is+on+the+TV%3F'
curl -s 'http://127.0.0.1:8770/health'
```

### 4. Benchmarks (optional)
```bash
python3 bench_pipeline.py --runs 3        # per-stage timing of the pipeline
python3 bench_describe_compare.py         # compare two llama-server endpoints
```

### 5. Dify (local LLM orchestration)
Dify runs **locally on the Jetson** as a Docker Compose stack
(`dify-api`, `dify-worker`, `dify-plugin-daemon`, `dify-web`, `dify-sandbox`).
It is part of the on-device setup — no Dify cloud is used.
```bash
# on the Jetson:
cd /home/jetson/dify && docker compose ps      # check status
# web UI is served locally by the dify-web container
```

---

## Full robot bring-up (ROS path)

`run_gemma_robot.sh` (Jetson) starts the HTTP proxy + micro-ROS agent + the
`largemodel` launch. Set the model-server address first:

```bash
export GEMMA_HOST=<local-computer-lan-ip>
./run_gemma_robot.sh
```

> It **force-kills the `largemodel` nodes** at the top, so only run it when you
> want a clean relaunch of the AI stack.

### Check-before-launch (Jetson)
Several pieces autostart at boot. Check what's already alive before starting
anything (avoids duplicate ROS nodes / DDS conflicts):
```bash
export ROS_DOMAIN_ID=30
source /opt/ros/humble/setup.bash
source ~/M3Pro_ws/install/setup.bash

pgrep -af micro_ros_agent  || echo "micro-ROS NOT running"
pgrep -af gemma_http_proxy.py || echo "proxy NOT running"
curl -s -o /dev/null -w "%{http_code}\n" http://localhost:18080/v1/models
pgrep -af "model_service|action_service" || echo "largemodel NOT running"
ros2 topic list | grep /camera/color/image_raw || echo "camera NOT publishing"
```

---

## Run the tests

All unit tests run offline using standard-library `unittest` + mocks (no
camera, audio device, GPU, or network required). An opt-in smoke test launches
`start-gemma.sh --offline` on an ephemeral loopback port to verify live vision
inference and metrics:

```bash
cd gemma4_overlay
PYTHONPATH=. python3 -m unittest discover -s tests -v              # run all offline unit tests
RUN_GEMMA_SMOKE=1 PYTHONPATH=. python3 -m unittest discover -s tests -v  # includes live GPU smoke
```

---

## Files in this repo

| File | Where it runs | Purpose |
|------|---------------|---------|
| `config/gemma.yaml` | shared | Launch-invariant model, endpoint, timeout, and sampling defaults |
| `config/see_and_speak.yaml` | Jetson | Launch-invariant camera resolution, scratch paths, TTS voices, and prompts |
| `overlay_config.py` | shared | YAML config loader/validator (`CLI > env > YAML`) |
| `start-gemma.sh` | model server | Launch Gemma 4 12B (`llama-server`, `--host`/`--port`/`--config`) |
| `gemma_client.py` | shared | Validatable, observable llama-server client + `--validate` CLI |
| `see_and_speak.py` | Jetson | One-shot: camera → Gemma 4 → Piper → speaker |
| `see_and_speak_service.py` | Jetson | Persistent service (camera + voices stay resident) |
| `bench_pipeline.py` | Jetson | Per-stage latency benchmark |
| `bench_describe_compare.py` | model server | Compare two model endpoints on one image |
| `run_gemma_robot.sh` | Jetson | Full robot bring-up (proxy + micro-ROS + largemodel) |
| `tests/helpers.py` | dev/CI | Shared PNG generator, `RecordingTransport`, live server fixture |
| `tests/test_gemma_client.py` | dev/CI | Unit tests for `GemmaConfig`, `GemmaClient`, and `overlay_config` |
| `tests/test_gemma_overlay.py` | dev/CI | Unit tests for `start-gemma.sh`, `describe_frame`, and smoke test |
| `tests/test_see_and_speak.py` | dev/CI | Offline unit tests for `see_and_speak.py` camera, TTS, play, CLI |
| `tests/test_see_and_speak_service.py` | dev/CI | Offline unit tests for `Engine`, HTTP endpoints, and service CLI |

### Reference-only overlay (not required to run)
`activate.py`, `gemma4_interface.py`, `patch_model_service.py`,
`launch_gemma4.py`, `preflight.py`, `test_gemma4_vision.py`, `install.sh` were an
earlier overlay experiment. The robot's installed code already passes the camera
image to Gemma 4 correctly, so these are kept for reference only and should not
be deployed over working code.
