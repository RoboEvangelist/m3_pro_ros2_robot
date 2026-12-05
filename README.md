# m3_pro_ros2_robot — custom overlays for the Yahboom ROSMASTER M3 Pro (ROS 2 Humble)

Additive, **LAN‑only** custom code for the ROSMASTER M3 Pro (Jetson Orin NX 16GB).
Both overlays are **additive**: they do **not** modify or replace any Yahboom
package — they reuse the existing local nodes/topics/services and add only the
missing pieces. Nothing here sends data off the local network.

```
m3_pro_ros2_robot/
  gemma4_overlay/    # local multimodal vision + voice (Gemma 4 + Piper)
  grasp_overlay/     # prompt-driven object grasping (ports & adapters, ament package)
```

## gemma4_overlay — see & speak (fully on‑device)
Camera → **Gemma 4** VLM (llama.cpp, on a LAN model server) → **Piper** TTS →
speaker. One‑shot (`see_and_speak.py`) and a persistent service sharing a
validatable, traced client (`gemma_client.py`), launch‑invariant YAML configs
(`gemma4_overlay/config/`), and offline unit + live smoke tests. See
`gemma4_overlay/README.md`.

## grasp_overlay — prompt‑driven grasping (ament_python package)
Natural language ("grab the green block") → local intent (Gemma) → open‑vocab /
color detection → bounding box → the existing local Yahboom KCF/IK/arm pipeline.
Hexagonal **ports & adapters** core with swappable detector/tracker/arm/VLM
adapters, offline unit tests, and end‑to‑end traceability. See
`grasp_overlay/README.md`.

Grasp executor modes (`arm_mode:` launch arg):
- `direct` — bridge `/pos_xyz`→`PosInfo` + Yahboom `grasp.py`.
- `kcf` — Yahboom `KCF_track` (center‑then‑grasp).
- `base_fixed` — our **tf2**‑based deprojection executor (correct for the M3 Pro's
  **base‑fixed** camera: `Camera_Joint` parent = `base_link`). Deprojects the
  bbox + depth with real intrinsics and `tf2_geometry_msgs`, calls the
  `get_kinemarics` IK service, and publishes `arm6_joints`. Defaults to
  **`dry_run:=true`** (logs the computed base‑frame target + IK, no motion) and
  **aborts on out‑of‑range IK** (never folds into the base).

## Build / run on the robot
`grasp_overlay` is an ament package; `gemma4_overlay` is loose scripts (colcon
ignores it). Clone into a workspace `src/` and build only the package:
```bash
colcon build --packages-select grasp_overlay
source install/setup.bash
# LAN-only prompt-grasp bring-up (see grasp_overlay/README.md for modes/args):
ros2 launch grasp_overlay grasp_lan.launch.py arm_mode:=base_fixed dry_run:=true
```

## Run offline unit tests
```bash
PYTHONPATH=grasp_overlay python3 -m unittest discover -s grasp_overlay/tests -v
PYTHONPATH=gemma4_overlay python3 -m unittest discover -s gemma4_overlay/tests -v
# Optional live server GPU smoke test (when llama-server + cached weights exist):
RUN_GEMMA_SMOKE=1 PYTHONPATH=gemma4_overlay python3 -m unittest discover -s gemma4_overlay/tests -v
```

## Privacy / LAN‑only
No cloud APIs, telemetry, or runtime model downloads in this code. The stock
Yahboom `largemodel` cloud path (Aliyun/Baidu/Dify) is deliberately **not** used;
local Gemma + Piper replace it.
