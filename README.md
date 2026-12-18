# m3_pro_ros2_robot — custom overlays for the Yahboom ROSMASTER M3 Pro (ROS 2 Humble)

Additive, **LAN‑only** custom code for the ROSMASTER M3 Pro (Jetson Orin NX 16GB).
All packages are **additive**: they do **not** modify or replace any Yahboom
package — they reuse existing local nodes/topics/services and add only the
missing pieces. Nothing here sends data off the local network.

```
m3_pro_ros2_robot/
  arm_msgs/               # Wire-compatible micro-ROS ArmJoint / ArmJoints messages
  m3pro_manipulator_cpp/  # C++20 arm/gripper feedback, 3D pose & collision-safe grasp
  scripts/                # Workstation colcon/coverage/check helpers (ws_tool.sh)
  gemma4_overlay/         # local multimodal vision + voice (Gemma 4 + Piper)
  grasp_overlay/          # prompt-driven object grasping (ports & adapters, ament package)
```

## m3pro_manipulator_cpp & arm_msgs — C++20 Workstation Feedback & Manipulation
Real-time zero-allocation C++20 KDL kinematics, joint/gripper/EE state
feedback (`/joint_states`, `/m3pro/ee_pose`, `/m3pro/gripper_state`), calibrated
eye-in-hand RGB-D 3D block distance & pose estimation (`/m3pro/block_pose`,
`/m3pro/block_distance_m`, `/m3pro/scene_clusters`), self-collision guard
(`CollisionGuard`), **size-ordered biggest-to-smallest multi-object
orchestration** (`m3pro_size_orchestrator.py` + `SizeMaxHeapScheduler`),
swappable 2D/3D perception (`detector_backend`, `pointcloud_backend`), and
single-JSON mission metrics (`/tmp/m3pro_metrics.json`). See
`m3pro_manipulator_cpp/README.md`.

```bash
export ROS_DOMAIN_ID=30
source /opt/ros/humble/setup.bash
source "$HOME/ros2_ws/install/setup.bash"
export M3PRO_ROBOT_SSH="<robot_user>@<robot_host>"

bash scripts/ws_tool.sh check     # Inspect running ROS processes/nodes first
bash scripts/ws_tool.sh build     # Release build with PCH (arm_msgs + m3pro_manipulator_cpp)
bash scripts/ws_tool.sh test      # Run all C++ & Python unit and integration test suites (ROS_DOMAIN_ID=98)
bash scripts/ws_tool.sh coverage  # Debug build + gcov line coverage report

# Dry-run multi-object scene survey & biggest-first priority queue check (no hardware motion):
ros2 launch m3pro_manipulator_cpp m3pro_autonomous_grasp.launch.py dry_run:=true enable_orchestrator:=true
ros2 topic echo --once --full-length /m3pro/orchestrator_status

# Live autonomous multi-object pick-and-place (biggest to smallest) + single-JSON metrics:
ros2 launch m3pro_manipulator_cpp m3pro_autonomous_grasp.launch.py dry_run:=false enable_orchestrator:=true auto_home_on_start:=true
ros2 run m3pro_manipulator_cpp m3pro_ctl.py metrics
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

## Build / run `grasp_overlay` on the robot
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
