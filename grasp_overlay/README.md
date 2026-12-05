# grasp_overlay — prompt-driven object grasping (ROSMASTER M3 PRO)

Ask the robot in plain language ("grab the green block"); it identifies the
object from the prompt + camera, tracks it (no manual ROI click), estimates a
3D grasp point from depth, and closes the gripper — all on your own hardware.

This package is an **additive overlay**: it does not modify any Yahboom files.
It reuses the existing model server, the existing KCF tracker, and the existing
arm command topics through thin adapters.

---

## Design: hexagonal (ports & adapters)

The goal is a clean separation so any framework can be swapped later
(ROS2 → ROS3, YOLO → YOLO-World/GroundingDINO, Gemma → another VLM, this arm →
another arm) **without touching the core logic**.

```
grasp_overlay/
  core/                     # PURE logic — no ROS, no ML framework, no hardware
    models.py               # BBox, Detection, Pose3D, Intent, GraspState, GraspResult
    interfaces.py           # ports: VisionLanguageModel, ObjectDetector, Tracker,
                            #        CameraSource, DepthSensor, ArmController
    grasp_pipeline.py       # the orchestration state machine (depends only on ports)
  adapters/                 # concrete implementations of the ports
    mock_adapters.py        # in-memory mocks for offline tests / development
    gemma_intent.py         # VisionLanguageModel backed by the local Gemma server
    kcf_tracker.py          # Tracker via OpenCV KCF (injectable factory, lazy cv2)
    yahboom_arm.py          # ArmController via the IK service + arm6_joints topic
    yoloworld_detector.py   # ObjectDetector via local YOLO-World (local weights, no telemetry)
  core/
    targeting.py            # pure best_detection + bbox_to_corner_xy helpers
    bbox_targeting.py       # PromptTargetCoordinator: prompt+image -> corner_xy (pure)
    tracing.py              # Tracer port + TraceEvent + Null/List/Fn tracers (traceability)
  ros/
    open_vocab_bbox_node.py # thin rclpy node: /grasp_prompt + camera -> /corner_xy
launch/
  grasp_lan.launch.py       # LAN-only bring-up (replaces largemodel_control.launch.py)
tests/
  test_grasp_pipeline.py    # runs the whole pipeline with mocks — no hardware
  test_kcf_tracker.py       # KCFTracker with a fake OpenCV tracker — no cv2
  test_yahboom_arm.py       # YahboomArm with a fake IK/publish backend — no ROS
  test_open_vocab_targeting.py  # targeting + coordinator + detector — no torch/cv2/ROS/net
  test_tracing.py           # Tracer port + end-to-end traceability — no ROS
```

### Why this shape
- **Separation of concerns** — the grasp logic imports neither ROS nor any ML
  framework; it only knows the interfaces.
- **Testable** — the core runs with mock adapters; unit tests need no robot.
- **Swappable** — add a framework by writing one new file in `adapters/`.
- **No Yahboom edits** — adapters talk to existing topics/nodes; purely additive.
- **Traceable** — a `Tracer` port (`core/tracing.py`) emits an ordered stream of
  `TraceEvent`s under one **trace id** per request, so a single command can be
  followed end-to-end (command → parse_intent → detect → publish_corner_xy →
  IDLE→…→DONE). The core depends only on the port: production uses `NullTracer`
  (zero overhead), tests use `ListTracer` (captures events), and the ROS node
  uses `FnTracer` to route each event to `rosout`. No logging framework leaks
  into the core.

### Pipeline flow
```
parse intent  ->  detect  ->  track  ->  estimate 3D  ->  align  ->  grip  ->  lift  ->  verify
   (VLM)        (detector)  (tracker)   (depth)         (arm)      (arm)    (arm)
```
The tracker is seeded from the detector's box, so there is **no manual ROI
selection** — the target comes from the prompt + image.

---

## Run the tests (no hardware, no install)

Uses the standard-library `unittest` — nothing to install, on any workstation or the
Jetson. ROS 2 tooling (`colcon test` / ament) also discovers these tests.

```bash
cd grasp_overlay
PYTHONPATH=. python3 -m unittest discover -s tests -v
```

---

## How to extend (fill in the adapters, one at a time)

| Port | Mock today | Real adapter |
|------|------------|--------------|
| `VisionLanguageModel` | `MockVLM` | `GemmaIntentParser` (**done** — reuses the Gemma server) |
| `ObjectDetector` | `MockDetector` | `YoloWorldDetector` (**done** — local open-vocabulary YOLO-World; local weights only, telemetry off, no runtime download) |
| `Tracker` | `MockTracker` | `KCFTracker` (**done** — OpenCV KCF, the same algorithm as the C++ `M3Pro_KCF` node, behind an injectable factory) |
| `CameraSource` | `MockCamera` | Orbbec depth camera — *planned* |
| `DepthSensor` | `MockDepthSensor` | pinhole de-projection from depth + intrinsics — *planned* |
| `ArmController` | `RecordingArm` | `YahboomArm` (**done** — M3 Pro arm via the `get_kinemarics` IK service + `arm6_joints` topic, through an injected `ArmBackend`) |

Both real adapters keep their framework dependency (OpenCV / ROS) behind an
injected backend, so they are unit-tested offline with fakes
(`tests/test_kcf_tracker.py`, `tests/test_yahboom_arm.py`) — no cv2, no ROS, no
robot required.

A ROS 2 node (added later, under a `ros/` module or sibling package) will be a
**thin adapter**: it wires camera topics and a `PromptPick` Action to an injected
`GraspPipeline` — it contains no algorithm logic.

### Gripper force
`ArmController.close_gripper(force=None)` defaults to the stock,
position-controlled preset close (the tutorial behavior). Force-aware gripping
(using bus-servo load feedback) is an optional future adapter — implemented
inside the arm adapter only, with no change to the core or callers.

### Configuration
The Gemma adapter reads `GEMMA_API_URL` (defaults to `http://127.0.0.1:8080`).
On the robot, set it to the model-server computer's LAN address. No hostnames or
addresses are committed to this repo.

---

## Prompt-grasp bring-up (LAN-only) — `launch/grasp_lan.launch.py`

End-to-end: say *"grab the green block"* → local Gemma extracts the label → local
YOLO-World returns a box → we publish `/corner_xy` → the **existing** local
Yahboom nodes track, range depth, solve IK, and grasp.

```
/grasp_prompt (String)                         our node (Python, sparse/one-shot)
        │  local Gemma intent  → "green block"
        ▼
  local YOLO-World  → bbox
        │  publish [x1,y1,x2,y2]
        ▼
  /corner_xy (Int16MultiArray) + JoyState(true)
        ▼
  ALM_KCF_Tracker_Node (C++)  → /pos_xyz (3D)  + /cmd_vel     ── existing, local
        ▼
  largemodel_arm KCF_track    → get_kinemarics IK → arm6_joints ── existing, local
        ▼
  micro-ROS arm driver (serial)                                  ── existing, local
```

### Why this replaces `largemodel_control.launch.py`
An audit found the stock `largemodel` stack is **not LAN-only**: its
`large_model_interface.yaml` points the LLM at Alibaba **DashScope**
(`dashscope.aliyuncs.com`), TTS/ASR at **Aliyun/Baidu** cloud, and uses **Dify**
app keys. So `model_service`, `asr`, and `action_service` would send your
text/voice/images off your network.

Our launch brings up **only the local, zero-network nodes** and substitutes our
own local Gemma (intent) for the cloud LLM. Speech, if needed, uses local Piper —
never cloud TTS/ASR.

| Node | Source | Network | In our launch? |
|------|--------|---------|----------------|
| `orbbec_camera` (dabai_dcw2) | Yahboom | hardware only | ✅ reused |
| `arm_kin` `kin_srv` (IK/FK) | Yahboom | none | ✅ reused |
| `ALM_KCF_Tracker_Node` (C++ KCF) | Yahboom | none | ✅ reused |
| `largemodel_arm` `KCF_track` (arm) | Yahboom | none | ✅ reused |
| micro-ROS arm driver | Yahboom | local serial | ✅ (autostart) |
| `open_vocab_bbox_node` | **this pkg** | local Gemma (LAN) only | ✅ new |
| `model_service` (LLM) | Yahboom | **DashScope cloud** | ❌ excluded |
| `asr` (speech) | Yahboom | **Baidu/Aliyun cloud** | ❌ excluded |
| `action_service` | Yahboom | local, but cloud-coupled | ❌ replaced by our node |

### Run it
```bash
export GEMMA_API_URL=http://<lan-ip-of-model-server>:8080   # local Gemma server
ros2 launch grasp_overlay grasp_lan.launch.py \
    weights_path:=/home/jetson/MODELS/yoloworld/yolov8s-worldv2.pt

# then, from anywhere on the robot (open-vocabulary — none are COCO classes):
ros2 topic pub --once /grasp_prompt std_msgs/String "{data: 'grab the green block'}"
ros2 topic pub --once /grasp_prompt std_msgs/String "{data: 'grab the yellow block'}"
ros2 topic pub --once /grasp_prompt std_msgs/String "{data: 'grab the block with batteries'}"
```

> ⚠️ Bringing up the arm/KCF nodes moves the arm to its init posture on startup.
> Launch with the arm clear and watched.

### LAN-only guarantees in this package
- `open_vocab_bbox_node` only talks to the **local Gemma** URL and local ROS topics.
- `YoloWorldDetector` loads **local weights only** (errors if the file is missing),
  sets offline env flags, and disables Ultralytics telemetry — **no runtime download**.
- No cloud SDKs, analytics, or external HTTP anywhere in the package.
