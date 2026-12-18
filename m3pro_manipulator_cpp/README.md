# m3pro_manipulator_cpp — C++20 Arm Feedback & Arbitrary-Pose Grasping

Additive workstation ROS 2 Humble package for the Yahboom ROSMASTER M3 Pro.
Communicates with unmodified Yahboom drivers (`micro_ros_agent`, `orbbec_camera`
DaBai DCW2) over standard ROS 2 topics (`ROS_DOMAIN_ID=30`), requiring **zero**
edits on the Jetson robot.

## Key Capabilities
- **Real-time Arm & Gripper Feedback (`arm_feedback_node`)**: Zero-allocation
  C++20 KDL forward kinematics + slew-rate/hardware observer publishing
  `/joint_states` (all URDF arm, gripper mimic, and static joints),
  `/m3pro/ee_pose`, `/m3pro/gripper_state`, TF (`base_footprint` -> `base_link` ->
  `camera_color_optical_frame`, `Gripping_tcp`), and `/diagnostics`.
- **Calibrated RGB-D 3D Block Measurement (`block_grasp_node`)**: Pre-allocated
  HSV detector + unaligned pinhole depth deprojection, MAD outlier gate, and
  2D PCA yaw/dimension estimation publishing `/m3pro/block_pose` and
  `/m3pro/block_distance_m`.
- **Arbitrary-Pose Mobile Manipulation (`block_grasp_node`)**: 4-DOF + wrist-roll (`q5`) IK with
  self-collision & floor keep-out checks (`CollisionGuard` covering rear screen,
  chassis, front-right/rear-left LiDARs, floor, and joint limits), automatic
  `/cmd_vel` mecanum approach, compliant current-limited grip, `/m3pro/scene_clusters`
  multi-object reporting, and `dry_run:=true` default.
- **Size-Ordered Multi-Object Orchestrator (`m3pro_size_orchestrator.py`)**:
  SE(2)-tracked `SceneCatalog` + swappable `ISizeMetric` (`bbox_volume`,
  `footprint_area`, `max_span`) and `ITargetScheduler` (`SizeMaxHeapScheduler`
  `heapq` Max-Heap priority queue picking strictly **biggest to smallest**),
  pre-skipping oversize objects (`> max_graspable_width_m`), placing picks into
  configured collision-checked flank placement slots (`place_slots_flat_m`),
  and returning via `/odom` up to the configured `max_objects` budget.
- **Swappable Perception & Live Metrics**: Supports `detector_backend`
  (`yoloworld`, `rtdetr`, `yolo`, `hsv`), `pointcloud_backend` (`grid_euclidean`,
  `euclidean_3d`), foreground-prioritized `m3pro_cloud_relay.py`, and single-file
  JSON mission metrics (`m3pro_metrics_logger.py` -> `/tmp/m3pro_metrics.json`).

## Prerequisites & Vendor URDF
Place the robot's untouched vendor URDF at `config/M3Pro.urdf` (git-ignored)
alongside `config/offset_value.yaml` and `config/manipulator_config.yaml`.

## Build, Test & Coverage
```bash
# Always check for running ROS nodes/processes first:
bash scripts/ws_tool.sh check

bash scripts/ws_tool.sh build      # Release build with PCH
bash scripts/ws_tool.sh test       # Run all C++ GTest + Python CLI tests
bash scripts/ws_tool.sh coverage   # Debug build + gcov line coverage report
ROS_DOMAIN_ID=99 bash scripts/ws_tool.sh smoke  # Isolated live-node smoke check
```

## Live Robot Usage (`ROS_DOMAIN_ID=30`)
On the robot (read-only drivers only, keep pre-existing processes running):
```bash
export ROS_DOMAIN_ID=30
ros2 run micro_ros_agent micro_ros_agent serial --dev /dev/myserial -b 2000000
ros2 launch orbbec_camera dabai_dcw2.launch.py
```
Note: Running `micro_ros_agent` or `/mcu/joint_states` / `/arm6_joints` keeps
`arm_feedback_node` synchronized with the physical arm posture so
`/m3pro/block_pose` maps accurately into `base_link`.

On the workstation (`M3PRO_ROBOT_SSH` optional for remote streamed bringup):
```bash
export ROS_DOMAIN_ID=30
source /opt/ros/humble/setup.bash
source "$HOME/ros2_ws/install/setup.bash"
export M3PRO_ROBOT_SSH="<robot_user>@<robot_host>"
bash scripts/ws_tool.sh check

# 1) Multi-object dry-run survey & biggest-first queue verification (no motion):
ros2 launch m3pro_manipulator_cpp m3pro_autonomous_grasp.launch.py dry_run:=true enable_orchestrator:=true size_metric:=bbox_volume
ros2 topic echo --once --full-length /m3pro/orchestrator_status

# 2) Live size-ordered multi-object pickup (biggest -> smallest):
ros2 launch m3pro_manipulator_cpp m3pro_autonomous_grasp.launch.py dry_run:=false enable_orchestrator:=true auto_home_on_start:=true

# 3) Workstation-only launch (no SSH bringup) with orchestrator enabled:
ros2 launch m3pro_manipulator_cpp m3pro_workstation.launch.py dry_run:=false enable_orchestrator:=true

# 4) Single-target open-vocabulary prompt mode (swappable detector/pointcloud backends):
ros2 launch m3pro_manipulator_cpp m3pro_autonomous_grasp.launch.py dry_run:=false enable_orchestrator:=false detector_backend:=yoloworld pointcloud_backend:=grid_euclidean target_prompt:="green block"

# 5) Voice-driven Gemma 4 + YOLO-World + RGB-D grasp + Piper TTS (start ./gemma4_overlay/start-gemma.sh first):
ROS_LOCALHOST_ONLY=1 ros2 launch m3pro_manipulator_cpp m3pro_autonomous_grasp.launch.py dry_run:=true enable_voice:=true enable_orchestrator:=false use_ssh_cdr_bridge:=true
```
Inspect live telemetry, send runtime `/grasp_prompt` orchestration commands (`orchestrate`,
`survey`, `pick_xy:<x>,<y>`, `place_xy:<x>,<y>,<z>`, `abort`), and read single-JSON metrics:
```bash
ros2 run m3pro_manipulator_cpp m3pro_ctl.py status [--watch]
ros2 run m3pro_manipulator_cpp m3pro_ctl.py grab "green block"
ros2 run m3pro_manipulator_cpp m3pro_ctl.py place
ros2 run m3pro_manipulator_cpp m3pro_ctl.py abort
ros2 run m3pro_manipulator_cpp m3pro_ctl.py metrics   # reads /tmp/m3pro_metrics.json
ros2 topic pub --once /grasp_prompt std_msgs/msg/String "{data: 'orchestrate'}"
```
Tune thresholds, kinematics, size metrics, and placement slots without recompilation in
`config/manipulator_config.yaml` and `config/ros_params.yaml`.

## Safety Gates & Hardware Assumptions
- **Aperture & multi-angle wrist-roll**: Rejects targets with `min(length, width) > gripper.max_graspable_width_m` (`kObjectTooWide`) and sweeps candidate orthogonal and diagonal wrist-roll angles around `arm5_Joint`, retrying alternate angles on stall (`supervisor.max_grasp_angle_retries`).
- **Close termination & controlled lower**: Current stall (`kStallBackoff`), stale telemetry (`kTelemetryStale`), or close timeout inhibit lifting and open at floor grasp pose (`RELEASE_ABANDON -> RELEASE_RETRACT -> ABANDONED`). Lift verification failure (`kVerifyFailed`) lowers gently with closed jaws (`LOWER_ABANDON`) before releasing.
- **Cooldown, elevated hold, & ESTOP inhibit**: Abandoned targets enter a spatial cooldown (`abandoned_cooldown_ms`, `abandoned_cooldown_radius_m`), prolonged lifted holds auto-lower after `max_elevated_hold_ms`, and `/corner_xy` auto-start is inhibited after `abort` until a new `/grasp_prompt` is received.
- **Physical provenance (ASSUMPTION / TO VERIFY)**: `m3pro_power_monitor` estimates external servo load from shared INA3221 rail voltage sag rather than isolated jaw torque (`compliant_gripper.require_fresh_telemetry` default `false`). Post-lift optical verification keeps `gripper.verify_enabled` at its YAML default until live lifted `PointCloud2` density is calibrated on hardware.

## ROS 2 Interfaces
- **Subscribed**: `/camera/color/camera_info`, `/camera/depth/camera_info`,
  `/camera/color/image_raw`, `/camera/depth/image_raw`,
  `/camera/depth_registered/points`, `/m3pro/workspace_points`, `/odom`,
  `/arm6_joints`, `/arm_joint`, `/mcu/joint_states`, `/grasp_prompt`,
  `/corner_xy`, `/m3pro/gripper_load_amps`, `/m3pro/rail_voltage_v`,
  `/m3pro/soc_current_a`, `/battery`.
- **Published**: `/joint_states`, `/m3pro/ee_pose`, `/m3pro/gripper_state`,
  `/m3pro/block_pose`, `/m3pro/block_distance_m`, `/m3pro/scene_clusters`,
  `/m3pro/grasp_status`, `/m3pro/orchestrator_status`, `/m3pro/mission_metrics`,
  `/arm6_joints`, `/cmd_vel`, `/diagnostics`.
