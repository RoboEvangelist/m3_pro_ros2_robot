# m3pro_manipulator_cpp — C++20 Arm Feedback & Arbitrary-Pose Grasping

Additive workstation ROS 2 Humble package for the Yahboom ROSMASTER M3 Pro.
Communicates with unmodified Yahboom drivers (`micro_ros_agent`, `orbbec_camera`
DaBai DCW2) over standard ROS 2 topics (`ROS_DOMAIN_ID=30`), requiring **zero**
edits on the Jetson robot.

## Key Capabilities
- **Real-time Arm & Gripper Feedback (`arm_feedback_node`)**: Zero-allocation
  C++20 KDL forward kinematics + slew-rate/hardware observer publishing
  `/joint_states` (16 URDF joints), `/m3pro/ee_pose`, `/m3pro/gripper_state`,
  TF (`base_footprint` -> `base_link` -> `camera_color_optical_frame`,
  `Gripping_tcp`), and `/diagnostics`.
- **Calibrated RGB-D 3D Block Measurement (`block_grasp_node`)**: Pre-allocated
  HSV detector + unaligned pinhole depth deprojection, MAD outlier gate, and
  2D PCA yaw/dimension estimation publishing `/m3pro/block_pose` and
  `/m3pro/block_distance_m`.
- **Arbitrary-Pose Mobile Manipulation**: 4-DOF + wrist-roll (`q5`) IK with
  self-collision & floor keep-out checks (`CollisionGuard` covering rear screen,
  chassis, front-right/rear-left LiDARs, floor, and joint limits), automatic
  `/cmd_vel` mecanum approach for out-of-reach targets, and `dry_run:=true`
  default.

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

On the workstation:
```bash
export ROS_DOMAIN_ID=30
source "$HOME/ros2_ws/install/setup.bash"
bash scripts/ws_tool.sh check
ros2 launch m3pro_manipulator_cpp m3pro_workstation.launch.py dry_run:=true
```
Inspect telemetry and trigger commands via the thin Python CLI:
```bash
ros2 run m3pro_manipulator_cpp m3pro_ctl.py status [--watch]
ros2 run m3pro_manipulator_cpp m3pro_ctl.py grab "green block"
ros2 run m3pro_manipulator_cpp m3pro_ctl.py abort
```

## ROS 2 Interfaces
- **Subscribed**: `/camera/color/camera_info`, `/camera/depth/camera_info`,
  `/camera/color/image_raw`, `/camera/depth/image_raw`, `/arm6_joints`,
  `/arm_joint`, `/mcu/joint_states`, `/grasp_prompt`, `/corner_xy`.
- **Published**: `/joint_states`, `/m3pro/ee_pose`, `/m3pro/gripper_state`,
  `/m3pro/block_pose`, `/m3pro/block_distance_m`, `/m3pro/grasp_status`,
  `/arm6_joints`, `/cmd_vel`, `/diagnostics`.
