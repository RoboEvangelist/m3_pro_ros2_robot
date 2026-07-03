#!/usr/bin/env python3
"""LAN-only grasp bring-up — replaces largemodel_control.launch.py.

Brings up ONLY local, no-data-leaves-the-LAN nodes:

  * orbbec_camera  (dabai_dcw2)         -> /camera/color/image_raw, /camera/depth/image_raw
  * arm_kin        kin_srv              -> get_kinemarics IK/FK service
  * M3Pro_KCF      ALM_KCF_Tracker_Node -> consumes /corner_xy, publishes /pos_xyz, /cmd_vel
  * largemodel_arm KCF_track            -> consumes /pos_xyz, drives arm6_joints via IK
  * grasp_overlay  open_vocab_bbox_node -> local Gemma intent + local YOLO-World -> /corner_xy

Deliberately EXCLUDED (these phone out to cloud providers — Aliyun DashScope,
Baidu, Dify — and are replaced by our local Gemma/Piper stack):
    largemodel model_service, largemodel asr, largemodel action_service

The micro-ROS agent / arm serial driver is assumed already running (autostart).
Set the local Gemma server address before launching:
    export GEMMA_API_URL=http://<lan-ip-of-model-server>:8080

Usage:
    ros2 launch grasp_overlay grasp_lan.launch.py \
        weights_path:=/home/jetson/MODELS/yoloworld/yolov8s-worldv2.pt
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    weights_path = LaunchConfiguration("weights_path")
    min_confidence = LaunchConfiguration("min_confidence")
    use_gemma_intent = LaunchConfiguration("use_gemma_intent")
    detector_type = LaunchConfiguration("detector_type")

    args = [
        DeclareLaunchArgument(
            "detector_type", default_value="color",
            description="'color' (HSV, reliable for colored blocks, no weights) or 'yoloworld'.",
        ),
        DeclareLaunchArgument(
            "weights_path", default_value="",
            description="Local YOLO-World .pt (required only when detector_type=yoloworld).",
        ),
        DeclareLaunchArgument("min_confidence", default_value="0.30"),
        DeclareLaunchArgument("use_gemma_intent", default_value="true"),
        DeclareLaunchArgument(
            "arm_mode", default_value="direct",
            description="'direct' (grasp.py + bridge), 'kcf' (center-then-grasp), or 'base_fixed' (tf2 deprojection).",
        ),
        DeclareLaunchArgument(
            "dry_run", default_value="true",
            description="base_fixed only: log target + IK without moving the arm.",
        ),
    ]

    # Local depth camera (reused, hardware-only, no network).
    camera = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            os.path.join(get_package_share_directory("orbbec_camera"), "launch"),
            "/dabai_dcw2.launch.py",
        ])
    )

    # Local inverse/forward kinematics service (reused, pure compute).
    kin = Node(package="arm_kin", executable="kin_srv", name="kin_ik_fk")

    arm_mode = LaunchConfiguration("arm_mode")
    _uses_kcf = PythonExpression(["'", arm_mode, "' in ('kcf', 'direct')"])
    _is_direct = PythonExpression(["'", arm_mode, "' == 'direct'"])
    _is_kcf = PythonExpression(["'", arm_mode, "' == 'kcf'"])
    _is_base_fixed = PythonExpression(["'", arm_mode, "' == 'base_fixed'"])

    # Local C++ KCF tracker: /corner_xy + camera -> /pos_xyz (kcf/direct modes only).
    kcf_tracker = Node(
        package="M3Pro_KCF", executable="ALM_KCF_Tracker_Node", name="alm_kcf_tracker",
        output="screen", condition=IfCondition(_uses_kcf),
    )

    # Arm executor (all reuse Yahboom nodes UNMODIFIED):
    #   arm_mode=direct     : bridge (/pos_xyz -> PosInfo) + grasp.py (direct 3D grasp).
    #   arm_mode=kcf        : KCF_track (center-then-grasp; needs target near image centre).
    #   arm_mode=base_fixed : our tf2 deprojection executor (correct for the base-fixed
    #                         camera; grasp anywhere the camera sees + arm can reach).
    bridge = Node(
        package="grasp_overlay", executable="pos_to_posinfo_bridge", name="pos_to_posinfo_bridge",
        output="screen", condition=IfCondition(_is_direct),
    )
    arm_direct = Node(
        package="largemodel_arm", executable="grasp", name="grasp_arm", output="screen",
        condition=IfCondition(_is_direct),
    )
    arm_kcf = Node(
        package="largemodel_arm", executable="KCF_track", name="kcf_track_arm", output="screen",
        condition=IfCondition(_is_kcf),
    )
    # base_fixed: URDF-derived static base_link->camera_link (calibration knob) + tf2 executor.
    static_cam = Node(
        package="tf2_ros", executable="static_transform_publisher", name="base_to_camera_link",
        arguments=["--x", "0.091", "--y", "0.0002", "--z", "0.093",
                   "--roll", "1.5708", "--pitch", "0", "--yaw", "0",
                   "--frame-id", "base_link", "--child-frame-id", "camera_link"],
        condition=IfCondition(_is_base_fixed),
    )
    arm_base_fixed = Node(
        package="grasp_overlay", executable="fixed_camera_grasp_executor",
        name="fixed_camera_grasp_executor", output="screen",
        parameters=[{"dry_run": LaunchConfiguration("dry_run")}],
        condition=IfCondition(_is_base_fixed),
    )

    # Our new local node: prompt + camera -> open-vocab bbox -> /corner_xy.
    open_vocab = Node(
        package="grasp_overlay", executable="open_vocab_bbox_node", name="open_vocab_bbox_node",
        output="screen",
        parameters=[{
            "detector_type": detector_type,
            "weights_path": weights_path,
            "min_confidence": min_confidence,
            "use_gemma_intent": use_gemma_intent,
        }],
    )

    return LaunchDescription(
        args + [camera, kin, kcf_tracker, bridge, arm_direct, arm_kcf,
                static_cam, arm_base_fixed, open_vocab]
    )
