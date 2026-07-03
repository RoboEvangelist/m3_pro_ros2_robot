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
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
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

    # Local C++ KCF tracker: /corner_xy + camera -> /pos_xyz (reused, zero network).
    kcf_tracker = Node(
        package="M3Pro_KCF", executable="ALM_KCF_Tracker_Node", name="alm_kcf_tracker",
        output="screen",
    )

    # Local arm executor: /pos_xyz -> IK -> arm6_joints (reused, zero network).
    arm_executor = Node(
        package="largemodel_arm", executable="KCF_track", name="kcf_track_arm",
        output="screen",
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

    return LaunchDescription(args + [camera, kin, kcf_tracker, arm_executor, open_vocab])
