#!/usr/bin/env python3
"""Thin ROS 2 node: prompt + camera -> open-vocab bbox -> existing grasp path.

This is a pure transport/adapter layer. It contains NO detection, depth, IK, or
grasp logic — all of that lives in the framework-agnostic core
(`PromptTargetCoordinator`) or in the existing local Yahboom nodes downstream.

Wiring (all LAN-local):
    sub  /grasp_prompt      (std_msgs/String)  natural-language command
    sub  /camera/color/image_raw (sensor_msgs/Image)  RGB frames
    pub  /corner_xy         (std_msgs/Int16MultiArray)  [x1,y1,x2,y2] -> C++ KCF tracker
    pub  JoyState           (std_msgs/Bool=true)  enable the tracker's depth ranging

The downstream local nodes (ALM_KCF_Tracker_Node -> /pos_xyz -> arm executor ->
arm6_joints) perform tracking, depth, IK, and the actual grasp. Intent parsing
uses our local Gemma server (no cloud); detection uses a local YOLO-World model.

Run (after the LAN-only launch brings up camera + KCF tracker + arm):
    ros2 run grasp_overlay open_vocab_bbox_node \
        --ros-args -p weights_path:=/home/jetson/MODELS/yoloworld/yolov8s-worldv2.pt
    # then: ros2 topic pub --once /grasp_prompt std_msgs/String "{data: 'grab the green block'}"
"""
from __future__ import annotations

import os
from typing import List, Optional

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, Int16MultiArray, String

from grasp_overlay.adapters.color_block_detector import ColorBlockDetector
from grasp_overlay.adapters.gemma_intent import GemmaIntentParser
from grasp_overlay.adapters.yoloworld_detector import YoloWorldDetector
from grasp_overlay.core.bbox_targeting import PromptTargetCoordinator
from grasp_overlay.core.tracing import FnTracer


class OpenVocabBBoxNode(Node):
    """Wires camera + prompt topics to the coordinator; publishes the grasp seam."""

    def __init__(self) -> None:
        super().__init__("open_vocab_bbox_node")

        # ---- parameters (all overridable via --ros-args -p) -----------------
        self.declare_parameter("prompt_topic", "/grasp_prompt")
        self.declare_parameter("image_topic", "/camera/color/image_raw")
        self.declare_parameter("corner_xy_topic", "/corner_xy")
        self.declare_parameter("joystate_topic", "JoyState")
        self.declare_parameter("weights_path", "")
        self.declare_parameter("min_confidence", 0.30)
        self.declare_parameter("one_shot", True)
        self.declare_parameter("use_gemma_intent", True)
        # Detector backend: "color" (HSV, reliable for colored blocks, no weights)
        # or "yoloworld" (open-vocabulary; requires a local weights_path).
        self.declare_parameter("detector_type", "color")
        # Local Gemma server (loopback/LAN only). No cloud endpoints.
        self.declare_parameter(
            "gemma_url",
            os.environ.get("GEMMA_API_URL", "http://127.0.0.1:8080") + "/v1/chat/completions",
        )

        p = self.get_parameter
        weights_path = p("weights_path").get_parameter_value().string_value
        min_conf = p("min_confidence").get_parameter_value().double_value
        self._one_shot = p("one_shot").get_parameter_value().bool_value
        use_gemma = p("use_gemma_intent").get_parameter_value().bool_value
        gemma_url = p("gemma_url").get_parameter_value().string_value
        detector_type = p("detector_type").get_parameter_value().string_value.lower()

        # ---- build the detector adapter (swappable behind the ObjectDetector port)
        if detector_type == "yoloworld":
            if not weights_path:
                raise RuntimeError(
                    "detector_type='yoloworld' requires 'weights_path' (local .pt); "
                    "runtime download is disabled for LAN-only operation."
                )
            detector = YoloWorldDetector(weights_path, min_confidence=min_conf)
        elif detector_type == "color":
            detector = ColorBlockDetector()  # HSV, local, no weights
        else:
            raise RuntimeError(f"Unknown detector_type {detector_type!r} (use 'color' or 'yoloworld').")

        vlm = GemmaIntentParser(url=gemma_url) if use_gemma else None

        # ---- publishers (the grasp seam) ------------------------------------
        self._corner_pub = self.create_publisher(
            Int16MultiArray, p("corner_xy_topic").get_parameter_value().string_value, 1
        )
        self._joy_pub = self.create_publisher(
            Bool, p("joystate_topic").get_parameter_value().string_value, 1
        )

        # Route structured trace events to rosout (traceable by trace id).
        tracer = FnTracer(lambda ev: self.get_logger().info(ev.format()))

        self._coord = PromptTargetCoordinator(
            detector=detector,
            publish=self._publish_corner_xy,
            vlm=vlm,
            min_confidence=min_conf,
            on_log=self.get_logger().info,
            tracer=tracer,
        )

        # ---- subscriptions --------------------------------------------------
        self._bridge = None  # cv_bridge created lazily (avoids import at module load)
        self.create_subscription(
            String, p("prompt_topic").get_parameter_value().string_value,
            self._on_prompt, 10,
        )
        self.create_subscription(
            Image, p("image_topic").get_parameter_value().string_value,
            self._on_image, 10,
        )
        self.get_logger().info(
            f"open_vocab_bbox_node ready (weights={weights_path}, "
            f"gemma_intent={'on' if use_gemma else 'off'})"
        )

    # ---- transport callbacks (no logic; convert + delegate) -----------------
    def _on_prompt(self, msg: String) -> None:
        cmd_lower = msg.data.lower()
        if any(k in cmd_lower for k in ("abort", "stop", "cancel", "put down", "place")):
            self._coord.clear()
            return
        self._coord.set_command(msg.data)
        self._enable_ranging()  # tell the C++ tracker to range distance

    def _on_image(self, msg: Image) -> None:
        if self._coord.target_label is None:
            return  # no active command -> ignore frames (saves GPU/battery)
        frame = self._to_cv(msg)
        self._coord.on_image(frame, one_shot=self._one_shot)

    # ---- helpers ------------------------------------------------------------
    def _publish_corner_xy(self, corner_xy: "List[int]") -> None:
        msg = Int16MultiArray()
        msg.data = [int(v) for v in corner_xy]
        self._corner_pub.publish(msg)
        self._enable_ranging()

    def _enable_ranging(self) -> None:
        self._joy_pub.publish(Bool(data=True))

    def _to_cv(self, msg: Image):
        if self._bridge is None:
            from cv_bridge import CvBridge

            self._bridge = CvBridge()
        return self._bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")


def main(args: Optional["List[str]"] = None) -> None:
    rclpy.init(args=args)
    node = OpenVocabBBoxNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
