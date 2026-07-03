#!/usr/bin/env python3
"""Thin ROS 2 bridge: /pos_xyz (Position) -> PosInfo (AprilTagInfo).

The C++ KCF tracker publishes the tracked target as `arm_interface/Position`
on `/pos_xyz` (x,y = pixel center, z = depth in metres). The *direct-grasp*
executor `grasp.py` consumes `arm_interface/AprilTagInfo` on `PosInfo` (id, x,
y, z) and grasps the 3D point immediately — with NO image-centering requirement
(unlike `KCF_track`, whose ±10 px centering gate can't be met for a target low
in the frame, e.g. on the floor).

This node is pure transport: it copies x/y/z through and stamps a fixed id.
No algorithm logic, no Yahboom files touched — purely additive.
"""
from __future__ import annotations

from typing import List, Optional

import rclpy
from rclpy.node import Node

from arm_interface.msg import AprilTagInfo, Position


class PosToPosInfoBridge(Node):
    """Republishes the tracked 3D target so the direct-grasp node can act on it."""

    def __init__(self) -> None:
        super().__init__("pos_to_posinfo_bridge")
        self.declare_parameter("in_topic", "/pos_xyz")
        self.declare_parameter("out_topic", "PosInfo")
        self.declare_parameter("tag_id", 0)
        in_topic = self.get_parameter("in_topic").get_parameter_value().string_value
        out_topic = self.get_parameter("out_topic").get_parameter_value().string_value
        self._tag_id = self.get_parameter("tag_id").get_parameter_value().integer_value

        self._pub = self.create_publisher(AprilTagInfo, out_topic, 1)
        self.create_subscription(Position, in_topic, self._on_pos, 1)
        self.get_logger().info(f"bridge {in_topic} (Position) -> {out_topic} (AprilTagInfo)")

    def _on_pos(self, msg: Position) -> None:
        out = AprilTagInfo()
        out.id = int(self._tag_id)
        out.x = float(msg.x)   # pixel x (as grasp.py expects)
        out.y = float(msg.y)   # pixel y
        out.z = float(msg.z)   # depth (m)
        self._pub.publish(out)


def main(args: Optional["List[str]"] = None) -> None:
    rclpy.init(args=args)
    node = PosToPosInfoBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
