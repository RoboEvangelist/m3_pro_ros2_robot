#!/usr/bin/env python3
"""Jetson-local MCU bridge relaying workstation commands to boot micro_ros_agent."""
from __future__ import annotations

import json
import os
from typing import Optional

from arm_msgs.msg import ArmJoint, ArmJoints
from geometry_msgs.msg import Twist
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32, String

DEFAULT_REMOTE_ARM6_TOPIC = "/m3pro/remote_arm6_joints"
DEFAULT_LOCAL_ARM6_TOPIC = "/arm6_joints"
DEFAULT_REMOTE_ARM1_TOPIC = "/m3pro/remote_arm_joint"
DEFAULT_LOCAL_ARM1_TOPIC = "/arm_joint"
DEFAULT_REMOTE_VEL_TOPIC = "/m3pro/remote_cmd_vel"
DEFAULT_LOCAL_VEL_TOPIC = "/cmd_vel"
DEFAULT_LOCAL_BATTERY_TOPIC = "/battery"
DEFAULT_REMOTE_BATTERY_TOPIC = "/m3pro/battery"
DEFAULT_STATUS_TOPIC = "/m3pro/mcu_bridge_status"
DEFAULT_QOS_DEPTH = 10
DEFAULT_STATUS_PERIOD_SEC = 0.5
MIN_STATUS_PERIOD_SEC = 0.05


class McuBridgeNode(Node):
  """Bridges remote workstation actuation topics to local Jetson micro_ros_agent."""

  def __init__(self, *, parameter_overrides=None) -> None:
    super().__init__("m3pro_mcu_bridge", parameter_overrides=parameter_overrides or [])
    p = lambda n, d: self.declare_parameter(n, d).value
    qos = max(1, int(p("qos_depth", DEFAULT_QOS_DEPTH)))
    period_s = max(MIN_STATUS_PERIOD_SEC, float(p("status_period_sec", DEFAULT_STATUS_PERIOD_SEC)))
    remote_arm6 = str(p("remote_arm6_topic", DEFAULT_REMOTE_ARM6_TOPIC))
    local_arm6 = str(p("local_arm6_topic", DEFAULT_LOCAL_ARM6_TOPIC))
    remote_arm1 = str(p("remote_arm1_topic", DEFAULT_REMOTE_ARM1_TOPIC))
    local_arm1 = str(p("local_arm1_topic", DEFAULT_LOCAL_ARM1_TOPIC))
    remote_vel = str(p("remote_vel_topic", DEFAULT_REMOTE_VEL_TOPIC))
    local_vel = str(p("local_vel_topic", DEFAULT_LOCAL_VEL_TOPIC))
    local_batt = str(p("local_battery_topic", DEFAULT_LOCAL_BATTERY_TOPIC))
    remote_batt = str(p("remote_battery_topic", DEFAULT_REMOTE_BATTERY_TOPIC))
    status_topic = str(p("status_topic", DEFAULT_STATUS_TOPIC))

    self.arm6_forwarded = 0
    self.arm1_forwarded = 0
    self.cmd_vel_forwarded = 0
    self.latest_battery_v: Optional[float] = None

    self._arm6_pub = self.create_publisher(ArmJoints, local_arm6, qos)
    self._arm1_pub = self.create_publisher(ArmJoint, local_arm1, qos)
    self._vel_pub = self.create_publisher(Twist, local_vel, qos)
    self._batt_pub = self.create_publisher(Float32, remote_batt, qos)
    self._status_pub = self.create_publisher(String, status_topic, qos)

    self.create_subscription(ArmJoints, remote_arm6, self._on_arm6, qos)
    self.create_subscription(ArmJoint, remote_arm1, self._on_arm1, qos)
    self.create_subscription(Twist, remote_vel, self._on_vel, qos)
    self.create_subscription(Float32, local_batt, self._on_battery, qos)

    self.publish_status()
    self._timer = self.create_timer(period_s, self.publish_status)

  def _on_arm6(self, msg: ArmJoints) -> None:
    self._arm6_pub.publish(msg)
    self.arm6_forwarded += 1
    self.publish_status()

  def _on_arm1(self, msg: ArmJoint) -> None:
    self._arm1_pub.publish(msg)
    self.arm1_forwarded += 1

  def _on_vel(self, msg: Twist) -> None:
    self._vel_pub.publish(msg)
    self.cmd_vel_forwarded += 1

  def _on_battery(self, msg: Float32) -> None:
    self.latest_battery_v = float(msg.data)
    self._batt_pub.publish(msg)

  def publish_status(self) -> None:
    """Broadcast bridge readiness once local micro_ros_agent subscribes to arm and cmd_vel."""
    arm6_subs = int(self._arm6_pub.get_subscription_count())
    vel_subs = int(self._vel_pub.get_subscription_count())
    payload = {
        "ready": bool(arm6_subs >= 1 and vel_subs >= 1),
        "arm6_subscribers": arm6_subs,
        "cmd_vel_subscribers": vel_subs,
        "arm6_forwarded": self.arm6_forwarded,
        "arm1_forwarded": self.arm1_forwarded,
        "cmd_vel_forwarded": self.cmd_vel_forwarded,
        "battery_v": None if self.latest_battery_v is None else round(self.latest_battery_v, 3),
    }
    self._status_pub.publish(String(data=json.dumps(payload)))

  def stop_base_if_active(self) -> None:
    """Zero base velocity on shutdown when any Twist command was forwarded."""
    if self.cmd_vel_forwarded > 0:
      self._vel_pub.publish(Twist())


def main(args=None) -> int:
  rclpy.init(args=args)
  node = McuBridgeNode()
  try:
    rclpy.spin(node)
  except KeyboardInterrupt:
    pass
  finally:
    node.stop_base_if_active()
    node.destroy_node()
    if rclpy.ok():
      rclpy.shutdown()
  return 0


if __name__ == "__main__":
  if os.environ.get("M3PRO_SKIP_MAIN") != "1":
    raise SystemExit(main())
