#!/usr/bin/env python3
"""50 Hz Jetson INA3221 rail-voltage & SoC-compensated servo load estimator."""
from __future__ import annotations

import os
from typing import Optional

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32

MILLI_TO_UNIT = 0.001
MIN_RATE_HZ = 1.0
MAX_UPWARD_ALPHA = 0.25


def read_hwmon_float(path: str) -> Optional[float]:
  """Read numeric sysfs hwmon sample safely without raising on missing sysfs."""
  try:
    with open(path, "r", encoding="utf-8") as fh:
      return float(fh.read().strip())
  except (OSError, ValueError):
    return None


class RailLoadEstimator:
  """Isolates external servo/motor current by cancelling Jetson SoC rail sag."""

  def __init__(
      self,
      rail_resistance_ohm: float = 0.14,
      baseline_alpha: float = 0.03,
      freeze_delta_v: float = 0.007,
      max_freeze_ticks: int = 100,
      load_ema_alpha: float = 0.35,
  ) -> None:
    self.rail_resistance_ohm = max(1e-3, float(rail_resistance_ohm))
    self.baseline_alpha = max(1e-4, min(1.0, float(baseline_alpha)))
    self.freeze_delta_v = max(0.0, float(freeze_delta_v))
    self.max_freeze_ticks = max(1, int(max_freeze_ticks))
    self.load_ema_alpha = max(0.01, min(1.0, float(load_ema_alpha)))
    self.baseline_v: Optional[float] = None
    self.load_ema_a: float = 0.0
    self._freeze_ticks: int = 0

  def update(self, voltage_mv: float, soc_current_ma: float) -> tuple[float, float, float]:
    """Return (rail_v, soc_a, estimated_external_load_a) from raw INA3221 counts."""
    # Add resistive drop (R_rail * I_soc) so compute current spikes do not mimic servo sag.
    rail_v = float(voltage_mv) * MILLI_TO_UNIT
    soc_a = max(0.0, float(soc_current_ma) * MILLI_TO_UNIT)
    v_comp = rail_v + self.rail_resistance_ohm * soc_a

    if self.baseline_v is None:
      self.baseline_v = v_comp
      self.load_ema_a = 0.0
      return rail_v, soc_a, 0.0

    # Freeze idle baseline drift once compensated voltage drops beyond freeze_delta_v under load.
    sag_v = self.baseline_v - v_comp
    if v_comp >= self.baseline_v:
      self.baseline_v += MAX_UPWARD_ALPHA * (v_comp - self.baseline_v)
      self._freeze_ticks = 0
    elif sag_v < self.freeze_delta_v:
      self.baseline_v += self.baseline_alpha * (v_comp - self.baseline_v)
      self._freeze_ticks = 0
    else:
      self._freeze_ticks += 1
      if self._freeze_ticks > self.max_freeze_ticks:
        self.baseline_v += self.baseline_alpha * (v_comp - self.baseline_v)

    inst_load_a = max(0.0, (self.baseline_v - v_comp) / self.rail_resistance_ohm)
    self.load_ema_a = (
        self.load_ema_alpha * inst_load_a + (1.0 - self.load_ema_alpha) * self.load_ema_a)
    return rail_v, soc_a, self.load_ema_a


class PowerMonitorNode(Node):
  """Publishes /m3pro/rail_voltage_v, /m3pro/soc_current_a, and /m3pro/gripper_load_amps."""

  def __init__(self, *, parameter_overrides=None) -> None:
    super().__init__("m3pro_power_monitor", parameter_overrides=parameter_overrides or [])
    rate_hz = max(MIN_RATE_HZ, float(self.declare_parameter("publish_rate_hz", 50.0).value))
    self._v_path = str(self.declare_parameter(
        "hwmon_voltage_mv_path", "/sys/class/hwmon/hwmon1/in1_input").value)
    self._c_path = str(self.declare_parameter(
        "hwmon_current_ma_path", "/sys/class/hwmon/hwmon1/curr1_input").value)
    r_ohm = float(self.declare_parameter("rail_internal_resistance_ohm", 0.14).value)
    b_alpha = float(self.declare_parameter("baseline_tracking_alpha", 0.03).value)
    freeze_dv = float(self.declare_parameter("baseline_freeze_delta_v", 0.007).value)
    max_freeze_sec = float(self.declare_parameter("baseline_max_freeze_sec", 0.9).value)
    ema_alpha = float(self.declare_parameter("load_ema_alpha", 0.35).value)
    rail_topic = str(self.declare_parameter("rail_voltage_topic", "/m3pro/rail_voltage_v").value)
    soc_topic = str(self.declare_parameter("soc_current_topic", "/m3pro/soc_current_a").value)
    load_topic = str(self.declare_parameter("gripper_load_topic", "/m3pro/gripper_load_amps").value)

    self.estimator = RailLoadEstimator(
        r_ohm, b_alpha, freeze_dv, max(1, int(round(max_freeze_sec * rate_hz))), ema_alpha)
    self._rail_pub = self.create_publisher(Float32, rail_topic, 10)
    self._soc_pub = self.create_publisher(Float32, soc_topic, 10)
    self._load_pub = self.create_publisher(Float32, load_topic, 10)
    self._warned_missing = False
    self._timer = self.create_timer(1.0 / rate_hz, self.sample_and_publish_once)

  def sample_and_publish_once(self) -> bool:
    """Sample sysfs power sensors once and publish compensated rail & load topics."""
    v_mv = read_hwmon_float(self._v_path)
    c_ma = read_hwmon_float(self._c_path)
    if v_mv is None or c_ma is None:
      if not self._warned_missing:
        self._warned_missing = True
        self.get_logger().warning(f"INA3221 hwmon unavailable at {self._v_path}; waiting.")
      return False
    rail_v, soc_a, load_a = self.estimator.update(v_mv, c_ma)
    self._soc_pub.publish(Float32(data=float(soc_a)))
    self._rail_pub.publish(Float32(data=float(rail_v)))
    self._load_pub.publish(Float32(data=float(load_a)))
    return True


def main(args=None) -> int:
  rclpy.init(args=args)
  node = PowerMonitorNode()
  try:
    rclpy.spin(node)
  except KeyboardInterrupt:
    pass
  finally:
    node.destroy_node()
    if rclpy.ok():
      rclpy.shutdown()
  return 0


if __name__ == "__main__":
  if os.environ.get("M3PRO_SKIP_MAIN") != "1":
    raise SystemExit(main())
