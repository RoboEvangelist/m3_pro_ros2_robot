#!/usr/bin/env python3
"""Remote streamed Jetson bringup and readiness gate for autonomous M3 Pro grasping."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time
from typing import Optional

from arm_msgs.msg import ArmJoints
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from std_msgs.msg import String

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m3pro_ssh_transport import SshCdrBridge, build_remote_voice_and_bridge_sources

DEFAULT_WEIGHTS = "/home/jetson/MODELS/yoloworld/yolov8s-worldv2.pt"
DEFAULT_PIPER_VOICE = "/home/jetson/MODELS/tts/en/en_US-libritts-high.onnx"
_ASR_YAML = "/home/jetson/M3Pro_ws/install/largemodel/share/largemodel/config/yahboom.yaml"
DEFAULT_INIT_ARM6_WIRE = [90, 130, 0, 5, 90, 30]
DEFAULT_HOME_TIME_MS = 1800
_HOME_SETTLE_SEC = 2.4
_HOME_RETRY_SEC = 0.6
_MAX_HOME_ATTEMPTS = 3
_REMOTE_SETUP = (
    "set +u; for s in /opt/ros/humble/setup.bash /home/jetson/yahboomcar_ws/install/setup.bash "
    "/home/jetson/M3Pro_ws/install/setup.bash; do [ -f \"$s\" ] && source \"$s\"; done; "
)


def bundle_detector_2d_script(adapters_src: str, node_src: str) -> str:
  """Combine adapters + node into one in-memory script so zero files are written to robot."""
  kept_lines: list[str] = []
  skipping = False
  for line in node_src.splitlines():
    if "M3PRO_INLINE_ADAPTERS_START" in line:
      skipping = True
      continue
    if "M3PRO_INLINE_ADAPTERS_END" in line:
      skipping = False
      continue
    if skipping or line.strip() == "from __future__ import annotations":
      continue
    kept_lines.append(line)
  return adapters_src.rstrip() + "\n\n" + "\n".join(kept_lines) + "\n"


_PULSE_SETUP = (
    'export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"; '
    "pactl set-default-sink alsa_output.usb-C-Media_Electronics_Inc._USB_Audio_Device-00.analog-stereo 2>/dev/null || true; "
    "pactl set-default-source alsa_input.usb-C-Media_Electronics_Inc._USB_Audio_Device-00.mono-fallback 2>/dev/null || true; "
    "pactl set-source-mute alsa_input.usb-C-Media_Electronics_Inc._USB_Audio_Device-00.mono-fallback 0 2>/dev/null || true; "
    "pactl set-source-volume alsa_input.usb-C-Media_Electronics_Inc._USB_Audio_Device-00.mono-fallback 100% 2>/dev/null || true; "
    "pactl set-sink-mute alsa_output.usb-C-Media_Electronics_Inc._USB_Audio_Device-00.analog-stereo 0 2>/dev/null || true; "
    "pactl set-sink-volume alsa_output.usb-C-Media_Electronics_Inc._USB_Audio_Device-00.analog-stereo 95% 2>/dev/null || true; "
)


def _proc_scan_src() -> str:
  """Generate OSError-safe /proc cmdline scanner so short-lived PIDs never abort bringup."""
  return (
      "cmds = []\n"
      "for pid in os.listdir('/proc'):\n"
      "  if pid.isdigit() and pid != my_pid:\n"
      "    try: cmds.append(open(f'/proc/{pid}/cmdline', 'rb').read().replace(b'\\x00', b' ').decode('utf-8', 'replace'))\n"
      "    except OSError: pass\n")


def _remote_loop_body(bridge_cmd: str) -> str:
  """Generate signal-safe shutdown and SSH stdin/CDR lifecycle watcher for remote supervisor."""
  return f"""stop = False
def _on_sig(_s, _f):
  global stop
  stop = True
signal.signal(signal.SIGINT, _on_sig); signal.signal(signal.SIGTERM, _on_sig)
while not stop:
  if {bool(bridge_cmd)!r}:
    if bp.poll() is not None: break
    time.sleep(0.25)
  else:
    r, _, _ = select.select([sys.stdin.buffer], [], [], 0.25)
    if r and not sys.stdin.buffer.read(1): break
for sig, wait_s in ((signal.SIGINT, 2.0), (signal.SIGTERM, 1.0), (signal.SIGKILL, 0.5)):
  for p in children:
    if p.poll() is None:
      try: os.killpg(os.getpgid(p.pid), sig)
      except ProcessLookupError: pass
  for p in children:
    if p.poll() is None:
      try: p.wait(timeout=wait_s)
      except subprocess.TimeoutExpired: pass
"""


def build_remote_supervisor_script(
    ros_domain_id: int, enable_yoloworld: bool, yoloworld_weights: str, target_prompt: str,
    power_monitor_src: str, yoloworld_src: str, cloud_relay_src: str = "",
    detector_backend: str = "yoloworld", mcu_bridge_src: str = "", enable_arm_kin: bool = True,
    enable_voice: bool = False, piper_tts_src: str = "", cdr_bridge_src: str = "",
) -> str:
  """Generate an in-memory remote Python script that writes zero files to the robot."""
  setup = f"{_REMOTE_SETUP}export ROS_DOMAIN_ID={int(ros_domain_id)}; "
  cam_cmd = (setup + "exec ros2 launch orbbec_camera dabai_dcw2.launch.py "
             "enable_point_cloud:=false enable_colored_point_cloud:=true "
             "depth_registration:=true color_fps:=10 depth_fps:=10 enable_ir:=false")
  kin_cmd = setup + "exec ros2 run arm_kin kin_srv"
  pwr_cmd = setup + "exec python3 -c " + shlex.quote(power_monitor_src)
  mcu_cmd = setup + "exec python3 -c " + shlex.quote(mcu_bridge_src) if mcu_bridge_src else ""
  relay_cmd = setup + "exec python3 -c " + shlex.quote(cloud_relay_src) if cloud_relay_src else ""
  det_args = [f"-p detector_backend:={shlex.quote(detector_backend)}"]
  if yoloworld_weights: det_args.append(f"-p weights_path:={shlex.quote(yoloworld_weights)}")
  if target_prompt: det_args.append(f"-p initial_prompt:={shlex.quote(target_prompt)}")
  det_cmd = setup + "YOLO_OFFLINE=1 exec python3 -c " + shlex.quote(yoloworld_src) + " --ros-args " + " ".join(det_args)
  asr_cmd = setup + _PULSE_SETUP + f"exec env PYTHONUNBUFFERED=1 ros2 run largemodel asr --ros-args -r __node:=asr --params-file {_ASR_YAML}"
  piper_cmd = setup + _PULSE_SETUP + "exec python3 -u -c " + shlex.quote(piper_tts_src) if piper_tts_src else ""
  bridge_cmd = setup + "exec python3 -u -c " + shlex.quote(cdr_bridge_src) if cdr_bridge_src else ""
  head = (
      "import os, select, signal, subprocess, sys, time\nmy_pid, children = str(os.getpid()), []\n"
      + ("in_fd, out_fd = os.dup(0), os.dup(1); os.dup2(2, 1)\n"
         f"bp = subprocess.Popen(['bash', '-c', {bridge_cmd!r}], start_new_session=True, stdin=subprocess.DEVNULL, "
         "pass_fds=(in_fd, out_fd), env={**os.environ, 'M3PRO_CDR_IN_FD': str(in_fd), 'M3PRO_CDR_OUT_FD': str(out_fd)})\n"
         "children.append(bp); os.close(in_fd); os.close(out_fd)\n" if bridge_cmd else "")
      + _proc_scan_src()
      + "spawn = lambda c: children.append(subprocess.Popen(['bash', '-c', c], start_new_session=True, stdin=subprocess.DEVNULL))\n"
      f"if not any('dabai_dcw2' in c or 'orbbec_camera_node' in c for c in cmds): spawn({cam_cmd!r})\n"
      f"if {bool(enable_arm_kin)!r} and not any('kin_srv' in c or 'kin_ik_fk' in c for c in cmds): spawn({kin_cmd!r})\n"
      f"if {bool(mcu_cmd)!r} and not any('m3pro_mcu_bridge' in c for c in cmds): spawn({mcu_cmd!r})\n"
      f"if not any('m3pro_power_monitor' in c for c in cmds): spawn({pwr_cmd!r})\n"
      f"if {bool(relay_cmd)!r} and not any('m3pro_cloud_relay' in c for c in cmds): spawn({relay_cmd!r})\n"
      f"if {bool(enable_yoloworld)!r} and not any('m3pro_detector_2d_node' in c or 'm3pro_yoloworld_node' in c for c in cmds): spawn({det_cmd!r})\n"
      f"if {bool(enable_voice)!r} and not any('largemodel/lib/largemodel/asr' in c for c in cmds): spawn({asr_cmd!r})\n"
      f"if {bool(enable_voice and piper_cmd)!r} and not any('m3pro_piper_tts' in c for c in cmds): spawn({piper_cmd!r})\n")
  return head + _remote_loop_body(bridge_cmd)


class RobotBringupNode(Node):
  """Starts remote robot drivers via SSH stream, verifies homing, then prompts grasp."""

  def __init__(self, *, parameter_overrides=None) -> None:
    super().__init__("m3pro_robot_bringup", parameter_overrides=parameter_overrides or [])
    p = lambda n, d: self.declare_parameter(n, d).value
    self._robot_ssh = str(p("robot_ssh", os.environ.get("M3PRO_ROBOT_SSH", ""))).strip()
    self._enable_yolo = bool(p("enable_yoloworld", True))
    self._det_backend = str(p("detector_backend", "yoloworld")).strip()
    self._weights = str(p("detector_weights", str(p("yoloworld_weights", DEFAULT_WEIGHTS))))
    self._target_prompt = str(p("target_prompt", "")).strip()
    self._dry_run = bool(p("dry_run", True))
    self._auto_home = bool(p("auto_home_on_start", True))
    self._timeout_s = max(2.0, float(p("startup_timeout_sec", 35.0)))
    self._domain_id = int(p("ros_domain_id", int(os.environ.get("ROS_DOMAIN_ID", "30"))))
    self._init_wire = [int(v) for v in p("init_arm6_wire", DEFAULT_INIT_ARM6_WIRE)]
    self._init_time_ms = int(p("init_move_time_ms", DEFAULT_HOME_TIME_MS))
    self._enable_voice = bool(p("enable_voice", False))
    self._use_cdr_bridge = bool(p("use_ssh_cdr_bridge", True))
    self._piper_voice = str(p("piper_voice_path", DEFAULT_PIPER_VOICE))
    arm6_topic = str(p("arm6_topic", "/m3pro/remote_arm6_joints" if self._robot_ssh else "/arm6_joints"))
    self._ssh_proc, self._cdr_bridge = None, None
    self._has_info = self._has_sensor = self._prompt_sent = False
    self._det_ready, self._mcu_ready = not self._enable_yolo, not bool(self._robot_ssh)
    self._mcu_arm6_fwd, self._home_attempts, self._last_home_pub_s = 0, 0, 0.0
    self._home_sent_s: Optional[float] = None
    self._start_s = time.monotonic()
    self._init_ros_io(arm6_topic)
    self._start_remote_stream()
    self._timer = self.create_timer(0.2, self._tick_readiness)

  def _init_ros_io(self, arm6_topic: str) -> None:
    self._arm6_pub = self.create_publisher(ArmJoints, arm6_topic, 10)
    self._prompt_pub = self.create_publisher(String, "/grasp_prompt", 10)
    self.create_subscription(CameraInfo, "/camera/color/camera_info", lambda _m: setattr(self, "_has_info", True), qos_profile_sensor_data)
    if self._robot_ssh:
      self.create_subscription(PointCloud2, "/m3pro/workspace_points", lambda _m: setattr(self, "_has_sensor", True), 5)
    else:
      self.create_subscription(PointCloud2, "/camera/depth_registered/points", lambda _m: setattr(self, "_has_sensor", True), qos_profile_sensor_data)
      self.create_subscription(Image, "/camera/depth/image_raw", lambda _m: setattr(self, "_has_sensor", True), qos_profile_sensor_data)
    self.create_subscription(String, "/m3pro/detector_2d_status", self._on_det_status, 10)
    self.create_subscription(String, "/m3pro/mcu_bridge_status", self._on_mcu_status, 10)

  def _on_det_status(self, msg: String) -> None:
    try:
      if json.loads(msg.data).get("ready"):
        self._det_ready = True
    except ValueError:
      pass

  def _on_mcu_status(self, msg: String) -> None:
    try:
      d = json.loads(msg.data)
      if d.get("ready"):
        self._mcu_ready = True
      self._mcu_arm6_fwd = max(self._mcu_arm6_fwd, int(d.get("arm6_forwarded", 0)))
    except ValueError:
      pass

  def _start_remote_stream(self) -> None:
    if not self._robot_ssh:
      self.get_logger().info("robot_ssh empty: assuming camera and robot drivers already running.")
      return
    here = Path(__file__).resolve().parent
    read_s = lambda nm: (here / nm).read_text(encoding="utf-8")
    det_bundle = bundle_detector_2d_script(read_s("m3pro_detector_adapters.py"), read_s("m3pro_detector_2d_node.py"))
    piper_src, cdr_src = build_remote_voice_and_bridge_sources(self._piper_voice)
    script_bytes = build_remote_supervisor_script(
        self._domain_id, self._enable_yolo, self._weights, "",
        read_s("m3pro_power_monitor.py"), det_bundle,
        cloud_relay_src=read_s("m3pro_cloud_relay.py"), detector_backend=self._det_backend,
        mcu_bridge_src=read_s("m3pro_mcu_bridge.py"), enable_voice=self._enable_voice,
        piper_tts_src=piper_src if self._enable_voice else "",
        cdr_bridge_src=cdr_src if self._use_cdr_bridge else "").encode("utf-8")
    bootstrap = "import sys; n=int(sys.stdin.buffer.readline()); exec(sys.stdin.buffer.read(n).decode('utf-8'))"
    self._ssh_proc = subprocess.Popen(
        ["ssh", "-T", "-o", "BatchMode=yes", self._robot_ssh, f"python3 -u -c {shlex.quote(bootstrap)}"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE if self._use_cdr_bridge else None, start_new_session=True)
    assert self._ssh_proc.stdin is not None
    self._ssh_proc.stdin.write(f"{len(script_bytes)}\n".encode("ascii") + script_bytes)
    self._ssh_proc.stdin.flush()
    if self._use_cdr_bridge:
      self._cdr_bridge = SshCdrBridge(self, self._ssh_proc.stdin, self._ssh_proc.stdout)
    self.get_logger().info(f"Started streamed bringup on {self._robot_ssh} (backend={self._det_backend}).")

  def _publish_home_arm6(self, now_s: float) -> None:
    m = ArmJoints()
    m.joint1, m.joint2, m.joint3, m.joint4, m.joint5, m.joint6 = self._init_wire
    m.time = self._init_time_ms
    self._arm6_pub.publish(m)
    self._last_home_pub_s = now_s
    self._home_sent_s = now_s
    self._home_attempts += 1
    self.get_logger().info(
        f"Sent initial observation arm6_joints={self._init_wire} (attempt={self._home_attempts}).")

  def _tick_readiness(self) -> None:
    """Send collision-free home pose once MCU bridge connects and trigger prompt after settle."""
    if self._prompt_sent:
      return
    now_s = time.monotonic()
    timed_out = (now_s - self._start_s) >= self._timeout_s
    need_home = self._auto_home and not self._dry_run and len(self._init_wire) == 6
    if self._home_sent_s is None:
      if not need_home:
        self._home_sent_s = now_s - _HOME_SETTLE_SEC
      else:
        can_home = self._mcu_ready and (not self._robot_ssh or self._arm6_pub.get_subscription_count() >= 1)
        if not can_home and not timed_out:
          return
        self._publish_home_arm6(now_s)
    elif (need_home and self._robot_ssh and self._mcu_arm6_fwd == 0 and
          (now_s - self._last_home_pub_s) >= _HOME_RETRY_SEC and
          self._home_attempts < _MAX_HOME_ATTEMPTS):
      self._publish_home_arm6(now_s)

    sensors_ready = (
        self._has_info and self._has_sensor and self._det_ready and self._mcu_ready and
        (not self._robot_ssh or self._mcu_arm6_fwd >= 1 or not need_home))
    if (now_s - self._home_sent_s) >= _HOME_SETTLE_SEC and (sensors_ready or timed_out):
      if self._target_prompt:
        self._prompt_pub.publish(String(data=self._target_prompt))
        self.get_logger().info(f"Published target_prompt={self._target_prompt!r}.")
      self._prompt_sent = True

  def shutdown_remote(self) -> None:
    """Escalate SIGINT->SIGTERM->SIGKILL across the remote SSH process group on exit."""
    bridge, self._cdr_bridge = self._cdr_bridge, None
    if bridge is not None:
      bridge.close()
    proc, self._ssh_proc = self._ssh_proc, None
    if proc is None:
      return
    if proc.stdin is not None:
      try: proc.stdin.close()
      except OSError: pass
    for sig, wait_s in ((signal.SIGINT, 2.0), (signal.SIGTERM, 1.5), (signal.SIGKILL, 0.5)):
      if proc.poll() is not None: break
      try: os.killpg(os.getpgid(proc.pid), sig)
      except ProcessLookupError: break
      try: proc.wait(timeout=wait_s)
      except subprocess.TimeoutExpired: pass


def main() -> None:
  rclpy.init()
  node = RobotBringupNode()
  def _on_sig(_s, _f) -> None:
    node.shutdown_remote()
    raise SystemExit(0)
  signal.signal(signal.SIGTERM, _on_sig)
  try:
    rclpy.spin(node)
  except (KeyboardInterrupt, SystemExit):
    pass
  finally:
    node.shutdown_remote()
    node.destroy_node()
    if rclpy.ok():
      rclpy.shutdown()


if __name__ == "__main__":
  main()
