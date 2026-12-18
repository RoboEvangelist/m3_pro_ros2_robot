#!/usr/bin/env python3
"""Binary CDR stdio framing codec and workstation SSH ROS 2 topic bridge."""
from __future__ import annotations

import importlib
import queue
import struct
import threading
from typing import Optional

MAGIC = b"M3PR"
_HDR = struct.Struct("<4sHI")
MAX_TOPIC_BYTES = 512
MAX_FRAME_BYTES = 4 * 1024 * 1024

ROBOT_TO_WS_SPECS = (
    ("/m3pro/workspace_points", "sensor_msgs.msg", "PointCloud2", 0.0, False),
    ("/camera/color/camera_info", "sensor_msgs.msg", "CameraInfo", 1.0, True),
    ("/camera/depth/camera_info", "sensor_msgs.msg", "CameraInfo", 1.0, True),
    ("/m3pro/voice_rgb_image", "sensor_msgs.msg", "Image", 0.5, True),
    ("/corner_xy", "std_msgs.msg", "Int16MultiArray", 0.0, False),
    ("/asr", "std_msgs.msg", "String", 0.0, False),
    ("/wakeup", "std_msgs.msg", "Bool", 0.0, False),
    ("/m3pro/detector_2d_status", "std_msgs.msg", "String", 0.0, False),
    ("/m3pro/mcu_bridge_status", "std_msgs.msg", "String", 0.0, False),
    ("/m3pro/gripper_load_amps", "std_msgs.msg", "Float32", 0.0, False),
    ("/m3pro/rail_voltage_v", "std_msgs.msg", "Float32", 0.0, False),
    ("/m3pro/soc_current_a", "std_msgs.msg", "Float32", 0.0, False),
    ("/m3pro/battery", "std_msgs.msg", "Float32", 0.0, False),
    ("/odom", "nav_msgs.msg", "Odometry", 0.05, False),
)
WS_TO_ROBOT_SPECS = (
    ("/m3pro/remote_arm6_joints", "arm_msgs.msg", "ArmJoints"),
    ("/m3pro/remote_arm_joint", "arm_msgs.msg", "ArmJoint"),
    ("/m3pro/remote_cmd_vel", "geometry_msgs.msg", "Twist"),
    ("/grasp_prompt", "std_msgs.msg", "String"),
    ("/m3pro/grasp_status", "std_msgs.msg", "String"),
    ("/m3pro/tts_say", "std_msgs.msg", "String"),
)


def pack_cdr_frame(topic: str, cdr_bytes: bytes) -> bytes:
  """Encode one (topic, cdr_bytes) packet with MAGIC header and bounds check."""
  topic_b = topic.encode("utf-8")
  if not (1 <= len(topic_b) <= MAX_TOPIC_BYTES) or len(cdr_bytes) > MAX_FRAME_BYTES:
    raise ValueError(f"Frame out of bounds: topic={len(topic_b)} payload={len(cdr_bytes)}")
  return _HDR.pack(MAGIC, len(topic_b), len(cdr_bytes)) + topic_b + cdr_bytes


class CdrStreamDecoder:
  """Incremental binary CDR frame decoder with stray-byte resynchronization."""

  def __init__(self) -> None:
    self._buf = bytearray()

  def feed(self, chunk: bytes) -> list[tuple[str, bytes]]:
    """Consume incoming chunk and return all complete (topic, cdr_bytes) frames."""
    if chunk:
      self._buf.extend(chunk)
    frames: list[tuple[str, bytes]] = []
    while True:
      idx = self._buf.find(MAGIC)
      if idx < 0:
        if len(self._buf) > len(MAGIC) - 1:
          del self._buf[:-(len(MAGIC) - 1)]
        break
      if idx > 0:
        del self._buf[:idx]
      if len(self._buf) < _HDR.size:
        break
      _, tlen, plen = _HDR.unpack_from(self._buf, 0)
      if not (1 <= tlen <= MAX_TOPIC_BYTES) or plen > MAX_FRAME_BYTES:
        del self._buf[:1]
        continue
      total = _HDR.size + tlen + plen
      if len(self._buf) < total:
        break
      topic = self._buf[_HDR.size:_HDR.size + tlen].decode("utf-8", "replace")
      frames.append((topic, bytes(self._buf[_HDR.size + tlen:total])))
      del self._buf[:total]
    return frames


class SshCdrBridge:
  """Acyclic ROS 2 topic CDR bridge attached to SSH stdin/stdout streams."""

  def __init__(
      self, node, write_stream, read_stream, *,
      tx_specs=WS_TO_ROBOT_SPECS, rx_specs=ROBOT_TO_WS_SPECS, rx_period_s: float = 0.01,
  ) -> None:
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from rclpy.serialization import deserialize_message, serialize_message
    self._node, self._ser, self._deser = node, serialize_message, deserialize_message
    self._w_stream, self._r_stream = write_stream, read_stream
    self._w_lock, self._closed = threading.Lock(), False
    self._rx_q: queue.Queue = queue.Queue(maxsize=256)
    self._rx_pubs, self._rx_types = {}, {}
    rel_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
    if self._r_stream is not None:
      for topic, mod_name, cls_name, *_rest in rx_specs:
        msg_cls = getattr(importlib.import_module(mod_name), cls_name)
        self._rx_pubs[topic] = node.create_publisher(msg_cls, topic, rel_qos)
        self._rx_types[topic] = msg_cls
      self._timer = node.create_timer(rx_period_s, self._drain_rx)
      self._reader = threading.Thread(target=self._read_loop, daemon=True)
      self._reader.start()
    if self._w_stream is not None:
      for topic, mod_name, cls_name in tx_specs:
        msg_cls = getattr(importlib.import_module(mod_name), cls_name)
        node.create_subscription(msg_cls, topic, lambda m, t=topic: self._on_tx_msg(t, m), rel_qos)

  def _on_tx_msg(self, topic: str, msg) -> None:
    if self._closed or self._w_stream is None:
      return
    frame = pack_cdr_frame(topic, bytes(self._ser(msg)))
    with self._w_lock:
      try:
        self._w_stream.write(frame)
        self._w_stream.flush()
      except (OSError, ValueError):
        self._closed = True

  def _read_loop(self) -> None:
    if self._r_stream is None:
      return
    dec = CdrStreamDecoder()
    read_fn = getattr(self._r_stream, "read1", None) or self._r_stream.read
    while not self._closed and self._r_stream is not None:
      try:
        chunk = read_fn(65536)
      except (OSError, ValueError):
        break
      if not chunk:
        break
      for frame in dec.feed(chunk):
        if self._rx_q.full():
          try: self._rx_q.get_nowait()
          except queue.Empty: pass
        try: self._rx_q.put_nowait(frame)
        except queue.Full: pass

  def _drain_rx(self) -> None:
    for _ in range(64):
      try:
        topic, payload = self._rx_q.get_nowait()
      except queue.Empty:
        break
      pub = self._rx_pubs.get(topic)
      msg_cls = self._rx_types.get(topic)
      if pub is not None and msg_cls is not None:
        pub.publish(self._deser(payload, msg_cls))

  def close(self) -> None:
    """Stop TX writes and close the reader stream without raising on shutdown."""
    self._closed = True
    for s in (self._r_stream, self._w_stream):
      if s is not None:
        try: s.close()
        except OSError: pass


_PIPER_NODE_BODY = """class PiperNode(Node):
  def __init__(self):
    super().__init__('m3pro_piper_tts')
    self._q, self._lock, self._proc, self._epoch = queue.Queue(), threading.Lock(), None, 0
    self._voice = piper.PiperVoice.load(VOICE_PATH, config_path=VOICE_PATH + '.json', use_cuda=False)
    self._player = shutil.which('paplay') or shutil.which('aplay')
    self.create_subscription(String, '/m3pro/tts_say', self._on_tts, 10)
    self.create_subscription(Bool, '/wakeup', self._on_barge, 10)
    self.create_subscription(Bool, '/record_status', self._on_barge, 10)
    self.get_logger().info(f'm3pro_piper_tts ready (player={self._player})')
    threading.Thread(target=self._run, daemon=True).start()
  def _on_tts(self, msg):
    if msg.data.strip():
      with self._lock: self._q.put((self._epoch, msg.data.strip()))
  def _on_barge(self, msg):
    if not msg.data: return
    with self._lock:
      self._epoch += 1
      if self._proc is not None and self._proc.poll() is None:
        try: self._proc.terminate()
        except OSError: pass
  def _run(self):
    while rclpy.ok():
      ep, txt = self._q.get()
      if ep != self._epoch or not self._player: continue
      with wave.open(WAV_PATH, 'wb') as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(self._voice.config.sample_rate)
        self._voice.synthesize(txt, wf)
      with self._lock:
        if ep != self._epoch: continue
        self._proc = subprocess.Popen([self._player, WAV_PATH], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
      self._proc.wait()
rclpy.init(); n = PiperNode()
try: rclpy.spin(n)
except KeyboardInterrupt: pass
finally: n.destroy_node(); rclpy.shutdown()
"""


def _build_piper_tts_src(piper_voice_path: str) -> str:
  """Generate in-memory Jetson Piper TTS subscriber script with wake barge-in."""
  return (
      f"import os, piper, queue, rclpy, shutil, subprocess, threading, wave\n"
      f"from rclpy.node import Node\nfrom std_msgs.msg import Bool, String\n"
      f"VOICE_PATH, WAV_PATH = {piper_voice_path!r}, '/tmp/m3pro_piper_out.wav'\n"
      + _PIPER_NODE_BODY)


def _remote_cdr_loop_src() -> str:
  """Generate stdio CDR framing read/write helpers for Jetson child script."""
  return f"""import importlib, os, queue, rclpy, signal, struct, threading, time
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.serialization import deserialize_message, serialize_message
MAGIC, HDR = {MAGIC!r}, struct.Struct('<4sHI')
in_f = os.fdopen(int(os.environ['M3PRO_CDR_IN_FD']), 'rb', buffering=0)
out_f = os.fdopen(int(os.environ['M3PRO_CDR_OUT_FD']), 'wb', buffering=0)
w_lock, last_ts, rx_q = threading.Lock(), {{}}, queue.Queue(maxsize=256)
def send_frame(topic, msg, min_dt):
  now = time.monotonic()
  if min_dt > 0.0 and (now - last_ts.get(topic, 0.0)) < min_dt: return
  last_ts[topic] = now
  tb, pb = topic.encode('utf-8'), bytes(serialize_message(msg))
  with w_lock: out_f.write(HDR.pack(MAGIC, len(tb), len(pb)) + tb + pb); out_f.flush()
def read_loop():
  buf = bytearray()
  while (ch := in_f.read(65536)):
    buf.extend(ch)
    while True:
      i = buf.find(MAGIC)
      if i < 0: del buf[:-3]; break
      if i > 0: del buf[:i]
      if len(buf) < HDR.size: break
      _, tl, pl = HDR.unpack_from(buf, 0)
      if not (1 <= tl <= {MAX_TOPIC_BYTES}) or pl > {MAX_FRAME_BYTES}: del buf[:1]; continue
      if len(buf) < HDR.size + tl + pl: break
      try: rx_q.put_nowait((buf[HDR.size:HDR.size + tl].decode('utf-8', 'replace'), bytes(buf[HDR.size + tl:HDR.size + tl + pl])))
      except queue.Full: pass
      del buf[:HDR.size + tl + pl]
  os.kill(os.getpid(), signal.SIGTERM)
"""


def _build_remote_cdr_bridge_src() -> str:
  """Generate complete standalone Jetson binary CDR stdio bridge script."""
  node_src = f"""rclpy.init(); n = Node('m3pro_remote_cdr_bridge')
rel = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
pubs = {{t: (n.create_publisher(getattr(importlib.import_module(m), c), t, rel), getattr(importlib.import_module(m), c)) for t, m, c in {WS_TO_ROBOT_SPECS!r}}}
for t, m, c, dt, sens in {ROBOT_TO_WS_SPECS!r}:
  cls = getattr(importlib.import_module(m), c)
  n.create_subscription(cls, '/camera/color/image_raw' if t == '/m3pro/voice_rgb_image' else t, lambda msg, tt=t, md=dt: send_frame(tt, msg, md), qos_profile_sensor_data if sens else rel)
def drain():
  for _ in range(64):
    try: t, p = rx_q.get_nowait()
    except queue.Empty: break
    if t in pubs: pubs[t][0].publish(deserialize_message(p, pubs[t][1]))
n.create_timer(0.01, drain); threading.Thread(target=read_loop, daemon=True).start()
try: rclpy.spin(n)
except KeyboardInterrupt: pass
finally: n.destroy_node(); rclpy.shutdown()
"""
  return _remote_cdr_loop_src() + node_src


def build_remote_voice_and_bridge_sources(piper_voice_path: str) -> tuple[str, str]:
  """Return (piper_tts_node_src, remote_cdr_bridge_src) for zero-file Jetson streaming."""
  return _build_piper_tts_src(piper_voice_path), _build_remote_cdr_bridge_src()

