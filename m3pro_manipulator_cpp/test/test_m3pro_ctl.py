#!/usr/bin/env python3
"""Unit tests for the lightweight M3 Pro Python CLI (m3pro_ctl.py)."""
from __future__ import annotations

import importlib.util
import math
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
import yaml

os.environ["ROS_DOMAIN_ID"] = "97"

import rclpy
from arm_msgs.msg import ArmJoint, ArmJoints
from geometry_msgs.msg import PoseStamped
from launch.actions import DeclareLaunchArgument, LogInfo
from launch_ros.actions import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64, Float64MultiArray, String

PKG_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = PKG_ROOT / "scripts" / "m3pro_ctl.py"
POWER_SCRIPT_PATH = PKG_ROOT / "scripts" / "m3pro_power_monitor.py"
LAUNCH_PATH = PKG_ROOT / "launch" / "m3pro_workstation.launch.py"


def _load_mod(name: str, path: Path):
  spec = importlib.util.spec_from_file_location(name, path)
  assert spec is not None and spec.loader is not None
  mod = importlib.util.module_from_spec(spec)
  sys.modules[name] = mod
  spec.loader.exec_module(mod)
  return mod


m3pro_ctl = _load_mod("m3pro_ctl", SCRIPT_PATH)
m3pro_power = _load_mod("m3pro_power_monitor", POWER_SCRIPT_PATH)
m3pro_launch = _load_mod("m3pro_workstation_launch", LAUNCH_PATH)


class TestM3ProCtl(unittest.TestCase):
  @classmethod
  def setUpClass(cls) -> None:
    if not rclpy.ok():
      rclpy.init()

  @classmethod
  def tearDownClass(cls) -> None:
    if rclpy.ok():
      rclpy.shutdown()

  def test_quat_to_rpy(self) -> None:
    r, p, y = m3pro_ctl._quat_to_rpy(0.0, 0.0, math.sin(0.25), math.cos(0.25))
    self.assertAlmostEqual(r, 0.0, places=5)
    self.assertAlmostEqual(p, 0.0, places=5)
    self.assertAlmostEqual(y, 0.5, places=5)

  def test_render_status_empty_and_populated(self) -> None:
    node = m3pro_ctl.M3ProCliNode()
    try:
      empty_txt = node.render_status()
      self.assertIn("no /joint_states received", empty_txt)
      self.assertIn("no /m3pro/ee_pose received", empty_txt)
      self.assertIn("no /m3pro/gripper_state received", empty_txt)
      self.assertIn("<none>", empty_txt)

      js = JointState()
      js.position = [0.0, 0.7, -1.5, -1.4, 0.0, -0.5]
      node._on_joints(js)

      ee = PoseStamped()
      ee.pose.position.x = 0.21
      ee.pose.position.y = 0.02
      ee.pose.position.z = 0.14
      ee.pose.orientation.w = 1.0
      node._on_ee(ee)

      grip = Float64MultiArray()
      grip.data = [142.0, -0.75, 0.75, 0.017, 0.0, 1.0]
      node._on_grip(grip)

      bp = PoseStamped()
      bp.pose.position.x = 0.35
      bp.pose.position.y = 0.05
      bp.pose.position.z = 0.03
      bp.pose.orientation.w = 1.0
      node._on_block_pose(bp)
      node._on_block_dist(Float64(data=0.355))
      node._on_status(String(data='{"state":"SUCCEEDED"}'))

      txt = node.render_status()
      self.assertIn("j1..j5 =", txt)
      self.assertIn("wire=142.0 deg", txt)
      self.assertIn("in_jaws=True", txt)
      self.assertIn("dist=0.355 m", txt)
      self.assertIn("SUCCEEDED", txt)
    finally:
      node.destroy_node()

  def test_main_status_timeout_grab_and_abort(self) -> None:
    # Ensure rclpy lifecycle handled cleanly per invocation.
    if rclpy.ok():
      rclpy.shutdown()
    rc_st = m3pro_ctl.main(["status", "--timeout", "0.05"])
    self.assertEqual(rc_st, 1)
    rc_gr = m3pro_ctl.main(["grab", "green", "block"])
    self.assertEqual(rc_gr, 0)
    rc_ab = m3pro_ctl.main(["abort"])
    self.assertEqual(rc_ab, 0)
    if not rclpy.ok():
      rclpy.init()

  def test_launch_skips_already_running_nodes(self) -> None:
    self.assertIsInstance(m3pro_launch._query_running_nodes(), set)

    all_new = m3pro_launch.select_nodes_to_launch(str(PKG_ROOT), "true", "any", running_nodes=set())
    nodes_all = [a for a in all_new if isinstance(a, Node)]
    self.assertEqual([n._Node__node_name for n in nodes_all], [
        "m3pro_robot_state_publisher", "m3pro_arm_feedback_node", "m3pro_block_grasp_node",
        "m3pro_metrics_logger"])

    partial = m3pro_launch.select_nodes_to_launch(
        str(PKG_ROOT), "true", "any",
        running_nodes={"/robot_state_publisher", "/m3pro_arm_feedback_node"})
    nodes_part = [a for a in partial if isinstance(a, Node)]
    logs_part = [a for a in partial if isinstance(a, LogInfo)]
    self.assertEqual([n._Node__node_name for n in nodes_part], ["m3pro_block_grasp_node", "m3pro_metrics_logger"])
    self.assertEqual(len(logs_part), 2)

    all_busy = m3pro_launch.select_nodes_to_launch(
        str(PKG_ROOT), "true", "any",
        running_nodes={"/m3pro_robot_state_publisher", "/m3pro_arm_feedback_node",
                       "/m3pro_block_grasp_node", "/m3pro_metrics_logger"})
    self.assertEqual([a for a in all_busy if isinstance(a, Node)], [])
    self.assertEqual(len([a for a in all_busy if isinstance(a, LogInfo)]), 4)

  def test_arm_msgs_python_type_support(self) -> None:
    msg = ArmJoints(joint1=90, joint2=130, joint3=0, joint4=5, joint5=90, joint6=30, time=1500)
    single = ArmJoint(id=6, joint=30, time=1200)
    self.assertEqual(msg.joint1, 90)
    self.assertEqual(single.id, 6)
    node = rclpy.create_node("test_arm_msgs_ts")
    try:
      pub6 = node.create_publisher(ArmJoints, "/test_arm6_ts", 10)
      pub1 = node.create_publisher(ArmJoint, "/test_arm1_ts", 10)
      pub6.publish(msg)
      pub1.publish(single)
    finally:
      node.destroy_node()

  def test_yaml_configs_and_shell_tooling(self) -> None:
    cfg_dir = PKG_ROOT / "config"
    for pat in ("*.yaml", "*.py", "*.sh"):
      for fpath in list(PKG_ROOT.rglob(pat)) + list((PKG_ROOT.parent / "scripts").glob(pat)):
        if fpath.is_file():
          self.assertNotIn("\t", fpath.read_text(encoding="utf-8"), msg=f"Tab in {fpath}")

    manip = yaml.safe_load((cfg_dir / "manipulator_config.yaml").read_text(encoding="utf-8"))
    for key in ("hand_eye", "camera", "arm", "gripper", "workspace", "base_approach",
                "detector", "compliant_gripper", "safety", "supervisor"):
      self.assertIn(key, manip)
    cg = manip["compliant_gripper"]
    self.assertGreater(cg["max_compliance_squeeze_deg"], 0.0)
    self.assertGreater(cg["max_stall_current_a"], cg["target_grip_current_a"])
    self.assertGreater(cg["rail_internal_resistance_ohm"], 0.0)
    self.assertGreaterEqual(cg["contact_confirm_samples"], 1)
    self.assertEqual(len(manip["arm"]["init_kin_deg"]), 5)
    self.assertEqual(len(manip["arm"]["lift_kin_deg"]), 5)
    ws = manip["workspace"]
    self.assertLess(ws["min_reach_r_m"], ws["sweet_spot_x_m"])
    self.assertLess(ws["sweet_spot_x_m"], ws["max_reach_r_m"])
    self.assertGreater(ws["pregrasp_z_offset_m"], ws["grasp_z_offset_m"])
    grp = manip["gripper"]
    self.assertLess(grp["open_deg"], grp["min_close_deg"])
    self.assertLessEqual(grp["min_close_deg"], grp["close_deg"])
    self.assertLessEqual(grp["close_deg"], grp["max_close_deg"])
    self.assertGreaterEqual(manip["safety"]["trajectory_interp_steps"], 5)
    self.assertGreaterEqual(manip["supervisor"]["required_consistent_samples"], 1)
    self.assertGreaterEqual(manip["detector"]["isotropic_aspect_ratio_max"], 1.0)
    self.assertGreater(manip["detector"]["upright_len_to_height_max"], 0.0)
    for cname in ("green", "yellow", "red", "blue", "orange"):
      bands = manip["detector"]["color_bands"][cname]
      self.assertGreaterEqual(len(bands), 1)
      for h0, s0, v0, h1, s1, v1 in bands:
        self.assertTrue(0 <= h0 <= h1 <= 179 and 0 <= s0 <= s1 <= 255 and 0 <= v0 <= v1 <= 255)

    rparams = yaml.safe_load((cfg_dir / "ros_params.yaml").read_text(encoding="utf-8"))
    fb_p = rparams["m3pro_arm_feedback_node"]["ros__parameters"]
    gr_p = rparams["m3pro_block_grasp_node"]["ros__parameters"]
    self.assertEqual(fb_p["arm6_topic"], gr_p["arm6_topic"])
    self.assertEqual(fb_p["arm1_topic"], gr_p["arm1_topic"])
    self.assertIn("m3pro_power_monitor", rparams)
    pm_p = rparams["m3pro_power_monitor"]["ros__parameters"]
    self.assertEqual(pm_p["gripper_load_topic"], gr_p["gripper_load_topic"])
    self.assertEqual(pm_p["rail_voltage_topic"], gr_p["rail_voltage_topic"])
    off = yaml.safe_load((cfg_dir / "offset_value.yaml").read_text(encoding="utf-8"))
    for k in ("x_offset", "y_offset", "z_offset"):
      self.assertIn(k, off)
    res = subprocess.run(
        ["bash", "-n", str(PKG_ROOT.parent / "scripts" / "ws_tool.sh")], check=False)
    self.assertEqual(res.returncode, 0)

  def test_generate_launch_description_and_config_paths(self) -> None:
    ld = m3pro_launch.generate_launch_description()
    decl_names = {e.name for e in ld.entities if isinstance(e, DeclareLaunchArgument)}
    self.assertTrue({"dry_run", "target_color"}.issubset(decl_names))
    nodes = [a for a in m3pro_launch.select_nodes_to_launch(
        str(PKG_ROOT), "true", "blue", running_nodes=set()) if isinstance(a, Node)]
    self.assertEqual(len(nodes), 4)
    for fname in ("M3Pro.urdf", "offset_value.yaml", "manipulator_config.yaml", "ros_params.yaml"):
      fpath = PKG_ROOT / "config" / fname
      self.assertTrue(fpath.is_file() and fpath.stat().st_size > 0, msg=f"Missing {fpath}")

  def test_metrics_cli_reads_json_or_misses_cleanly(self) -> None:
    if rclpy.ok(): rclpy.shutdown()
    with tempfile.TemporaryDirectory() as tmpd:
      jp = Path(tmpd) / "m3pro_metrics.json"
      self.assertEqual(m3pro_ctl.main(["metrics", "--path", str(jp), "--timeout", "0.05"]), 1)
      jp.write_text('{"mission_completion":{"picked":2,"targets_total":3,"rate":0.6667,"outcomes":{"picked":2,"skipped":1,"fault":0,"estop":0}},"grasp_attempts":{"total":3,"per_picked_object":1.5,"angle_retries":1,"approach_retries":0},"planning_time_us":{"detections":5,"mean":120.0,"p95":150.0,"max":160.0},"entropy_bits":{"outcome_shannon":0.918,"detection_binary_mean":0.2,"pose_spread_mm_mean":1.8},"energy_joules":{"mission_total_j":450.0,"mission_total_wh":0.125,"per_grasp_attempt_j":150.0,"per_picked_object_j":225.0}}', encoding="utf-8")
      self.assertEqual(m3pro_ctl.main(["metrics", "--path", str(jp)]), 0)
      self.assertEqual(m3pro_ctl.main(["metrics", "--path", str(jp), "--json"]), 0)
      rendered = m3pro_ctl.format_metrics_summary({
          "quality_and_repeatability": {"detection_precision": 1.0, "detection_recall": 1.0, "grasping_precision": 0.5, "grasping_recall": 0.5, "grasping_correctness": 1.0, "pose_spread_mm_max": 2.0, "plan_us_std": 5.0},
          "speed_and_bottlenecks": {"bottleneck_stage": "base_approach", "bottleneck_share": 0.7, "pick_cycle_mean_s": 8.0},
          "safety": {"safety_vetoes_total": 1, "lift_overloads": 0, "command_conflicts": 0, "peripheral_lidar_intrusions": 2},
      })
      for tok in ("Quality", "Bottleneck", "Safety", "base_approach", "lidar_intrusions=2"):
        self.assertIn(tok, rendered)
    if not rclpy.ok(): rclpy.init()

  def test_cli_live_status_roundtrip_and_prompt_delivery(self) -> None:
    with tempfile.NamedTemporaryFile(delete=False) as tf:
      prompt_out = Path(tf.name)
    prompt_out.unlink(missing_ok=True)
    peer_code = (
        "import pathlib, rclpy, time\n"
        "from geometry_msgs.msg import PoseStamped\n"
        "from sensor_msgs.msg import JointState\n"
        "from std_msgs.msg import Float64, Float64MultiArray, String\n"
        f"out = pathlib.Path({str(prompt_out)!r})\n"
        "rclpy.init()\n"
        "n = rclpy.create_node('test_ctl_peer')\n"
        "n.create_subscription(String, '/grasp_prompt', lambda m: out.write_text(m.data), 10)\n"
        "pj = n.create_publisher(JointState, '/joint_states', 10)\n"
        "pe = n.create_publisher(PoseStamped, '/m3pro/ee_pose', 10)\n"
        "pg = n.create_publisher(Float64MultiArray, '/m3pro/gripper_state', 10)\n"
        "pb = n.create_publisher(PoseStamped, '/m3pro/block_pose', 10)\n"
        "pd = n.create_publisher(Float64, '/m3pro/block_distance_m', 10)\n"
        "js = JointState(); js.position = [0.0, 0.7, -1.5, -1.4, 0.0, 0.0]\n"
        "ee = PoseStamped(); ee.pose.position.x = 0.16; ee.pose.orientation.w = 1.0\n"
        "gr = Float64MultiArray(); gr.data = [30.0, 0.0, 0.0, 0.068, 0.0, 0.0]\n"
        "bp = PoseStamped(); bp.pose.position.x = 0.24; bp.pose.orientation.w = 1.0\n"
        "t0 = time.monotonic()\n"
        "while rclpy.ok() and time.monotonic() - t0 < 6.0:\n"
        "  pj.publish(js); pe.publish(ee); pg.publish(gr); pb.publish(bp); pd.publish(Float64(data=0.25))\n"
        "  rclpy.spin_once(n, timeout_sec=0.05)\n"
        "n.destroy_node(); rclpy.shutdown()\n")
    if rclpy.ok():
      rclpy.shutdown()
    env = dict(os.environ, ROS_DOMAIN_ID="97")
    proc = subprocess.Popen([sys.executable, "-c", peer_code], env=env)
    try:
      self.assertEqual(m3pro_ctl.main(["status", "--timeout", "3.0"]), 0)
      self.assertEqual(m3pro_ctl.main(["grab", "blue", "cylinder"]), 0)
      deadline = time.monotonic() + 2.0
      while not prompt_out.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
      self.assertTrue(prompt_out.exists())
      self.assertEqual(prompt_out.read_text(encoding="utf-8"), "blue cylinder")
    finally:
      proc.terminate()
      proc.wait(timeout=3)
      prompt_out.unlink(missing_ok=True)
      if not rclpy.ok():
        rclpy.init()

  def test_power_monitor_estimator_and_ros_node(self) -> None:
    est = m3pro_power.RailLoadEstimator(
        rail_resistance_ohm=0.14, baseline_alpha=0.05, freeze_delta_v=0.018, load_ema_alpha=0.5)
    # Idle calibration followed by a SoC current spike (0.7 -> 1.4 A, -98 mV): load must stay ~0 A.
    est.update(11000.0, 700.0)
    _, _, load_soc = est.update(10902.0, 1400.0)
    self.assertAlmostEqual(load_soc, 0.0, places=3)
    # Pure 42 mV servo sag at constant SoC current -> 0.30 A raw -> >0.14 A EMA on first step.
    for _ in range(4):
      _, _, load_servo = est.update(10958.0, 700.0)
    self.assertGreater(load_servo, 0.25)

    with tempfile.TemporaryDirectory() as tmpd:
      vp, cp = Path(tmpd) / "in1_input", Path(tmpd) / "curr1_input"
      vp.write_text("11000\n", encoding="utf-8")
      cp.write_text("700\n", encoding="utf-8")
      from rclpy.parameter import Parameter
      node = m3pro_power.PowerMonitorNode(parameter_overrides=[
          Parameter("hwmon_voltage_mv_path", value=str(vp)),
          Parameter("hwmon_current_ma_path", value=str(cp)),
      ])
      from std_msgs.msg import Float32 as F32
      rx = []
      sub_node = rclpy.create_node("pwr_sub_tmp")
      sub_node.create_subscription(F32, "/m3pro/gripper_load_amps", lambda m: rx.append(m.data), 10)
      try:
        self.assertTrue(node.sample_and_publish_once())
        vp.write_text("10950\n", encoding="utf-8")
        for _ in range(3):
          self.assertTrue(node.sample_and_publish_once())
          rclpy.spin_once(sub_node, timeout_sec=0.05)
        self.assertTrue(any(v > 0.2 for v in rx))
      finally:
        sub_node.destroy_node()
        node.destroy_node()


if __name__ == "__main__":
  unittest.main()
