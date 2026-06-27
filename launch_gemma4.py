#!/usr/bin/env python3
"""
Launch the Yahboom largemodel node with Gemma 4 multimodal overlay active.
Original files in ~/M3Pro_ws/src/largemodel/ are never modified.

Usage:
  python3 ~/gemma4_overlay/launch_gemma4.py
"""
import os, subprocess

OVERLAY_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE = os.path.expanduser("~/M3Pro_ws")
IMAGE_PATH = os.path.expanduser("~/M3Pro_ws/src/largemodel/largemodel/seewhat.png")

env = os.environ.copy()
env["PYTHONPATH"] = OVERLAY_DIR + ":" + env.get("PYTHONPATH", "")
env["SEEWHAT_IMAGE_PATH"] = IMAGE_PATH
env.setdefault("GEMMA_API_URL", "http://127.0.0.1:18080")
env.setdefault("GEMMA_MODEL", "local-gemma")

print("=" * 50)
print(" Gemma 4 Multimodal — ROSMASTER M3 PRO")
print("=" * 50)
print(f" Image:  {IMAGE_PATH}")
print(f" API:    {env['GEMMA_API_URL']}")
print(f" Model:  {env['GEMMA_MODEL']}")
print("=" * 50)

cmd = (
    f"source /opt/ros/humble/setup.bash && "
    f"source {WORKSPACE}/install/setup.bash && "
    f"ros2 launch largemodel largemodel_control.launch.py"
)
subprocess.run(["bash", "-c", cmd], env=env)
