#!/usr/bin/env python3
"""
Pre-flight checks for the Gemma 4 overlay.
Verifies dependencies are actually RUNNING before launching anything.

Uses only Python stdlib. Returns True only if all required checks pass.

Run standalone to diagnose:
  python3 ~/gemma4_overlay/preflight.py
"""
import os
import json
import socket
import subprocess
from urllib.parse import urlparse
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError

GEMMA_API_URL = os.environ.get("GEMMA_API_URL", "http://127.0.0.1:18080")
GEMMA_MODEL = os.environ.get("GEMMA_MODEL", "local-gemma")
IMAGE_PATH = os.environ.get(
    "SEEWHAT_IMAGE_PATH",
    os.path.expanduser("~/M3Pro_ws/src/largemodel/largemodel/seewhat.png"),
)

OK = "✅"
FAIL = "❌"
WARN = "⚠️ "


def _check_port_open(url: str, timeout: float = 3.0) -> bool:
    """TCP connect test to the host:port of a URL."""
    parsed = urlparse(url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def check_gemma_port() -> bool:
    """Is the Gemma API port reachable (tunnel/proxy up)?"""
    if _check_port_open(GEMMA_API_URL):
        print(f"{OK} Gemma API port reachable: {GEMMA_API_URL}")
        return True
    print(f"{FAIL} Gemma API port NOT reachable: {GEMMA_API_URL}")
    print("     → Is llama-server running on the model-server computer?")
    print("     → Is the SSH tunnel up?  ssh -L 18080:localhost:8080 user@server-ip")
    return False


def check_gemma_model() -> bool:
    """Is the model actually loaded and responding?"""
    try:
        req = Request(f"{GEMMA_API_URL}/v1/models", method="GET")
        with urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            models = [m.get("id", "?") for m in data.get("data", [])]
            print(f"{OK} Gemma server responding. Models: {models}")
            return True
    except (URLError, HTTPError, Exception) as e:
        print(f"{WARN}Gemma /v1/models check inconclusive: {e}")
        print("     (Server port is open; model endpoint may still work for chat.)")
        return True  # Non-fatal — some llama.cpp builds don't expose /v1/models


def check_image(required: bool = False) -> bool:
    """Does the camera capture image exist?"""
    if os.path.isfile(IMAGE_PATH):
        size = os.path.getsize(IMAGE_PATH)
        print(f"{OK} Image found: {IMAGE_PATH} ({size} bytes)")
        return True
    msg = FAIL if required else WARN
    print(f"{msg}Image not found: {IMAGE_PATH}")
    if required:
        print("     → Trigger 'seewhat' first, or pass an explicit image path.")
    return not required


def check_ros() -> bool:
    """Is ROS2 available and is the largemodel node already running?"""
    # Check ros2 CLI exists
    ros_setup = "/opt/ros/humble/setup.bash"
    if not os.path.isfile(ros_setup):
        print(f"{FAIL} ROS2 Humble not found at {ros_setup}")
        return False
    print(f"{OK} ROS2 Humble present: {ros_setup}")

    # Check if a model_service node is ALREADY running (avoid double-launch)
    try:
        result = subprocess.run(
            ["bash", "-c",
             f"source {ros_setup} && "
             f"source ~/M3Pro_ws/install/setup.bash 2>/dev/null && "
             f"ros2 node list 2>/dev/null"],
            capture_output=True, text=True, timeout=15,
        )
        nodes = result.stdout.strip()
        if "model_service" in nodes:
            print(f"{WARN}model_service node is ALREADY running:")
            for n in nodes.splitlines():
                print(f"      {n}")
            print("     → Stop the existing launch first to avoid conflicts.")
            return False
        print(f"{OK} No conflicting model_service node running. Safe to launch.")
        return True
    except subprocess.TimeoutExpired:
        print(f"{WARN}ros2 node list timed out (ROS daemon may be starting).")
        return True
    except Exception as e:
        print(f"{WARN}Could not query ROS nodes: {e}")
        return True


def run(require_image: bool = False, require_ros: bool = False) -> bool:
    """Run all checks. Returns True if safe to proceed."""
    print("=" * 55)
    print(" Pre-flight checks")
    print("=" * 55)

    results = []
    results.append(("Gemma port", check_gemma_port()))
    if results[-1][1]:
        check_gemma_model()  # informational only
    results.append(("Image", check_image(required=require_image)))
    if require_ros:
        results.append(("ROS2", check_ros()))

    print("=" * 55)
    required = [name for name, ok in results if not ok]
    if required:
        print(f"{FAIL} Blocked by: {', '.join(required)}")
        print("     Fix the above before launching.")
        return False
    print(f"{OK} All required checks passed.")
    return True


if __name__ == "__main__":
    import sys
    ok = run(require_image=False, require_ros=True)
    sys.exit(0 if ok else 1)
