#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WS_DIR="${ROS2_WS:-$HOME/ros2_ws}"
CMD="${1:-build}"

if [ ! -f /opt/ros/humble/setup.bash ]; then
  echo "ERROR: /opt/ros/humble/setup.bash not found." >&2
  exit 1
fi

set +u
source /opt/ros/humble/setup.bash
set -u

check_running_ros() {
  echo "=== Running ROS / Robot Processes (local) ==="
  ps -eo pid,args | grep -E 'ros2|rclpy|m3pro|orbbec|dabai|yahboom|gemma|grasp' \
    | grep -v grep | grep -v "ws_tool.sh" || true
  echo "=== Active ROS 2 Nodes (ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-0}) ==="
  ros2 node list 2>/dev/null || echo "<none or daemon stopped>"
}

case "$CMD" in
  check)
    check_running_ros
    ;;
  build)
    ln -sfn "$REPO_DIR" "$WS_DIR/src/m3_pro_ros2_robot"
    cd "$WS_DIR"
    colcon build \
      --packages-select arm_msgs m3pro_manipulator_cpp \
      --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DM3PRO_ENABLE_COVERAGE=OFF \
        -DPYTHON_EXECUTABLE=/usr/bin/python3 -DPython3_EXECUTABLE=/usr/bin/python3
    ;;
  test)
    cd "$WS_DIR"
    set +u
    source "$WS_DIR/install/setup.bash"
    set -u
    colcon test \
      --packages-select m3pro_manipulator_cpp \
      --event-handlers console_direct+
    colcon test-result --verbose
    ;;
  coverage)
    ln -sfn "$REPO_DIR" "$WS_DIR/src/m3_pro_ros2_robot"
    cd "$WS_DIR"
    find "$WS_DIR/build/m3pro_manipulator_cpp" -name "*.gcda" -delete 2>/dev/null || true
    rm -rf "$WS_DIR/build/m3pro_manipulator_cpp/test_results" 2>/dev/null || true
    colcon build \
      --packages-select arm_msgs m3pro_manipulator_cpp \
      --cmake-args -DCMAKE_BUILD_TYPE=Debug -DBUILD_TESTING=ON -DM3PRO_ENABLE_COVERAGE=ON \
        -DPYTHON_EXECUTABLE=/usr/bin/python3 -DPython3_EXECUTABLE=/usr/bin/python3
    set +u
    source "$WS_DIR/install/setup.bash"
    set -u
    colcon test \
      --packages-select m3pro_manipulator_cpp \
      --event-handlers console_direct+
    colcon test-result --verbose
    echo "=== GCOV LINE COVERAGE SUMMARY (m3pro_core & m3pro_ros_nodes) ==="
    for f in $(find "$WS_DIR/build/m3pro_manipulator_cpp/CMakeFiles/m3pro_core.dir" \
                    "$WS_DIR/build/m3pro_manipulator_cpp/CMakeFiles/m3pro_ros_nodes.dir" \
                    -name "*.gcda" | sort); do
      gcov -b -o "$(dirname "$f")" "$f" 2>/dev/null | grep -A1 "m3pro_manipulator_cpp/src" || true
    done
    rm -f "$WS_DIR"/*.gcov
    ;;
  smoke)
    cd "$WS_DIR"
    set +u
    source "$WS_DIR/install/setup.bash"
    set -u
    export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-99}"
    check_running_ros
    if ros2 node list 2>/dev/null | grep -qE '/m3pro_(arm_feedback|block_grasp)_node'; then
      echo "ERROR: m3pro nodes already active on ROS_DOMAIN_ID=$ROS_DOMAIN_ID." >&2
      exit 1
    fi
    EXEC_DIR="$(ros2 pkg prefix m3pro_manipulator_cpp)/lib/m3pro_manipulator_cpp"
    "$EXEC_DIR/arm_feedback_node" &
    FB_PID=$!
    "$EXEC_DIR/block_grasp_node" --ros-args -p dry_run:=true &
    GR_PID=$!
    trap 'kill "$FB_PID" "$GR_PID" 2>/dev/null || true; wait "$FB_PID" "$GR_PID" 2>/dev/null || true' EXIT
    sleep 1
    ros2 run m3pro_manipulator_cpp m3pro_ctl.py status --timeout 4.0
    ;;
  *)
    echo "Usage: $0 {check|build|test|coverage|smoke}" >&2
    exit 2
    ;;
esac
