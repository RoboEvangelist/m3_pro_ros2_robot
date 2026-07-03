#!/usr/bin/env python3
"""Base-fixed grasp executor: /corner_xy + depth --(tf2)--> base -> IK -> arm.

Correct model for the M3 Pro's BASE-FIXED camera. Uses built-in ROS 2 transform
libraries rather than a hand-derived matrix:
  * intrinsics from /camera/color/camera_info (pinhole deprojection),
  * tf2 lookup of camera_color_optical_frame -> base_link (the camera driver
    publishes the optical-frame rotation; a static base_link->camera_link mount
    is supplied in the launch), then tf2_geometry_msgs.do_transform_point,
  * get_kinemarics IK, then arm6_joints.

Safety:
  * dry_run=True (default): logs the computed base-frame target + IK joints and
    does NOT move. Verify the target matches the block (e.g. jog the gripper
    there by joystick) before setting dry_run:=false.
  * Out-of-range IK -> ABORT (never clamp/fold into the base).

No Yahboom files are modified.
"""
from __future__ import annotations

import threading
import time
from typing import List, Optional

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PointStamped
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Int16MultiArray

import tf2_ros
import tf2_geometry_msgs  # registers PointStamped transform  # noqa: F401
from arm_interface.srv import ArmKinemarics
from arm_msgs.msg import ArmJoints

from grasp_overlay.core.fixed_camera_geometry import bbox_center, deproject_pixel, median_depth
from grasp_overlay.core.models import CameraIntrinsics


class FixedCameraGraspExecutor(Node):
    def __init__(self) -> None:
        super().__init__("fixed_camera_grasp_executor")
        self.declare_parameter("dry_run", True)
        self.declare_parameter("corner_xy_topic", "/corner_xy")
        self.declare_parameter("depth_topic", "/camera/depth/image_raw")
        self.declare_parameter("camera_info_topic", "/camera/color/camera_info")
        self.declare_parameter("arm_topic", "/arm6_joints")
        self.declare_parameter("base_frame", "base_link")
        self.declare_parameter("optical_frame", "camera_color_optical_frame")
        self.declare_parameter("grasp_roll", 0.0)
        self.declare_parameter("grasp_pitch", 1.40)
        self.declare_parameter("grasp_yaw", 0.0)
        self.declare_parameter("gripper_open", 30)
        self.declare_parameter("gripper_close", 140)
        self.declare_parameter("z_offset", 0.0)
        self.declare_parameter("depth_patch", 5)
        self.declare_parameter("move_time_ms", 2000)

        g = self.get_parameter
        self._dry_run = g("dry_run").value
        self._base = g("base_frame").value
        self._optical = g("optical_frame").value
        self._rpy = (g("grasp_roll").value, g("grasp_pitch").value, g("grasp_yaw").value)
        self._open, self._close = int(g("gripper_open").value), int(g("gripper_close").value)
        self._zoff, self._patch = g("z_offset").value, int(g("depth_patch").value)
        self._move_ms = int(g("move_time_ms").value)

        self._intr: Optional[CameraIntrinsics] = None
        self._depth = None
        self._bridge = None
        self._busy = False

        self._tf_buf = tf2_ros.Buffer()
        self._tf_listener = tf2_ros.TransformListener(self._tf_buf, self)
        self._arm_pub = self.create_publisher(ArmJoints, g("arm_topic").value, 10)
        self._ik = self.create_client(ArmKinemarics, "get_kinemarics")
        self.create_subscription(CameraInfo, g("camera_info_topic").value, self._on_info, 1)
        self.create_subscription(Image, g("depth_topic").value, self._on_depth, 1)
        self.create_subscription(Int16MultiArray, g("corner_xy_topic").value, self._on_corner, 1)
        self.get_logger().info(f"fixed_camera_grasp_executor ready (dry_run={self._dry_run})")

    def _on_info(self, msg: CameraInfo) -> None:
        if self._intr is None:
            k = msg.k
            self._intr = CameraIntrinsics(fx=k[0], fy=k[4], cx=k[2], cy=k[5])
            self.get_logger().info(f"intrinsics fx={k[0]:.1f} cx={k[2]:.1f} cy={k[5]:.1f}")

    def _on_depth(self, msg: Image) -> None:
        if self._bridge is None:
            from cv_bridge import CvBridge
            self._bridge = CvBridge()
        img = self._bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
        self._depth = img.astype("float32") / 1000.0 if img.dtype.kind in ("u", "i") else img

    def _sample_depth(self, u: int, v: int) -> Optional[float]:
        if self._depth is None:
            return None
        h, w = self._depth.shape[:2]
        p = self._patch
        vals = [float(self._depth[y, x])
                for y in range(max(0, v - p), min(h, v + p + 1))
                for x in range(max(0, u - p), min(w, u + p + 1))
                if float(self._depth[y, x]) > 0.0]
        return median_depth(vals)

    def _on_corner(self, msg: Int16MultiArray) -> None:
        if self._busy or self._intr is None or len(msg.data) < 4:
            if self._intr is None:
                self.get_logger().warn("no camera_info yet; ignoring /corner_xy")
            return
        u, v = bbox_center(list(msg.data)[:4])
        depth = self._sample_depth(int(round(u)), int(round(v)))
        if depth is None:
            self.get_logger().warn(f"no valid depth at ({u:.0f},{v:.0f}); skipping")
            return
        cam = deproject_pixel(u, v, depth, self._intr)  # point in optical frame
        self._busy = True
        threading.Thread(target=self._grasp, args=(cam, u, v, depth), daemon=True).start()

    def _to_base(self, cam) -> Optional["List[float]"]:
        """tf2: optical-frame point -> base_frame point."""
        ps = PointStamped()
        ps.header.frame_id = self._optical
        ps.point.x, ps.point.y, ps.point.z = float(cam[0]), float(cam[1]), float(cam[2])
        try:
            tf = self._tf_buf.lookup_transform(
                self._base, self._optical, rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=2.0),
            )
        except Exception as e:  # noqa: BLE001
            self.get_logger().error(f"tf2 lookup {self._base}<-{self._optical} failed: {e}")
            return None
        p = tf2_geometry_msgs.do_transform_point(ps, tf).point
        return [p.x, p.y, p.z]

    def _solve_ik(self, x, y, z) -> Optional["List[float]"]:
        if not self._ik.wait_for_service(timeout_sec=3.0):
            self.get_logger().error("get_kinemarics unavailable"); return None
        req = ArmKinemarics.Request()
        req.tar_x, req.tar_y, req.tar_z = float(x), float(y), float(z)
        req.roll, req.pitch, req.yaw = map(float, self._rpy)
        req.kin_name = "ik"
        fut = self._ik.call_async(req)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=5.0)
        r = fut.result() if fut.done() else None
        return [r.joint1, r.joint2, r.joint3, r.joint4, r.joint5] if r else None

    def _grasp(self, cam, u, v, depth) -> None:
        try:
            base = self._to_base(cam)
            if base is None:
                return
            bx, by, bz = base[0], base[1], base[2] + self._zoff
            self.get_logger().info(
                f"TARGET base_link: x={bx:.3f} y={by:.3f} z={bz:.3f} "
                f"(pixel {u:.0f},{v:.0f}, depth {depth:.3f})"
            )
            j = self._solve_ik(bx, by, bz)
            if j is None:
                return
            self.get_logger().info(f"IK joints: {[round(v,1) for v in j]}")
            board = [180.0 - j[0], j[1], j[2], j[3], j[4]]
            if any(b < 0.0 or b > 180.0 for b in board):
                self.get_logger().error(f"IK out of range -> UNREACHABLE, aborting: {[round(b,1) for b in board]}")
                return
            if self._dry_run:
                self.get_logger().info("dry_run=True -> not moving. Verify TARGET, then set dry_run:=false")
                return
            self._pub(board, self._open); time.sleep(3.5)
            self._pub(board, self._close); time.sleep(2.5)
            self._pub([90.0, 180.0, 0.0, 0.0, 90.0], self._close)
            self.get_logger().info("grasp sequence complete")
        finally:
            self._busy = False

    def _pub(self, arm5, gripper) -> None:
        m = ArmJoints()
        m.joint1, m.joint2, m.joint3 = int(arm5[0]), int(arm5[1]), int(arm5[2])
        m.joint4, m.joint5, m.joint6 = int(arm5[3]), int(arm5[4]), int(gripper)
        m.time = self._move_ms
        self._arm_pub.publish(m)


def main(args: Optional["List[str]"] = None) -> None:
    rclpy.init(args=args)
    node = FixedCameraGraspExecutor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
