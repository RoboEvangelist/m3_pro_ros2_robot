"""Adapter: Yahboom ROSMASTER M3 Pro arm implementing the `ArmController` port.

Mirrors the conventions of the robot's existing `grasp.py` (largemodel_arm),
but as an additive overlay behind the clean port — it does **not** modify any
Yahboom file:

* 6 servos. joint1..joint5 are the arm; **joint6 is the gripper**.
* Inverse kinematics comes from the existing ``get_kinemarics`` service
  (``kin_name="ik"``) which returns joint1..joint5 for a target (x, y, z) +
  (roll, pitch, yaw).
* Joints are published as an ``ArmJoints`` message on the ``arm6_joints`` topic.
* Gripper presets (from the stock code): **open ≈ 30°, close ≈ 140°**.
* Pre-grasp approaches from slightly above/behind the target; the stock code
  also nudges the target by a small +x offset before solving IK.
* Lift returns to the stock carry posture ``[90, 180, 0, 0, 90, <gripper>]``.

Testability / dependency inversion
-----------------------------------
All ROS, the IK service, and the topic publisher are hidden behind an injected
``ArmBackend``. The adapter owns the *grasp policy* (offsets, gripper angles,
lift posture, IK-failure handling) — which is what the unit tests exercise with
a fake backend — while the real ROS wiring lives in a thin ROS node supplied
later. No ROS import here, so this module imports and tests fully offline.

Backend contract:
    backend.solve_ik(x, y, z, roll, pitch, yaw) -> Optional[Sequence[float]]
        Return [j1, j2, j3, j4, j5] in degrees, or None if unreachable.
    backend.send_joints(joints: Sequence[float], runtime_ms: int) -> None
        Publish 6 joint angles [j1..j6] (j6 = gripper). The backend is
        responsible for the wire encoding (e.g. the stock `180 - j1`).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional, Sequence

from grasp_overlay.core.interfaces import ArmController
from grasp_overlay.core.models import Pose3D


class ArmBackend(ABC):
    """Low-level transport the arm adapter drives (IK service + joint publisher)."""

    @abstractmethod
    def solve_ik(
        self, x: float, y: float, z: float, roll: float, pitch: float, yaw: float
    ) -> Optional[Sequence[float]]:
        """Return [j1..j5] degrees for the pose, or None if unreachable."""

    @abstractmethod
    def send_joints(self, joints: Sequence[float], runtime_ms: int) -> None:
        """Publish 6 joint angles [j1..j6] (j6 = gripper) to the arm."""


class YahboomArm(ArmController):
    """ROSMASTER M3 Pro arm + gripper behind the `ArmController` port.

    Parameters mirror the stock grasp code and are tunable without touching the
    core pipeline or any Yahboom file.
    """

    def __init__(
        self,
        backend: ArmBackend,
        *,
        init_joints: Sequence[float] = (90.0, 130.0, 0.0, 5.0, 90.0, 0.0),
        gripper_open: float = 30.0,
        gripper_close: float = 140.0,
        grasp_x_offset: float = 0.03,
        pregrasp_z_offset: float = 0.06,
        roll: float = 0.0,
        pitch: float = 0.785398,  # ~45°, the stock CurEndPos pitch
        yaw: float = 0.0,
        lift_arm_posture: Sequence[float] = (90.0, 180.0, 0.0, 0.0, 90.0),
        move_runtime_ms: int = 2000,
        gripper_runtime_ms: int = 2000,
    ) -> None:
        self._backend = backend
        self._joints: List[float] = list(init_joints)  # current [j1..j6]
        self._gripper_open = gripper_open
        self._gripper_close = gripper_close
        self._grasp_x_offset = grasp_x_offset
        self._pregrasp_z_offset = pregrasp_z_offset
        self._roll = roll
        self._pitch = pitch
        self._yaw = yaw
        self._lift_arm_posture = list(lift_arm_posture)
        self._move_runtime_ms = move_runtime_ms
        self._gripper_runtime_ms = gripper_runtime_ms

    # ---- internal helpers ---------------------------------------------------
    def _move_arm_to(self, x: float, y: float, z: float) -> bool:
        """Solve IK for (x,y,z) and command joints 1..5, keeping the gripper.

        Returns False (without publishing) if the pose is unreachable, so the
        pipeline can fail cleanly before touching the object.
        """
        solution = self._backend.solve_ik(x, y, z, self._roll, self._pitch, self._yaw)
        if solution is None:
            return False
        if len(solution) < 5:
            raise ValueError(f"IK must return >=5 joints, got {len(solution)}: {solution!r}")
        for i in range(5):
            self._joints[i] = float(solution[i])
        self._backend.send_joints(list(self._joints), self._move_runtime_ms)
        return True

    def _set_gripper(self, angle: float) -> bool:
        self._joints[5] = float(angle)
        self._backend.send_joints(list(self._joints), self._gripper_runtime_ms)
        return True

    @property
    def current_joints(self) -> "list[float]":
        """Snapshot of the last commanded [j1..j6] (for tests / introspection)."""
        return list(self._joints)

    # ---- ArmController port -------------------------------------------------
    def move_to_pregrasp(self, pose: Pose3D) -> bool:
        """Approach from above/behind the target with the gripper open."""
        self._joints[5] = self._gripper_open
        return self._move_arm_to(
            pose.x + self._grasp_x_offset,
            pose.y,
            pose.z + self._pregrasp_z_offset,
        )

    def move_to_grasp(self, pose: Pose3D) -> bool:
        """Descend onto the target pose (stock +x nudge applied)."""
        return self._move_arm_to(
            pose.x + self._grasp_x_offset,
            pose.y,
            pose.z,
        )

    def open_gripper(self) -> bool:
        return self._set_gripper(self._gripper_open)

    def close_gripper(self, force: Optional[float] = None) -> bool:
        """Close to the stock position-controlled preset.

        ``force`` is accepted for port compatibility but ignored here: the stock
        gripper is position-controlled. A force-aware variant (bus-servo load
        feedback) can be added in this adapter alone, with no caller changes.
        """
        return self._set_gripper(self._gripper_close)

    def lift(self) -> bool:
        """Raise to the carry posture, keeping the current gripper closure."""
        gripper = self._joints[5]
        self._joints = self._lift_arm_posture + [gripper]
        self._backend.send_joints(list(self._joints), self._move_runtime_ms)
        return True
