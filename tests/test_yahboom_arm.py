"""Unit tests for the YahboomArm adapter — no ROS, no hardware.

A fake ArmBackend records IK requests and published joint commands, and can be
scripted to report a pose as unreachable (IK -> None). This exercises the
adapter's grasp policy: gripper presets, pre-grasp/grasp offsets, lift posture,
and clean failure when IK fails.

    cd grasp_overlay
    PYTHONPATH=. python3 -m unittest discover -s tests -v
"""
import unittest

from grasp_overlay.adapters.yahboom_arm import ArmBackend, YahboomArm
from grasp_overlay.core.models import Pose3D


class FakeArmBackend(ArmBackend):
    """Records IK calls and published joint commands; scriptable reachability."""

    def __init__(self, ik_solution=(45.0, 120.0, 10.0, 30.0, 90.0), reachable=True):
        self._ik_solution = ik_solution
        self._reachable = reachable
        self.ik_calls = []          # list of (x,y,z,roll,pitch,yaw)
        self.sent = []              # list of (joints[:], runtime_ms)

    def solve_ik(self, x, y, z, roll, pitch, yaw):
        self.ik_calls.append((x, y, z, roll, pitch, yaw))
        return self._ik_solution if self._reachable else None

    def send_joints(self, joints, runtime_ms):
        self.sent.append((list(joints), runtime_ms))


def _arm(backend=None, **kw):
    backend = backend or FakeArmBackend()
    return YahboomArm(backend, **kw), backend


class GripperTests(unittest.TestCase):
    def test_open_sets_joint6_to_open_preset(self):
        arm, be = _arm(gripper_open=30.0)
        self.assertTrue(arm.open_gripper())
        self.assertEqual(be.sent[-1][0][5], 30.0)

    def test_close_sets_joint6_to_close_preset(self):
        arm, be = _arm(gripper_close=140.0)
        self.assertTrue(arm.close_gripper())
        self.assertEqual(be.sent[-1][0][5], 140.0)

    def test_close_ignores_force_but_accepts_it(self):
        arm, be = _arm(gripper_close=140.0)
        self.assertTrue(arm.close_gripper(force=2.5))  # force accepted, no error
        self.assertEqual(be.sent[-1][0][5], 140.0)     # still the position preset


class MoveTests(unittest.TestCase):
    def test_pregrasp_applies_offsets_and_opens_gripper(self):
        arm, be = _arm(grasp_x_offset=0.03, pregrasp_z_offset=0.06, gripper_open=30.0)
        self.assertTrue(arm.move_to_pregrasp(Pose3D(0.20, 0.01, 0.10)))
        x, y, z, *_ = be.ik_calls[-1]
        self.assertAlmostEqual(x, 0.23)   # +x offset
        self.assertAlmostEqual(y, 0.01)
        self.assertAlmostEqual(z, 0.16)   # +z approach offset
        self.assertEqual(be.sent[-1][0][5], 30.0)  # gripper open during approach

    def test_grasp_applies_x_offset_only(self):
        arm, be = _arm(grasp_x_offset=0.03, pregrasp_z_offset=0.06)
        self.assertTrue(arm.move_to_grasp(Pose3D(0.20, 0.0, 0.10)))
        x, y, z, *_ = be.ik_calls[-1]
        self.assertAlmostEqual(x, 0.23)
        self.assertAlmostEqual(z, 0.10)   # no z offset at the grasp pose

    def test_ik_solution_maps_to_joints_1_to_5(self):
        be = FakeArmBackend(ik_solution=(45.0, 120.0, 10.0, 30.0, 88.0))
        arm, _ = _arm(backend=be)
        arm.move_to_grasp(Pose3D(0.2, 0.0, 0.1))
        sent_joints = be.sent[-1][0]
        self.assertEqual(sent_joints[:5], [45.0, 120.0, 10.0, 30.0, 88.0])

    def test_unreachable_pose_returns_false_without_publishing(self):
        be = FakeArmBackend(reachable=False)
        arm, _ = _arm(backend=be)
        self.assertFalse(arm.move_to_grasp(Pose3D(9.0, 9.0, 9.0)))
        self.assertEqual(be.sent, [])  # nothing published on IK failure


class LiftTests(unittest.TestCase):
    def test_lift_goes_to_carry_posture_keeping_gripper(self):
        arm, be = _arm(
            gripper_close=140.0,
            lift_arm_posture=(90.0, 180.0, 0.0, 0.0, 90.0),
        )
        arm.close_gripper()             # gripper now 140
        self.assertTrue(arm.lift())
        self.assertEqual(be.sent[-1][0], [90.0, 180.0, 0.0, 0.0, 90.0, 140.0])


class SequenceTests(unittest.TestCase):
    def test_full_grasp_sequence_order(self):
        arm, be = _arm(gripper_open=30.0, gripper_close=140.0)
        pose = Pose3D(0.20, 0.0, 0.10)

        self.assertTrue(arm.move_to_pregrasp(pose))
        self.assertTrue(arm.open_gripper())
        self.assertTrue(arm.move_to_grasp(pose))
        self.assertTrue(arm.close_gripper())
        self.assertTrue(arm.lift())

        gripper_states = [joints[5] for joints, _ in be.sent]
        # open during approach+open+grasp, then closed for grip+lift
        self.assertEqual(gripper_states, [30.0, 30.0, 30.0, 140.0, 140.0])


if __name__ == "__main__":
    unittest.main()
