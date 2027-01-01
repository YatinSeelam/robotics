import math
import random
import unittest

from swing_twist_decomposition import (
    Quaternion, from_axis_angle, rotation_angle, swing_twist, twist_angle,
)


class SwingTwistTest(unittest.TestCase):
    def assert_quat(self, a: Quaternion, b: Quaternion) -> None:
        for field in ("w", "x", "y", "z"):
            pass
        for u, v in zip((a.w, a.x, a.y, a.z), (b.w, b.x, b.y, b.z)):
            self.assertAlmostEqual(u, v, places=9)

    def test_recovers_known_parts(self) -> None:
        swing = from_axis_angle((1, 0, 0), 0.7)
        twist = from_axis_angle((0, 0, 1), -1.2)
        got_swing, got_twist = swing_twist(swing * twist, (0, 0, 1))
        self.assert_quat(got_swing, swing)
        self.assert_quat(got_twist, twist)
        self.assertAlmostEqual(twist_angle(got_twist, (0, 0, 1)), -1.2)

    def test_random_rotations_recompose(self) -> None:
        rng = random.Random(7)
        for _ in range(200):
            q = Quaternion(*(rng.gauss(0, 1) for _ in range(4))).normalized()
            axis = (rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1))
            swing, twist = swing_twist(q, axis)
            self.assert_quat(swing * twist, q)
            dot = swing.x * axis[0] + swing.y * axis[1] + swing.z * axis[2]
            self.assertAlmostEqual(dot, 0.0, places=9)
            self.assertGreaterEqual(twist.w, 0.0)

    def test_negated_quaternion_gives_same_twist(self) -> None:
        q = from_axis_angle((1, 2, 3), 2.0)
        neg = Quaternion(-q.w, -q.x, -q.y, -q.z)
        self.assert_quat(swing_twist(q, (0, 1, 0))[1],
                         swing_twist(neg, (0, 1, 0))[1])

    def test_half_turn_singularity(self) -> None:
        q = from_axis_angle((1, 0, 0), math.pi)
        swing, twist = swing_twist(q, (0, 0, 1))
        self.assert_quat(twist, Quaternion(1, 0, 0, 0))
        self.assertAlmostEqual(rotation_angle(swing), math.pi)

    def test_zero_axis_rejected(self) -> None:
        with self.assertRaises(ValueError):
            swing_twist(Quaternion(1, 0, 0, 0), (0, 0, 0))


if __name__ == "__main__":
    unittest.main()
