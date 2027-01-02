import math
import unittest

from differential_drive_odometry import (
    Pose,
    ticks_to_distance,
    update_euler,
    update_exact,
)


class DifferentialDriveOdometryTest(unittest.TestCase):
    def assert_pose(self, pose: Pose, x: float, y: float, theta: float) -> None:
        self.assertAlmostEqual(pose.x, x)
        self.assertAlmostEqual(pose.y, y)
        self.assertAlmostEqual(pose.theta, theta)

    def test_straight_line_follows_heading(self) -> None:
        pose = update_exact(Pose(1.0, 2.0, math.pi / 2), 3.0, 3.0, 0.5)
        self.assert_pose(pose, 1.0, 5.0, math.pi / 2)

    def test_spin_in_place_keeps_position(self) -> None:
        pose = update_exact(Pose(), -0.25, 0.25, 0.5)
        self.assert_pose(pose, 0.0, 0.0, 1.0)

    def test_quarter_circle_in_one_step(self) -> None:
        angle = math.pi / 2
        pose = update_exact(Pose(), 0.75 * angle, 1.25 * angle, 0.5)
        self.assert_pose(pose, 1.0, 1.0, angle)

    def test_euler_converges_to_exact(self) -> None:
        errors = []
        for steps in (10, 100):
            pose = Pose()
            for _ in range(steps):
                pose = update_euler(pose, 0.75 * math.pi / steps,
                                    1.25 * math.pi / steps, 0.5)
            errors.append(math.hypot(pose.x, pose.y - 2.0))
        self.assertLess(errors[1], errors[0] / 5)

    def test_one_revolution_of_ticks(self) -> None:
        self.assertAlmostEqual(ticks_to_distance(360, 360, 0.1), 0.2 * math.pi)
        self.assertAlmostEqual(ticks_to_distance(-180, 360, 0.1), -0.1 * math.pi)

    def test_invalid_wheel_base_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            update_exact(Pose(), 1.0, 1.0, 0.0)


if __name__ == "__main__":
    unittest.main()
