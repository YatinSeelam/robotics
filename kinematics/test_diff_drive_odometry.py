import math
import unittest

from diff_drive_odometry import Pose, step_exact, wheel_distances


class DiffDriveOdometryTest(unittest.TestCase):
    def assert_pose(self, pose: Pose, x: float, y: float, theta: float) -> None:
        self.assertAlmostEqual(pose.x, x, places=9)
        self.assertAlmostEqual(pose.y, y, places=9)
        self.assertAlmostEqual(pose.theta, theta, places=9)

    def test_straight_line_follows_heading(self) -> None:
        pose = step_exact(Pose(1.0, 2.0, math.pi / 2), 3.0, 3.0, 0.5)
        self.assert_pose(pose, 1.0, 5.0, math.pi / 2)

    def test_spin_in_place_keeps_position(self) -> None:
        left, right = wheel_distances(0.0, math.pi / 2, 0.5)
        pose = step_exact(Pose(), left, right, 0.5)
        self.assert_pose(pose, 0.0, 0.0, math.pi / 2)

    def test_quarter_circle_in_one_step(self) -> None:
        left, right = wheel_distances(math.pi / 2, math.pi / 2, 0.5)
        pose = step_exact(Pose(), left, right, 0.5)
        self.assert_pose(pose, 1.0, 1.0, math.pi / 2)

    def test_subdividing_an_arc_gives_same_pose(self) -> None:
        pose = Pose()
        for _ in range(100):
            pose = step_exact(pose, 0.01, 0.03, 0.4)
        single = step_exact(Pose(), 1.0, 3.0, 0.4)
        self.assert_pose(pose, single.x, single.y, single.theta)

    def test_nonpositive_track_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            step_exact(Pose(), 1.0, 1.0, 0.0)
        with self.assertRaises(ValueError):
            wheel_distances(1.0, 0.0, -1.0)


if __name__ == "__main__":
    unittest.main()
