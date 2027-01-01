import random
import unittest
from math import acos, pi

from conservative_advancement import (
    Circle, Pose, Rod, check_motion, clearance, interpolate)


class ConservativeAdvancementTest(unittest.TestCase):
    def test_thin_obstacle_between_samples_is_found(self) -> None:
        rod = Rod(half_length=1.0, radius=0.1)
        start, goal = Pose(-5, 0, pi / 2), Pose(5, 0, pi / 2)
        post = [Circle(0, 0, 0.1)]
        for i in range(4):
            pose = interpolate(start, goal, i / 3)
            self.assertGreater(clearance(rod, pose, post), 0)
        result = check_motion(rod, start, goal, post)
        self.assertTrue(result.hit)
        self.assertAlmostEqual(result.fraction, 0.48, places=4)

    def test_pure_rotation_collides_between_free_endpoints(self) -> None:
        rod = Rod(half_length=2.0, radius=0.1)
        start, goal = Pose(0, 0, 0), Pose(0, 0, pi)
        post = [Circle(0, 1.5, 0.1)]
        self.assertGreater(clearance(rod, start, post), 0)
        self.assertGreater(clearance(rod, goal, post), 0)
        result = check_motion(rod, start, goal, post)
        self.assertTrue(result.hit)
        expected = acos(0.2 / 1.5) / pi
        self.assertAlmostEqual(result.fraction, expected, places=3)

    def test_agrees_with_dense_sampling_on_random_motions(self) -> None:
        rng = random.Random(7)
        rod = Rod(half_length=1.0, radius=0.1)
        for _ in range(40):
            start, goal = (Pose(rng.uniform(-4, 4), rng.uniform(-4, 4),
                                rng.uniform(-pi, pi)) for _ in range(2))
            circles = [Circle(rng.uniform(-3, 3), rng.uniform(-3, 3), 0.3)
                       for _ in range(3)]
            result = check_motion(rod, start, goal, circles)
            for i in range(501):
                s = i / 500
                if result.hit and s >= result.fraction:
                    break
                pose = interpolate(start, goal, s)
                self.assertGreater(clearance(rod, pose, circles), 0)
            if result.hit:
                pose = interpolate(start, goal, result.fraction)
                self.assertLessEqual(clearance(rod, pose, circles), 1e-4)

    def test_no_obstacles_and_no_motion_are_free(self) -> None:
        rod = Rod(1.0, 0.1)
        here, there = Pose(0, 0, 0), Pose(3, 0, 1)
        self.assertFalse(check_motion(rod, here, there, []).hit)
        still = check_motion(rod, here, here, [Circle(0, 5, 1)])
        self.assertFalse(still.hit)
        self.assertEqual(still.checks, 1)

    def test_rejects_non_positive_tolerance(self) -> None:
        with self.assertRaises(ValueError):
            check_motion(Rod(1, 0.1), Pose(0, 0, 0), Pose(1, 0, 0), [], 0.0)


if __name__ == "__main__":
    unittest.main()
