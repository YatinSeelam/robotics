import math
import unittest

from pure_pursuit import curvature, drive_arc, follow, lookahead_point


class PurePursuitTest(unittest.TestCase):
    def test_curvature_sign_and_magnitude(self):
        self.assertAlmostEqual(curvature((0, 0, 0), (1, 1)), 1.0)
        self.assertAlmostEqual(curvature((0, 0, 0), (1, -1)), -1.0)
        self.assertAlmostEqual(curvature((0, 0, 0), (3, 0)), 0.0)

    def test_quarter_circle_arc(self):
        x, y, theta = drive_arc((0, 0, 0), math.pi / 2, 1.0)
        self.assertAlmostEqual(x, 1.0)
        self.assertAlmostEqual(y, 1.0)
        self.assertAlmostEqual(theta, math.pi / 2)

    def test_lookahead_is_forward_circle_intersection(self):
        target, progress = lookahead_point([(0, 0), (10, 0)], (2, 1), 2.0)
        self.assertAlmostEqual(target[0], 2 + math.sqrt(3))
        self.assertAlmostEqual(target[1], 0.0)
        self.assertAlmostEqual(progress, 2.0)

    def test_lookahead_stops_at_path_end(self):
        target, _ = lookahead_point([(0, 0), (1, 0)], (0.5, 0), 2.0)
        self.assertEqual(target, (1, 0))

    def test_converges_to_line_and_reaches_goal(self):
        poses = follow([(0, 0), (10, 0)], (0, 1, 0), lookahead=1.0)
        x, y, _ = poses[-1]
        self.assertLessEqual(math.dist((x, y), (10, 0)), 0.05)
        middle = [abs(p[1]) for p in poses if 7 < p[0] < 9]
        self.assertTrue(middle)
        self.assertLess(max(middle), 0.01)


if __name__ == "__main__":
    unittest.main()
