import random
import unittest
from math import cos, pi, sin

from kasa_circle_fit import fit_circle


def arc(cx, cy, r, start, span, count):
    angles = [start + span * i / (count - 1) for i in range(count)]
    return [(cx + r * cos(a), cy + r * sin(a)) for a in angles]


class KasaCircleFitTest(unittest.TestCase):
    def check(self, circle, cx, cy, r, delta):
        self.assertAlmostEqual(circle.center_x, cx, delta=delta)
        self.assertAlmostEqual(circle.center_y, cy, delta=delta)
        self.assertAlmostEqual(circle.radius, r, delta=delta)

    def test_exact_short_arc(self):
        points = arc(2.0, -1.0, 0.5, 2.0, pi / 3, 15)
        circle = fit_circle(points)
        self.check(circle, 2.0, -1.0, 0.5, 1e-9)
        self.assertLess(circle.rms_error(points), 1e-9)

    def test_three_points_far_from_origin(self):
        points = [(1001.0, 500.0), (1000.0, 501.0), (999.0, 500.0)]
        self.check(fit_circle(points), 1000.0, 500.0, 1.0, 1e-9)

    def test_noisy_half_circle(self):
        rng = random.Random(4)
        points = [
            (x + rng.gauss(0, 0.005), y + rng.gauss(0, 0.005))
            for x, y in arc(1.0, 2.0, 0.5, 0.0, pi, 60)
        ]
        self.check(fit_circle(points), 1.0, 2.0, 0.5, 0.01)

    def test_rejects_collinear_and_coincident_points(self):
        with self.assertRaises(ValueError):
            fit_circle([(0.0, 0.0), (1.0, 2.0), (2.0, 4.0)])
        with self.assertRaises(ValueError):
            fit_circle([(1.0, 1.0)] * 4)

    def test_rejects_too_few_points(self):
        with self.assertRaises(ValueError):
            fit_circle([(0.0, 0.0), (1.0, 0.0)])


if __name__ == "__main__":
    unittest.main()
