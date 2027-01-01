import unittest
from math import dist

from range_trilateration import trilaterate

BEACONS = [(0.0, 0.0), (10.0, 0.0), (0.0, 10.0), (10.0, 10.0)]


class TrilaterationTest(unittest.TestCase):
    def test_exact_ranges_recover_position(self) -> None:
        for truth in [(3.0, 4.0), (7.5, 8.0), (5.0, 5.0)]:
            fix = trilaterate(BEACONS, [dist(truth, b) for b in BEACONS])
            self.assertTrue(fix.converged)
            self.assertAlmostEqual(dist(fix.position, truth), 0.0, places=6)
            self.assertAlmostEqual(fix.rms_residual, 0.0, places=6)

    def test_noisy_fix_is_a_local_minimum(self) -> None:
        truth = (3.0, 4.0)
        noise = [0.10, -0.08, 0.05, -0.12]
        ranges = [dist(truth, b) + e for b, e in zip(BEACONS, noise)]
        fix = trilaterate(BEACONS, ranges)

        def cost(p):
            return sum((dist(p, b) - z) ** 2 for b, z in zip(BEACONS, ranges))

        x, y = fix.position
        for dx, dy in [(1e-3, 0), (-1e-3, 0), (0, 1e-3), (0, -1e-3)]:
            self.assertLess(cost(fix.position), cost((x + dx, y + dy)))
        self.assertLess(dist(fix.position, truth), 0.2)

    def test_collinear_beacons_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            trilaterate([(0, 0), (1, 1), (2, 2)], [1.0, 1.0, 1.0])

    def test_invalid_inputs_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            trilaterate(BEACONS, [1.0, 2.0, 3.0])
        with self.assertRaises(ValueError):
            trilaterate(BEACONS, [1.0, 2.0, 3.0, -1.0])


if __name__ == "__main__":
    unittest.main()
