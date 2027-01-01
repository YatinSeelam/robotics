import unittest
from math import dist, hypot

from levenberg_marquardt_trilateration import cost_gradient, range_cost, trilaterate

BEACONS = [(0.0, 0.0), (10.0, 0.0), (0.0, 10.0), (10.0, 10.0)]
TRUTH = (3.0, 4.0)


class TrilaterationTest(unittest.TestCase):
    def test_exact_ranges_recover_position(self):
        fix = trilaterate(BEACONS, [dist(TRUTH, b) for b in BEACONS])
        self.assertTrue(fix.converged)
        self.assertLess(dist(fix.position, TRUTH), 1e-7)

    def test_noisy_solution_is_stationary_and_fits_better_than_truth(self):
        noise = [0.1, -0.08, 0.05, 0.12]
        ranges = [dist(TRUTH, b) + e for b, e in zip(BEACONS, noise)]
        fix = trilaterate(BEACONS, ranges)
        gradient, _ = cost_gradient(fix.position, BEACONS, ranges)
        self.assertTrue(fix.converged)
        self.assertLess(hypot(*gradient), 1e-6)
        self.assertLessEqual(fix.cost, range_cost(TRUTH, BEACONS, ranges))

    def test_accepted_steps_strictly_lower_cost(self):
        ranges = [dist(TRUTH, b) for b in BEACONS]
        fix = trilaterate(BEACONS, ranges, start=(30.0, -20.0))
        costs = [cost for _, cost in fix.history]
        self.assertGreater(len(costs), 1)
        self.assertTrue(all(b < a for a, b in zip(costs, costs[1:])))

    def test_collinear_beacons_give_mirror_solutions(self):
        beacons = [(0.0, 0.0), (5.0, 0.0), (10.0, 0.0)]
        ranges = [dist((4.0, 3.0), b) for b in beacons]
        above = trilaterate(beacons, ranges, start=(3.0, 2.0)).position
        below = trilaterate(beacons, ranges, start=(3.0, -2.0)).position
        self.assertAlmostEqual(above[0], 4.0, places=6)
        self.assertAlmostEqual(abs(above[1]), 3.0, places=6)
        self.assertAlmostEqual(above[1], -below[1], places=6)

    def test_invalid_input_is_rejected(self):
        with self.assertRaises(ValueError):
            trilaterate(BEACONS[:2], [1.0, 1.0])
        with self.assertRaises(ValueError):
            trilaterate(BEACONS, [1.0, 1.0, 1.0])
        with self.assertRaises(ValueError):
            trilaterate(BEACONS, [1.0, 1.0, -1.0, 1.0])


if __name__ == "__main__":
    unittest.main()
