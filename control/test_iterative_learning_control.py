import unittest

from iterative_learning_control import contraction_bound, run_ilc, simulate


class IterativeLearningControlTest(unittest.TestCase):
    def test_error_decreases_monotonically_when_bound_below_one(self) -> None:
        reference = [1.0, 2.0, 1.5, -1.0, 0.0, 0.5]
        self.assertLess(contraction_bound(0.3, 0.5, 1.6, len(reference)), 1.0)
        errors = run_ilc(0.3, 0.5, reference, 1.6, 15).max_errors
        for before, after in zip(errors, errors[1:]):
            self.assertLess(after, before)
        self.assertLess(errors[-1], 1e-3)

    def test_inverse_gain_is_exact_after_horizon_updates(self) -> None:
        reference = [1.0, -2.0, 3.0, 0.5, 1.0]
        result = run_ilc(0.9, 0.5, reference, 2.0, len(reference))
        self.assertAlmostEqual(result.max_errors[-1], 0.0, places=9)

    def test_repeating_disturbance_is_compensated(self) -> None:
        reference = [0.0] * 8
        disturbance = [0.5, -0.2, 0.3, 0.3, 0.0, -0.4, 0.1, 0.2]
        result = run_ilc(0.4, 1.0, reference, 0.8, 40, disturbance)
        for state in simulate(0.4, 1.0, result.inputs, disturbance):
            self.assertAlmostEqual(state, 0.0, places=8)

    def test_excessive_gain_diverges_at_predicted_rate(self) -> None:
        result = run_ilc(0.5, 0.5, [1.0], 5.0, 6)
        self.assertAlmostEqual(result.max_errors[-1], 1.5 ** 6)

    def test_invalid_arguments_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            run_ilc(0.5, 1.0, [], 1.0, 3)
        with self.assertRaises(ValueError):
            run_ilc(0.5, 1.0, [1.0], 1.0, -1)
        with self.assertRaises(ValueError):
            simulate(0.5, 1.0, [1.0, 2.0], [0.0])


if __name__ == "__main__":
    unittest.main()
