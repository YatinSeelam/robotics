import unittest

from histogram_localization import (
    entropy,
    most_likely_cell,
    predict,
    uniform_belief,
    update,
)


class HistogramLocalizationTest(unittest.TestCase):
    def test_exact_motion_wraps_around(self) -> None:
        self.assertEqual(predict([0.0, 0.0, 1.0], {1: 1.0}), [1.0, 0.0, 0.0])
        self.assertEqual(predict([1.0, 0.0, 0.0], {-1: 1.0}), [0.0, 0.0, 1.0])

    def test_noisy_motion_keeps_mass_and_adds_uncertainty(self) -> None:
        before = [0.0, 1.0, 0.0, 0.0, 0.0]
        after = predict(before, {0: 0.1, 1: 0.8, 2: 0.1})
        for got, want in zip(after, [0.0, 0.1, 0.8, 0.1, 0.0]):
            self.assertAlmostEqual(got, want)
        self.assertAlmostEqual(sum(after), 1.0)
        self.assertGreater(entropy(after), entropy(before))

    def test_update_applies_bayes_rule(self) -> None:
        posterior = update([0.5, 0.5], [True, False], True, 0.8)
        self.assertAlmostEqual(posterior[0], 0.8)
        self.assertAlmostEqual(posterior[1], 0.2)

    def test_converges_to_true_cell(self) -> None:
        doors = [True, True, False, True, False, False, False, False]
        belief = uniform_belief(len(doors))
        position = 5
        for _ in range(16):
            position = (position + 1) % len(doors)
            belief = predict(belief, {1: 1.0})
            belief = update(belief, doors, doors[position], 0.9)
        self.assertEqual(most_likely_cell(belief), position)
        self.assertGreater(belief[position], 0.9)

    def test_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            predict([1.0, 0.0], {0: 0.5})
        with self.assertRaises(ValueError):
            update([1.0, 0.0], [True, False], False, 1.0)


if __name__ == "__main__":
    unittest.main()
