import math
import unittest

from one_euro_filter import OneEuroFilter


class OneEuroFilterTest(unittest.TestCase):
    def test_first_sample_and_constant_signal_pass_through(self) -> None:
        f = OneEuroFilter(beta=0.5)
        for _ in range(20):
            self.assertAlmostEqual(f.update(3.5, 0.01), 3.5)

    def test_ramp_lag_matches_time_constant_when_beta_is_zero(self) -> None:
        f = OneEuroFilter(min_cutoff=1.0, beta=0.0)
        dt, speed = 0.01, 2.0
        for n in range(1001):
            x = speed * n * dt
            y = f.update(x, dt)
        self.assertAlmostEqual(x - y, speed / (2.0 * math.pi), places=6)

    def test_beta_reduces_lag_on_fast_ramp(self) -> None:
        fixed = OneEuroFilter(beta=0.0)
        adaptive = OneEuroFilter(beta=1.0)
        for n in range(300):
            x = 5.0 * n * 0.01
            slow = fixed.update(x, 0.01)
            fast = adaptive.update(x, 0.01)
        self.assertLess(x - fast, 0.25 * (x - slow))

    def test_alternating_noise_is_attenuated(self) -> None:
        f = OneEuroFilter(min_cutoff=1.0)
        outputs = [f.update((-1.0) ** n, 0.01) for n in range(1000)]
        self.assertLess(max(abs(y) for y in outputs[-100:]), 0.05)

    def test_reset_clears_history(self) -> None:
        f = OneEuroFilter()
        f.update(10.0, 0.01)
        f.update(11.0, 0.01)
        f.reset()
        self.assertEqual(f.update(-4.0, 0.01), -4.0)

    def test_invalid_arguments_raise(self) -> None:
        with self.assertRaises(ValueError):
            OneEuroFilter(min_cutoff=0.0)
        with self.assertRaises(ValueError):
            OneEuroFilter(beta=-1.0)
        with self.assertRaises(ValueError):
            OneEuroFilter().update(1.0, 0.0)


if __name__ == "__main__":
    unittest.main()
