import unittest

from trapezoidal_velocity_profile import plan


class TrapezoidalProfileTest(unittest.TestCase):
    def test_long_move_has_cruise_phase(self) -> None:
        profile = plan(0.0, 10.0, v_max=2.0, a_max=1.0)
        self.assertAlmostEqual(profile.accel_time, 2.0)
        self.assertAlmostEqual(profile.cruise_time, 3.0)
        self.assertAlmostEqual(profile.duration, 7.0)
        self.assertAlmostEqual(profile.sample(3.5).position, 5.0)

    def test_short_move_is_triangular(self) -> None:
        profile = plan(0.0, 1.0, v_max=10.0, a_max=4.0)
        self.assertEqual(profile.cruise_time, 0.0)
        self.assertAlmostEqual(profile.peak_speed, 2.0)
        self.assertAlmostEqual(profile.duration, 1.0)

    def test_velocity_matches_position_and_respects_limit(self) -> None:
        profile = plan(-1.0, 4.0, v_max=1.5, a_max=2.0)
        h = 1e-6
        for i in range(1, 100):
            t = profile.duration * i / 100
            slope = (profile.sample(t + h).position
                     - profile.sample(t - h).position) / (2 * h)
            self.assertAlmostEqual(slope, profile.sample(t).velocity, places=4)
            self.assertLessEqual(abs(profile.sample(t).velocity), 1.5 + 1e-9)

    def test_reverse_move_mirrors_forward_move(self) -> None:
        forward = plan(0.0, 3.0, v_max=1.0, a_max=1.0)
        backward = plan(0.0, -3.0, v_max=1.0, a_max=1.0)
        for t in (0.5, 2.0, 3.5):
            self.assertAlmostEqual(backward.sample(t).position,
                                   -forward.sample(t).position)
            self.assertAlmostEqual(backward.sample(t).velocity,
                                   -forward.sample(t).velocity)

    def test_zero_distance_and_invalid_limits(self) -> None:
        still = plan(2.0, 2.0, v_max=1.0, a_max=1.0)
        self.assertEqual(still.duration, 0.0)
        self.assertEqual(still.sample(1.0).position, 2.0)
        with self.assertRaises(ValueError):
            plan(0.0, 1.0, v_max=0.0, a_max=1.0)


if __name__ == "__main__":
    unittest.main()
