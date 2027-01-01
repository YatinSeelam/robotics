import math
import unittest

from winding_thermal_model import Winding


class WindingThermalTest(unittest.TestCase):
    def setUp(self) -> None:
        self.motor = Winding(r_ref=1.0, r_th=4.0, c_th=50.0, t_max=125.0)

    def test_continuous_current_settles_at_limit(self) -> None:
        current = self.motor.continuous_current()
        temp = self.motor.step(25.0, current, 1e5)
        self.assertAlmostEqual(temp, 125.0, places=6)

    def test_exact_step_matches_fine_euler_integration(self) -> None:
        temp, dt = 25.0, 0.001
        for _ in range(60_000):
            loss = 6.0**2 * self.motor.resistance(temp)
            temp += dt * (loss - (temp - 25.0) / 4.0) / 50.0
        self.assertAlmostEqual(self.motor.step(25.0, 6.0, 60.0), temp, places=2)

    def test_time_to_limit_agrees_with_step(self) -> None:
        current = 3.0 * self.motor.continuous_current()
        time = self.motor.time_to_limit(40.0, current)
        self.assertAlmostEqual(self.motor.step(40.0, current, time), 125.0)

    def test_safe_current_never_reaches_limit(self) -> None:
        current = 0.99 * self.motor.continuous_current()
        self.assertEqual(self.motor.time_to_limit(25.0, current), math.inf)
        self.assertEqual(self.motor.time_to_limit(25.0, 0.0), math.inf)
        self.assertEqual(self.motor.time_to_limit(130.0, 0.0), 0.0)

    def test_zero_net_cooling_gives_linear_rise(self) -> None:
        motor = Winding(r_ref=1.0, r_th=4.0, c_th=50.0, t_max=125.0,
                        alpha=0.25)
        # With current 1 A: G = 1/4 - 0.25 = 0, and heating is 1 W.
        self.assertAlmostEqual(motor.step(25.0, 1.0, 100.0), 27.0)
        self.assertAlmostEqual(motor.time_to_limit(25.0, 1.0), 5000.0)


if __name__ == "__main__":
    unittest.main()
