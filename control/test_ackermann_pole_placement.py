import unittest

from ackermann_pole_placement import (
    closed_loop_matrix,
    double_integrator,
    place_poles,
    simulate,
)


class TestPolePlacement(unittest.TestCase):
    def test_deadbeat_gain_matches_closed_form(self) -> None:
        dt = 0.1
        a, b = double_integrator(dt)
        k = place_poles(a, b, 0.0, 0.0)
        self.assertAlmostEqual(k[0], 1.0 / dt**2)
        self.assertAlmostEqual(k[1], 1.5 / dt)

    def test_deadbeat_reaches_zero_in_two_steps(self) -> None:
        a, b = double_integrator(0.1)
        k = place_poles(a, b, 0.0, 0.0)
        states = simulate(a, b, k, (1.0, -2.0), 2)
        self.assertGreater(abs(states[1][0]) + abs(states[1][1]), 0.1)
        self.assertAlmostEqual(states[2][0], 0.0)
        self.assertAlmostEqual(states[2][1], 0.0)

    def test_complex_pair_sets_trace_and_determinant(self) -> None:
        a = ((1.1, 0.2), (-0.3, 0.9))
        b = (0.5, 1.0)
        pole = complex(0.6, 0.3)
        k = place_poles(a, b, pole, pole.conjugate())
        m = closed_loop_matrix(a, b, k)
        trace = m[0][0] + m[1][1]
        det = m[0][0] * m[1][1] - m[0][1] * m[1][0]
        self.assertAlmostEqual(trace, 1.2)
        self.assertAlmostEqual(det, 0.45)

    def test_uncontrollable_system_is_rejected(self) -> None:
        a = ((1.0, 0.0), (0.0, 2.0))
        with self.assertRaises(ValueError):
            place_poles(a, (1.0, 0.0), 0.1, 0.2)

    def test_unpaired_complex_pole_is_rejected(self) -> None:
        a, b = double_integrator(0.1)
        with self.assertRaises(ValueError):
            place_poles(a, b, complex(0.5, 0.2), 0.5)


if __name__ == "__main__":
    unittest.main()
