import unittest

from rigid_body_tumbling import (
    kinetic_energy,
    momentum_magnitude,
    simulate,
)

INERTIA = (1.0, 2.0, 3.0)


class TumblingTest(unittest.TestCase):
    def test_energy_and_momentum_are_conserved(self) -> None:
        history = simulate(INERTIA, (1.0, 4.0, 0.5), 0.005, 2000)
        for quantity in (kinetic_energy, momentum_magnitude):
            start = quantity(INERTIA, history[0])
            for omega in history:
                self.assertAlmostEqual(quantity(INERTIA, omega) / start, 1.0, 6)

    def test_intermediate_axis_spin_flips(self) -> None:
        history = simulate(INERTIA, (0.01, 5.0, 0.01), 0.005, 2000)
        self.assertLess(min(w[1] for w in history), -4.9)

    def test_extreme_axis_spins_are_stable(self) -> None:
        for axis in (0, 2):
            start = [0.01, 0.01, 0.01]
            start[axis] = 5.0
            history = simulate(INERTIA, tuple(start), 0.005, 2000)
            for omega in history:
                self.assertAlmostEqual(omega[axis], 5.0, 3)
                for other in {0, 1, 2} - {axis}:
                    self.assertLess(abs(omega[other]), 0.03)

    def test_torque_about_principal_axis(self) -> None:
        final = simulate(INERTIA, (0.0, 0.0, 0.0), 0.01, 100, (2.0, 0.0, 0.0))[-1]
        self.assertAlmostEqual(final[0], 2.0)
        self.assertEqual(final[1:], (0.0, 0.0))

    def test_rejects_impossible_inertia(self) -> None:
        for bad in ((0.0, 1.0, 1.0), (1.0, 1.0, 3.0)):
            with self.assertRaises(ValueError):
                simulate(bad, (1.0, 0.0, 0.0), 0.01, 1)


if __name__ == "__main__":
    unittest.main()
