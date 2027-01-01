import math
import unittest

from gear_backlash_compensation import Backlash, BacklashCompensator


class BacklashTest(unittest.TestCase):
    def test_output_holds_inside_gap_and_follows_at_edges(self) -> None:
        gear = Backlash(width=2.0)
        outputs = [gear.step(u) for u in (0.5, 3.0, 1.5, 1.0, 0.5)]
        self.assertEqual(outputs, [0.0, 2.0, 2.0, 2.0, 1.5])

    def test_zero_width_is_a_rigid_coupling(self) -> None:
        gear = Backlash(width=0.0)
        for u in (1.0, -2.0, 0.25):
            self.assertEqual(gear.step(u), u)

    def test_compensator_tracks_target_through_reversals(self) -> None:
        gear = Backlash(width=0.4)
        compensator = BacklashCompensator(width=0.4)
        for k in range(200):
            target = math.sin(0.1 * k)
            output = gear.step(compensator.command(target))
            self.assertAlmostEqual(output, target, places=12)

    def test_command_is_unchanged_while_target_holds(self) -> None:
        compensator = BacklashCompensator(width=1.0)
        self.assertEqual(compensator.command(2.0), 2.5)
        self.assertEqual(compensator.command(2.0), 2.5)
        self.assertEqual(compensator.command(1.0), 0.5)

    def test_invalid_width_is_rejected(self) -> None:
        for width in (-0.1, math.inf, math.nan):
            with self.assertRaises(ValueError):
                Backlash(width)
            with self.assertRaises(ValueError):
                BacklashCompensator(width)


if __name__ == "__main__":
    unittest.main()
