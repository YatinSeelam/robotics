import math
import unittest

from occupancy_grid_mapping import OccupancyGrid, bresenham


class OccupancyGridTest(unittest.TestCase):
    def test_bresenham_is_connected_in_all_directions(self) -> None:
        for end in [(5, 2), (-5, 2), (2, -5), (-3, -3), (0, 0)]:
            line = bresenham((0, 0), end)
            self.assertEqual((line[0], line[-1]), ((0, 0), end))
            self.assertEqual(len(line), max(abs(end[0]), abs(end[1])) + 1)
            for a, b in zip(line, line[1:]):
                self.assertEqual(max(abs(a[0] - b[0]), abs(a[1] - b[1])), 1)

    def test_hit_marks_end_occupied_and_path_free(self) -> None:
        grid = OccupancyGrid(10, 10, 1.0)
        grid.update_beam((0.5, 0.5, math.pi / 2), 0.0, 4.0, 8.0)
        self.assertAlmostEqual(grid.probability((0, 4)), 0.7)
        for j in range(4):
            self.assertAlmostEqual(grid.probability((0, j)), 0.4)
        self.assertAlmostEqual(grid.probability((0, 5)), 0.5)

    def test_max_range_reading_only_clears(self) -> None:
        grid = OccupancyGrid(10, 1, 1.0)
        grid.update_beam((0.5, 0.5, 0.0), 0.0, math.inf, 5.0)
        for i in range(6):
            self.assertAlmostEqual(grid.probability((i, 0)), 0.4)
        self.assertAlmostEqual(grid.probability((6, 0)), 0.5)

    def test_log_odds_are_clamped(self) -> None:
        grid = OccupancyGrid(5, 1, 1.0, limit=2.0)
        for _ in range(100):
            grid.update_beam((0.5, 0.5, 0.0), 0.0, 3.0, 5.0)
        self.assertEqual(grid.log_odds[0][3], 2.0)
        self.assertEqual(grid.log_odds[0][0], -2.0)

    def test_beam_leaving_grid_does_not_wrap(self) -> None:
        grid = OccupancyGrid(5, 1, 1.0)
        grid.update_beam((0.5, 0.5, math.pi), 0.0, 3.0, 5.0)
        self.assertAlmostEqual(grid.probability((0, 0)), 0.4)
        self.assertEqual(grid.log_odds[0][1:], [0.0] * 4)

    def test_invalid_input_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            OccupancyGrid(5, 5, 1.0, p_hit=0.4)
        with self.assertRaises(ValueError):
            OccupancyGrid(5, 5, 1.0).update_beam(
                (0.5, 0.5, 0.0), 0.0, math.nan, 5.0)


if __name__ == "__main__":
    unittest.main()
