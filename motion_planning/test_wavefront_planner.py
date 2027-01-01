import unittest

from wavefront_planner import descend, wavefront


class WavefrontPlannerTest(unittest.TestCase):
    def test_open_grid_gives_manhattan_distance(self) -> None:
        grid = [[0] * 5 for _ in range(4)]
        field = wavefront(grid, (1, 2))
        for r in range(4):
            for c in range(5):
                self.assertEqual(field[r][c], abs(r - 1) + abs(c - 2))

    def test_path_detours_around_wall(self) -> None:
        grid = [
            [0, 1, 0],
            [0, 1, 0],
            [0, 0, 0],
        ]
        path = descend(wavefront(grid, (0, 2)), (0, 0))
        self.assertEqual(
            path,
            [(0, 0), (1, 0), (2, 0), (2, 1), (2, 2), (1, 2), (0, 2)],
        )

    def test_enclosed_start_has_no_path(self) -> None:
        grid = [
            [0, 1, 0],
            [0, 1, 0],
            [0, 1, 0],
        ]
        field = wavefront(grid, (0, 2))
        self.assertIsNone(descend(field, (0, 0)))

    def test_start_at_goal(self) -> None:
        field = wavefront([[0, 0]], (0, 1))
        self.assertEqual(descend(field, (0, 1)), [(0, 1)])

    def test_invalid_inputs_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            wavefront([[0, 1]], (0, 1))
        with self.assertRaises(ValueError):
            wavefront([[0, 0], [0]], (0, 0))
        with self.assertRaises(ValueError):
            descend(wavefront([[0]], (0, 0)), (-1, 0))


if __name__ == "__main__":
    unittest.main()
