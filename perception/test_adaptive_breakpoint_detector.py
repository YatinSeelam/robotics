import math
import unittest

from adaptive_breakpoint_detector import breakpoint_threshold, segment_scan

STEP = math.radians(1.0)


class AdaptiveBreakpointDetectorTest(unittest.TestCase):
    def test_depth_jump_splits_scan(self) -> None:
        segments = segment_scan([2.0] * 10 + [4.0] * 10, 0.0, STEP)
        self.assertEqual([s.start_index for s in segments], [0, 10])
        self.assertEqual([len(s.points) for s in segments], [10, 10])

    def test_oblique_flat_wall_stays_whole(self) -> None:
        start = math.radians(-45.0)
        ranges = [3.0 / math.cos(start + i * STEP) for i in range(91)]
        segments = segment_scan(ranges, start, STEP)
        self.assertEqual(len(segments), 1)
        self.assertAlmostEqual(segments[0].centroid[0], 3.0)
        self.assertAlmostEqual(segments[0].centroid[1], 0.0)

    def test_invalid_returns_break_segments(self) -> None:
        ranges = [2.0, 2.0, math.inf, 2.0, 2.0, math.nan, 2.0, 2.0, 0.0, 50.0]
        segments = segment_scan(ranges, 0.0, STEP)
        self.assertEqual([s.start_index for s in segments], [0, 3, 6])

    def test_small_segments_are_discarded(self) -> None:
        ranges = [2.0, 2.0, 2.0, 8.0, 2.0, 2.0, 2.0]
        segments = segment_scan(ranges, 0.0, STEP, min_points=3)
        self.assertEqual([s.start_index for s in segments], [0, 4])
        self.assertEqual(segment_scan([], 0.0, STEP), [])

    def test_threshold_formula_and_validation(self) -> None:
        lam = math.radians(10.0)
        expected = 5.0 * math.sin(STEP) / math.sin(lam - STEP) + 0.06
        self.assertAlmostEqual(
            breakpoint_threshold(5.0, STEP, lam, 0.02), expected)
        with self.assertRaises(ValueError):
            segment_scan([1.0], 0.0, STEP, lam=STEP)


if __name__ == "__main__":
    unittest.main()
