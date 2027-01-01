import unittest

from separating_axis_polygons import minimum_translation, translate


def box(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


class SeparatingAxisTest(unittest.TestCase):
    def assert_vector(self, actual, expected):
        self.assertIsNotNone(actual)
        self.assertAlmostEqual(actual[0], expected[0])
        self.assertAlmostEqual(actual[1], expected[1])

    def test_overlapping_boxes_for_either_winding(self):
        a, b = box(0, 0, 2, 2), box(1.5, 0, 3.5, 2)
        self.assert_vector(minimum_translation(a, b), (-0.5, 0.0))
        self.assert_vector(minimum_translation(a[::-1], b), (-0.5, 0.0))
        self.assert_vector(minimum_translation(b, a), (0.5, 0.0))

    def test_slanted_edge_separates_overlapping_bounding_boxes(self):
        triangle = [(0, 0), (2, 0), (0, 2)]
        self.assertIsNone(minimum_translation(triangle, box(1.2, 1.2, 2, 2)))

    def test_touching_is_not_a_collision(self):
        self.assertIsNone(minimum_translation(box(0, 0, 1, 1), box(1, 0, 2, 1)))

    def test_contained_shape_is_pushed_fully_outside(self):
        small, large = box(1, 4, 2, 5), box(0, 0, 10, 10)
        shift = minimum_translation(small, large)
        self.assert_vector(shift, (-2.0, 0.0))
        self.assertIsNone(minimum_translation(translate(small, shift), large))

    def test_translation_resolves_slanted_overlap(self):
        triangle = [(0, 0), (2, 0), (0, 2)]
        square = box(0.8, 0.8, 2, 2)
        shift = minimum_translation(square, triangle)
        self.assert_vector(shift, (0.2, 0.2))
        self.assertIsNone(
            minimum_translation(translate(square, shift), triangle)
        )

    def test_degenerate_input_is_rejected(self):
        with self.assertRaises(ValueError):
            minimum_translation([(0, 0), (1, 1)], box(0, 0, 1, 1))
        with self.assertRaises(ValueError):
            minimum_translation([(0, 0), (0, 0), (1, 1)], box(0, 0, 1, 1))


if __name__ == "__main__":
    unittest.main()
