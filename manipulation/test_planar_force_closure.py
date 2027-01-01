import unittest

from planar_force_closure import Contact, is_force_closure


def pinch(offset: float, mu: float) -> list[Contact]:
    return [Contact((-1.0, offset), (1.0, 0.0), mu),
            Contact((1.0, -offset), (-1.0, 0.0), mu)]


class ForceClosureTest(unittest.TestCase):
    def test_antipodal_grasp_needs_friction(self) -> None:
        self.assertTrue(is_force_closure(pinch(0.0, 0.3)))
        self.assertFalse(is_force_closure(pinch(0.0, 0.0)))

    def test_friction_cone_must_contain_contact_line(self) -> None:
        self.assertFalse(is_force_closure(pinch(0.5, 0.49)))
        self.assertTrue(is_force_closure(pinch(0.5, 0.51)))

    def test_four_frictionless_contacts_can_close(self) -> None:
        contacts = [Contact((0.5, -1.0), (0.0, 1.0)),
                    Contact((-0.5, 1.0), (0.0, -1.0)),
                    Contact((1.0, -0.5), (-1.0, 0.0)),
                    Contact((-1.0, 0.5), (1.0, 0.0))]
        self.assertTrue(is_force_closure(contacts))
        self.assertFalse(is_force_closure(contacts[:3]))

    def test_single_contact_is_not_closure(self) -> None:
        self.assertFalse(is_force_closure([Contact((1, 0), (-1, 0), 1.0)]))
        self.assertFalse(is_force_closure([]))

    def test_invalid_contact_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            is_force_closure([Contact((0, 0), (0, 0))])
        with self.assertRaises(ValueError):
            is_force_closure([Contact((0, 0), (1, 0), -0.1)])


if __name__ == "__main__":
    unittest.main()
