"""Planar force closure for point contacts with Coulomb friction.

A contact at point p applying force f produces the planar wrench
    w = (fx, fy, px * fy - py * fx).
With friction coefficient mu, the admissible forces form a cone around the
inward normal n with half angle atan(mu).  The cone is spanned by its two
edges, so each contact contributes two wrenches (equal when mu = 0).

A grasp is in force closure when non-negative combinations of the wrenches
produce every wrench in R^3.  This fails exactly when some direction d != 0
satisfies d . w <= 0 for every wrench w.  If the wrenches have rank 3 and such
a d exists, one can be chosen orthogonal to two independent wrenches, so it
suffices to test d = +/-(wi x wj) for every pair.
"""

import math
from dataclasses import dataclass
from itertools import combinations

Vector = tuple[float, float, float]


@dataclass(frozen=True)
class Contact:
    """A point contact: position, inward normal and friction coefficient."""

    point: tuple[float, float]
    normal: tuple[float, float]
    mu: float = 0.0


def _dot(a: Vector, b: Vector) -> float:
    return sum(x * y for x, y in zip(a, b))


def _cross(a: Vector, b: Vector) -> Vector:
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def contact_wrenches(contact: Contact) -> list[Vector]:
    """Return unit-length wrenches along both friction cone edges."""
    nx, ny = contact.normal
    if math.hypot(nx, ny) == 0.0 or contact.mu < 0.0:
        raise ValueError("normal must be nonzero and mu non-negative")
    px, py = contact.point
    heading = math.atan2(ny, nx)
    wrenches = []
    for side in (-1.0, 1.0):
        angle = heading + side * math.atan(contact.mu)
        fx, fy = math.cos(angle), math.sin(angle)
        wrench = (fx, fy, px * fy - py * fx)
        length = math.hypot(*wrench)
        wrenches.append((wrench[0] / length, wrench[1] / length,
                         wrench[2] / length))
    return wrenches


def is_force_closure(contacts: list[Contact], tol: float = 1e-9) -> bool:
    """Return True if the contacts achieve planar force closure.

    Values within tol of zero are treated as zero, so grasps on the
    boundary of closure are reported as not closed.
    """
    wrenches = [w for c in contacts for w in contact_wrenches(c)]
    full_rank = any(abs(_dot(a, _cross(b, c))) > tol
                    for a, b, c in combinations(wrenches, 3))
    if not full_rank:
        return False
    for a, b in combinations(wrenches, 2):
        normal = _cross(a, b)
        length = math.hypot(*normal)
        if length <= tol:
            continue
        for sign in (-1.0, 1.0):
            d = (sign * normal[0] / length, sign * normal[1] / length,
                 sign * normal[2] / length)
            if all(_dot(d, w) <= tol for w in wrenches):
                return False
    return True
