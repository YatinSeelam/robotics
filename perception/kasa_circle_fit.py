"""Kasa algebraic circle fit for 2D points.

A range sensor sees only an arc of a round object (post, pipe, tree trunk).
The circle (x - a)^2 + (y - b)^2 = r^2 is nonlinear in (a, b, r), but it can
be rewritten as x^2 + y^2 + D*x + E*y + F = 0, which is linear in (D, E, F).
The Kasa method minimizes the sum of squares of that algebraic residual.

With u = x - mean(x), v = y - mean(y) and Suv = sum(u*v) (and so on), the
center (uc, vc) relative to the centroid solves

    Suu*uc + Suv*vc = (Suuu + Suvv) / 2
    Suv*uc + Svv*vc = (Svvv + Suuv) / 2

and the radius is r^2 = uc^2 + vc^2 + (Suu + Svv) / n.

The fit is fast and needs no initial guess. It is exact for noise-free points,
but with noisy points on a short arc it tends to underestimate the radius.
"""

from dataclasses import dataclass
from math import fsum, hypot, sqrt
from typing import Sequence

Point = tuple[float, float]


@dataclass(frozen=True)
class Circle:
    center_x: float
    center_y: float
    radius: float

    def rms_error(self, points: Sequence[Point]) -> float:
        """Root-mean-square radial distance from the points to the circle."""
        if not points:
            raise ValueError("at least one point is required")
        squared = [
            (hypot(x - self.center_x, y - self.center_y) - self.radius) ** 2
            for x, y in points
        ]
        return sqrt(fsum(squared) / len(squared))


def fit_circle(points: Sequence[Point], min_conditioning: float = 1e-10) -> Circle:
    """Fit a circle to at least three non-collinear points.

    min_conditioning bounds det / trace^2 of the centered scatter matrix.
    This ratio is scale independent and is zero for collinear points.
    """
    count = len(points)
    if count < 3:
        raise ValueError("at least three points are required")
    mean_x = fsum(x for x, _ in points) / count
    mean_y = fsum(y for _, y in points) / count
    centered = [(x - mean_x, y - mean_y) for x, y in points]

    suu = fsum(u * u for u, _ in centered)
    svv = fsum(v * v for _, v in centered)
    suv = fsum(u * v for u, v in centered)
    rhs_u = fsum(u * (u * u + v * v) for u, v in centered) / 2.0
    rhs_v = fsum(v * (u * u + v * v) for u, v in centered) / 2.0

    determinant = suu * svv - suv * suv
    if determinant <= min_conditioning * (suu + svv) ** 2:
        raise ValueError("points are coincident or nearly collinear")

    center_u = (rhs_u * svv - rhs_v * suv) / determinant
    center_v = (rhs_v * suu - rhs_u * suv) / determinant
    radius = sqrt(center_u**2 + center_v**2 + (suu + svv) / count)
    return Circle(mean_x + center_u, mean_y + center_v, radius)
