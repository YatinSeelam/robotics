"""Range-only localization in 2D by nonlinear least squares.

A robot at unknown position p measures distances z_i to beacons at known
positions b_i. The estimate minimizes the sum of squared range residuals:

    r_i(p) = ||p - b_i|| - z_i
    cost(p) = sum_i r_i(p)^2

Gauss-Newton linearizes each residual. Row i of the Jacobian J is the unit
vector from beacon i to p, and each step d solves the 2x2 normal equations

    (J^T J) d = -J^T r

The step is halved until the cost does not increase. The method is local:
a poor initial guess can lead to a local minimum. Collinear beacons are
rejected because positions mirrored across their line give equal ranges.
"""

from dataclasses import dataclass
from math import dist, hypot, sqrt
from typing import Optional, Sequence, Tuple

Point = Tuple[float, float]


@dataclass(frozen=True)
class Fix:
    position: Point
    rms_residual: float
    iterations: int
    converged: bool


def _cost(p: Point, beacons: Sequence[Point], ranges: Sequence[float]) -> float:
    return sum((dist(p, b) - z) ** 2 for b, z in zip(beacons, ranges))


def _collinear(beacons: Sequence[Point]) -> bool:
    mean_x = sum(x for x, _ in beacons) / len(beacons)
    mean_y = sum(y for _, y in beacons) / len(beacons)
    sxx = sum((x - mean_x) ** 2 for x, _ in beacons)
    syy = sum((y - mean_y) ** 2 for _, y in beacons)
    sxy = sum((x - mean_x) * (y - mean_y) for x, y in beacons)
    return sxx * syy - sxy ** 2 <= 1e-12 * (sxx + syy) ** 2


def _step(p: Point, beacons: Sequence[Point], ranges: Sequence[float]) -> Point:
    a = b = c = gx = gy = 0.0
    for beacon, z in zip(beacons, ranges):
        d = dist(p, beacon)
        if d == 0.0:
            continue  # The range gradient is undefined at a beacon.
        ux, uy = (p[0] - beacon[0]) / d, (p[1] - beacon[1]) / d
        a, b, c = a + ux * ux, b + ux * uy, c + uy * uy
        gx, gy = gx + ux * (d - z), gy + uy * (d - z)
    det = a * c - b * b
    if det <= 1e-12:
        raise ValueError("singular geometry at the current estimate")
    return (b * gy - c * gx) / det, (b * gx - a * gy) / det


def trilaterate(
    beacons: Sequence[Point],
    ranges: Sequence[float],
    initial: Optional[Point] = None,
    tolerance: float = 1e-9,
    max_iterations: int = 50,
) -> Fix:
    """Estimate position; the default initial guess is the beacon centroid."""
    if len(beacons) != len(ranges) or len(beacons) < 3:
        raise ValueError("need at least 3 beacons and one range per beacon")
    if any(z < 0 for z in ranges):
        raise ValueError("ranges must be non-negative")
    if _collinear(beacons):
        raise ValueError("beacons must not be collinear")
    n = len(beacons)
    p = initial or (sum(x for x, _ in beacons) / n,
                    sum(y for _, y in beacons) / n)

    def result(iterations: int, converged: bool) -> Fix:
        rms = sqrt(_cost(p, beacons, ranges) / n)
        return Fix(p, rms, iterations, converged)

    for iteration in range(1, max_iterations + 1):
        dx, dy = _step(p, beacons, ranges)
        scale, current = 1.0, _cost(p, beacons, ranges)
        while True:
            if scale * hypot(dx, dy) < tolerance:
                return result(iteration, True)
            trial = (p[0] + scale * dx, p[1] + scale * dy)
            if _cost(trial, beacons, ranges) <= current:
                break
            scale /= 2
        p = trial
    return result(max_iterations, False)
