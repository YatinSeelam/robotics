"""Levenberg-Marquardt trilateration: locate a 2D point from beacon ranges.

Given beacons b_i and measured distances d_i, minimise

    cost(p) = 1/2 * sum_i r_i(p)^2,    r_i(p) = |p - b_i| - d_i

Each Jacobian row is the unit vector J_i = (p - b_i) / |p - b_i|.
A step delta solves the damped normal equations

    (J^T J + lam * I) delta = -J^T r

A small lam gives a Gauss-Newton step. A large lam gives a short step
along the negative gradient. A step is accepted only if it lowers the
cost, after which lam shrinks; otherwise lam grows and we try again.

This is a local method. The result can depend on the starting point. With
collinear beacons, mirror-image positions explain the ranges equally well,
and a start on the beacon line stays on it.
"""

from dataclasses import dataclass
from math import dist, hypot
from typing import Optional, Sequence

Point = tuple[float, float]


@dataclass(frozen=True)
class Fix:
    position: Point
    cost: float
    converged: bool
    history: list[tuple[Point, float]]  # start, then every accepted step


def range_cost(p: Point, beacons: Sequence[Point], ranges: Sequence[float]) -> float:
    return 0.5 * sum((dist(p, b) - d) ** 2 for b, d in zip(beacons, ranges))


def cost_gradient(p: Point, beacons: Sequence[Point],
                  ranges: Sequence[float]) -> tuple[Point, tuple[float, float, float]]:
    """Return J^T r and the entries (xx, xy, yy) of J^T J."""
    gx = gy = xx = xy = yy = 0.0
    for b, d in zip(beacons, ranges):
        length = dist(p, b)
        if length == 0.0:
            continue  # the direction is undefined exactly on a beacon
        jx, jy = (p[0] - b[0]) / length, (p[1] - b[1]) / length
        residual = length - d
        gx += jx * residual
        gy += jy * residual
        xx += jx * jx
        xy += jx * jy
        yy += jy * jy
    return (gx, gy), (xx, xy, yy)


def trilaterate(beacons: Sequence[Point], ranges: Sequence[float],
                start: Optional[Point] = None, tolerance: float = 1e-10,
                max_iterations: int = 100) -> Fix:
    """Fit a position to the ranges, starting at the beacon centroid by default."""
    if len(beacons) < 3 or len(beacons) != len(ranges):
        raise ValueError("need at least 3 beacons and one range per beacon")
    if any(d < 0 for d in ranges):
        raise ValueError("ranges must be non-negative")
    if start is None:
        start = (sum(x for x, _ in beacons) / len(beacons),
                 sum(y for _, y in beacons) / len(beacons))
    p, cost, lam = start, range_cost(start, beacons, ranges), 1e-3
    history = [(p, cost)]
    for _ in range(max_iterations):
        (gx, gy), (xx, xy, yy) = cost_gradient(p, beacons, ranges)
        if hypot(gx, gy) < tolerance:
            return Fix(p, cost, True, history)
        a, c = xx + lam, yy + lam
        det = a * c - xy * xy
        dx, dy = (xy * gy - c * gx) / det, (xy * gx - a * gy) / det
        if hypot(dx, dy) < tolerance:
            return Fix(p, cost, True, history)
        trial = (p[0] + dx, p[1] + dy)
        trial_cost = range_cost(trial, beacons, ranges)
        if trial_cost < cost:
            p, cost, lam = trial, trial_cost, max(lam / 10, 1e-9)
            history.append((p, cost))
        else:
            lam *= 10
    return Fix(p, cost, False, history)
