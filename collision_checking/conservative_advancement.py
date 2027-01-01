"""Continuous collision checking by conservative advancement.

Checking a motion only at sampled poses can jump over thin obstacles.
Conservative advancement picks each step so that nothing can be skipped.

A rod (a line segment thickened by a radius, also called a capsule) moves
from a start pose to a goal pose as s goes from 0 to 1, with x, y and theta
interpolated linearly.  No point of the rod travels faster (per unit s) than

    L = hypot(dx, dy) + half_length * |dtheta|

so the clearance d(s) to the obstacles changes by at most L * |s' - s|.
If d(s) > 0, every s' with |s' - s| < d(s) / L is therefore collision-free,
and it is safe to advance by d(s) / L.

A clearance at or below `tolerance` counts as contact.  Each other step is
longer than tolerance / L, so the loop always terminates.  Near misses within
the tolerance are reported as hits.  Angles are not wrapped: going from 0 to
2*pi is a full turn.
"""

from dataclasses import dataclass
from math import cos, hypot, inf, sin
from typing import Sequence


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    theta: float


@dataclass(frozen=True)
class Circle:
    x: float
    y: float
    radius: float


@dataclass(frozen=True)
class Rod:
    half_length: float
    radius: float


@dataclass(frozen=True)
class Result:
    hit: bool
    fraction: float  # s at detected contact, or 1.0 if the motion is free
    checks: int  # number of clearance evaluations


def interpolate(start: Pose, goal: Pose, s: float) -> Pose:
    return Pose(start.x + s * (goal.x - start.x),
                start.y + s * (goal.y - start.y),
                start.theta + s * (goal.theta - start.theta))


def clearance(rod: Rod, pose: Pose, obstacles: Sequence[Circle]) -> float:
    """Smallest surface-to-surface distance; negative means overlap."""
    ux, uy = cos(pose.theta), sin(pose.theta)
    best = inf
    for circle in obstacles:
        rx, ry = circle.x - pose.x, circle.y - pose.y
        # Project the circle center onto the segment, clamped to its ends.
        t = max(-rod.half_length, min(rod.half_length, rx * ux + ry * uy))
        gap = hypot(rx - t * ux, ry - t * uy) - rod.radius - circle.radius
        best = min(best, gap)
    return best


def check_motion(rod: Rod, start: Pose, goal: Pose,
                 obstacles: Sequence[Circle],
                 tolerance: float = 1e-4) -> Result:
    """Find the first contact along the motion by conservative advancement."""
    if tolerance <= 0:
        raise ValueError("tolerance must be positive")
    speed_bound = (hypot(goal.x - start.x, goal.y - start.y)
                   + rod.half_length * abs(goal.theta - start.theta))
    s, checks = 0.0, 0
    while True:
        gap = clearance(rod, interpolate(start, goal, s), obstacles)
        checks += 1
        if gap <= tolerance:
            return Result(True, s, checks)
        if s >= 1.0 or speed_bound == 0.0:
            return Result(False, 1.0, checks)
        s = min(1.0, s + gap / speed_bound)
