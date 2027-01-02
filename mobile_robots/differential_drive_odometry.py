"""Differential drive odometry using exact circular-arc integration.

A differential drive robot has two wheels separated by a distance b (the
wheel base). If the left and right wheels travel d_l and d_r during one
step, the robot centre travels d and its heading changes by dtheta:

    d      = (d_r + d_l) / 2
    dtheta = (d_r - d_l) / b

When the ratio of wheel speeds is constant over the step, the centre moves
along a circular arc. The straight chord of that arc has length and direction

    chord   = d * sin(dtheta / 2) / (dtheta / 2)
    bearing = theta + dtheta / 2

so the pose update is x += chord * cos(bearing), y += chord * sin(bearing).
As dtheta approaches 0, chord approaches d (straight-line motion).

Forward Euler instead moves the full distance d along the old heading theta,
which introduces error whenever the robot is turning.

Angles are in radians, counterclockwise positive. Headings are wrapped to
the interval [-pi, pi].
"""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Pose:
    """Planar pose: position (x, y) and heading theta."""

    x: float = 0.0
    y: float = 0.0
    theta: float = 0.0


def wrap_angle(angle: float) -> float:
    """Return the equivalent angle in [-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


def ticks_to_distance(ticks: int, ticks_per_rev: int, wheel_radius: float) -> float:
    """Convert signed encoder ticks to distance rolled by a wheel."""
    if ticks_per_rev <= 0 or wheel_radius <= 0:
        raise ValueError("ticks_per_rev and wheel_radius must be positive")
    return 2.0 * math.pi * wheel_radius * ticks / ticks_per_rev


def _body_motion(d_left: float, d_right: float, wheel_base: float) -> tuple[float, float]:
    """Return (centre distance, heading change) for one step."""
    if wheel_base <= 0:
        raise ValueError("wheel_base must be positive")
    return (d_right + d_left) / 2.0, (d_right - d_left) / wheel_base


def update_exact(pose: Pose, d_left: float, d_right: float, wheel_base: float) -> Pose:
    """Advance the pose along a circular arc."""
    distance, dtheta = _body_motion(d_left, d_right, wheel_base)
    half = dtheta / 2.0
    # The limit of sin(a) / a at a = 0 is 1.
    chord = distance if abs(half) < 1e-9 else distance * math.sin(half) / half
    bearing = pose.theta + half
    return Pose(
        pose.x + chord * math.cos(bearing),
        pose.y + chord * math.sin(bearing),
        wrap_angle(pose.theta + dtheta),
    )


def update_euler(pose: Pose, d_left: float, d_right: float, wheel_base: float) -> Pose:
    """Advance the pose with the first-order forward Euler approximation."""
    distance, dtheta = _body_motion(d_left, d_right, wheel_base)
    return Pose(
        pose.x + distance * math.cos(pose.theta),
        pose.y + distance * math.sin(pose.theta),
        wrap_angle(pose.theta + dtheta),
    )
