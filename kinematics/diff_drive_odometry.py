"""Differential-drive odometry using exact circular-arc integration.

A robot with two wheels separated by track width b moves its wheels by
distances s_l and s_r. The center travels an arc length s and turns by dθ:

    s  = (s_r + s_l) / 2
    dθ = (s_r - s_l) / b

If the wheel speed ratio is constant during the step, the path is a circular
arc (or a straight line). The straight chord joining its endpoints has length
s * sin(dθ/2) / (dθ/2) and points along the mid-step heading θ + dθ/2:

    x' = x + chord * cos(θ + dθ/2)
    y' = y + chord * sin(θ + dθ/2)
    θ' = θ + dθ

This form avoids dividing by dθ to find the turn radius, so it stays well
behaved for straight-line motion. Forward Euler instead moves the full
distance s along the old heading θ, which causes error on curved paths.
"""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Pose:
    """Planar pose: position in meters and heading in radians."""

    x: float = 0.0
    y: float = 0.0
    theta: float = 0.0


def wrap_angle(angle: float) -> float:
    """Wrap an angle to the interval [-pi, pi]."""
    return math.remainder(angle, math.tau)


def _motion(left: float, right: float, track: float) -> tuple[float, float]:
    """Return center travel and heading change for one step."""
    if track <= 0:
        raise ValueError("track width must be positive")
    return (right + left) / 2.0, (right - left) / track


def _sinc(angle: float) -> float:
    """Return sin(angle) / angle, using a series near zero."""
    if abs(angle) < 1e-4:
        return 1.0 - angle * angle / 6.0
    return math.sin(angle) / angle


def step_exact(pose: Pose, left: float, right: float, track: float) -> Pose:
    """Advance a pose along the exact arc given by the wheel distances."""
    distance, turn = _motion(left, right, track)
    chord = distance * _sinc(turn / 2.0)
    heading = pose.theta + turn / 2.0
    return Pose(
        pose.x + chord * math.cos(heading),
        pose.y + chord * math.sin(heading),
        wrap_angle(pose.theta + turn),
    )


def step_euler(pose: Pose, left: float, right: float, track: float) -> Pose:
    """Advance a pose with the first-order forward Euler approximation."""
    distance, turn = _motion(left, right, track)
    return Pose(
        pose.x + distance * math.cos(pose.theta),
        pose.y + distance * math.sin(pose.theta),
        wrap_angle(pose.theta + turn),
    )


def wheel_distances(
    distance: float, turn: float, track: float
) -> tuple[float, float]:
    """Inverse kinematics: return (left, right) for a travel and turn."""
    if track <= 0:
        raise ValueError("track width must be positive")
    offset = turn * track / 2.0
    return distance - offset, distance + offset
