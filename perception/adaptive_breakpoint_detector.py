"""Adaptive breakpoint detection for ordered 2D range scans.

A scanner with a fixed angular step dphi produces points that spread farther
apart as range grows, so one fixed distance threshold cannot suit both near
and far objects. The adaptive breakpoint detector imagines the worst-case
surface still considered continuous: a line meeting the previous beam at a
small angle lam. Intersecting that line with the next beam and adding a noise
margin gives the threshold

    d_max = r_prev * sin(dphi) / sin(lam - dphi) + 3 * sigma

where r_prev is the previous range and sigma is the range noise standard
deviation. A new segment starts when |p_n - p_prev| > d_max, or after an
invalid return. The method requires 0 < dphi < lam < pi. The scan is treated
as open: its last and first beams are never joined.
"""

import math
from dataclasses import dataclass
from typing import List, Sequence, Tuple

Point = Tuple[float, float]


@dataclass(frozen=True)
class Segment:
    """A run of consecutive scan points judged to lie on one surface."""

    start_index: int
    points: Tuple[Point, ...]

    @property
    def centroid(self) -> Point:
        count = len(self.points)
        return (sum(x for x, _ in self.points) / count,
                sum(y for _, y in self.points) / count)


def breakpoint_threshold(previous_range: float, angle_step: float,
                         lam: float, sigma: float) -> float:
    """Largest gap at which two neighbouring points remain connected."""
    if not 0.0 < angle_step < lam < math.pi:
        raise ValueError("require 0 < angle_step < lam < pi")
    if sigma < 0.0:
        raise ValueError("sigma must be non-negative")
    spread = math.sin(angle_step) / math.sin(lam - angle_step)
    return previous_range * spread + 3.0 * sigma


def segment_scan(ranges: Sequence[float], start_angle: float,
                 angle_step: float, lam: float = math.radians(10.0),
                 sigma: float = 0.01, max_range: float = 30.0,
                 min_points: int = 2) -> List[Segment]:
    """Split a counter-clockwise scan into segments in the sensor frame.

    Returns that are non-finite, not positive, or at least max_range are
    invalid. Segments with fewer than min_points points are discarded.
    """
    breakpoint_threshold(0.0, angle_step, lam, sigma)  # validate parameters
    segments: List[Segment] = []
    current: List[Point] = []
    first_index = 0
    previous_range = 0.0

    def close_current() -> None:
        if current and len(current) >= min_points:
            segments.append(Segment(first_index, tuple(current)))
        current.clear()

    for index, distance in enumerate(ranges):
        if not (math.isfinite(distance) and 0.0 < distance < max_range):
            close_current()
            continue
        angle = start_angle + index * angle_step
        point = (distance * math.cos(angle), distance * math.sin(angle))
        if current:
            limit = breakpoint_threshold(previous_range, angle_step, lam, sigma)
            if math.dist(point, current[-1]) > limit:
                close_current()
        if not current:
            first_index = index
        current.append(point)
        previous_range = distance

    close_current()
    return segments
