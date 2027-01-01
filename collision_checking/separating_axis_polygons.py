"""Separating Axis Theorem (SAT) for convex polygons in the plane.

Two convex polygons have disjoint interiors if and only if there is a line
onto which their projections do not overlap. For polygons it is enough to
test the unit normals n of every edge of both shapes.

The projection of polygon P onto n is the interval
    [min(p . n for p in P), max(p . n for p in P)].

For intervals [a0, a1] and [b0, b1], shape A can be freed along n by moving
it a distance a1 - b0 toward -n, or b1 - a0 toward +n. If either distance is
zero or negative, n is a separating axis. Otherwise, the smallest distance
over all axes and both directions gives the minimum translation vector.
Using both distances also handles one interval containing the other.

Polygons must be convex, with vertices listed in order (either winding).
Convexity is assumed, not checked. Touching shapes do not count as colliding.
"""

import math
from typing import Optional, Sequence

Point = tuple[float, float]


def edge_normals(polygon: Sequence[Point]) -> list[Point]:
    """Return one unit normal for each edge of the polygon."""
    if len(polygon) < 3:
        raise ValueError("a polygon needs at least 3 vertices")
    normals = []
    for i, (x1, y1) in enumerate(polygon):
        x0, y0 = polygon[i - 1]
        length = math.hypot(x1 - x0, y1 - y0)
        if length == 0.0:
            raise ValueError("polygon has a zero-length edge")
        normals.append(((y1 - y0) / length, (x0 - x1) / length))
    return normals


def project(polygon: Sequence[Point], axis: Point) -> tuple[float, float]:
    """Return the interval covered by the polygon along a unit axis."""
    dots = [x * axis[0] + y * axis[1] for x, y in polygon]
    return min(dots), max(dots)


def translate(polygon: Sequence[Point], offset: Point) -> list[Point]:
    """Return a copy of the polygon shifted by offset."""
    return [(x + offset[0], y + offset[1]) for x, y in polygon]


def minimum_translation(
    a: Sequence[Point], b: Sequence[Point], tolerance: float = 1e-9
) -> Optional[Point]:
    """Return the shortest shift of `a` that separates it from `b`.

    Returns None if the shapes are separated, touching, or overlap by no
    more than `tolerance` along some axis.
    """
    best_depth = math.inf
    best_shift: Point = (0.0, 0.0)
    for nx, ny in edge_normals(a) + edge_normals(b):
        a_min, a_max = project(a, (nx, ny))
        b_min, b_max = project(b, (nx, ny))
        backward = a_max - b_min
        forward = b_max - a_min
        depth = min(backward, forward)
        if depth <= tolerance:
            return None
        if depth < best_depth:
            best_depth = depth
            signed = -depth if backward < forward else depth
            best_shift = (signed * nx, signed * ny)
    return best_shift
