"""Pure pursuit path following for a unicycle-model mobile robot.

The robot chases a target on a polyline, one lookahead distance L away.
With the target at lateral offset y_r in the robot frame and distance d,
the arc tangent to the heading and passing through the target has curvature

    y_r = -sin(theta) * (tx - x) + cos(theta) * (ty - y)
    kappa = 2 * y_r / d**2          (d equals L except near the path ends
                                     or when the robot is far off the path)

At speed v the turn rate is omega = v * kappa.  A short L tracks tightly but
can oscillate when actuation lags; a long L is smoother but cuts corners.
Progress along the path never decreases.  A target directly behind the robot
gives zero curvature, so start with the path roughly ahead.
"""
import math

Point = tuple[float, float]
Pose = tuple[float, float, float]  # x, y, heading in radians


def closest_point(path: list[Point], position: Point,
                  start_s: float = 0.0) -> tuple[float, float, int, Point]:
    """Return (distance, arc length, segment index, point) at or after start_s."""
    best = (math.dist(position, path[-1]), 0.0, len(path) - 2, path[-1])
    travelled = 0.0
    found = False
    for i, (a, b) in enumerate(zip(path, path[1:])):
        length = math.dist(a, b)
        if length > 0 and travelled + length >= start_s:
            dx, dy = b[0] - a[0], b[1] - a[1]
            t = ((position[0] - a[0]) * dx + (position[1] - a[1]) * dy) / length**2
            t = min(1.0, max(t, (start_s - travelled) / length, 0.0))
            point = (a[0] + t * dx, a[1] + t * dy)
            distance = math.dist(position, point)
            if not found or distance < best[0]:
                best = (distance, travelled + t * length, i, point)
                found = True
        travelled += length
    if not found:  # start_s is at or beyond the end of the path
        best = (best[0], travelled, best[2], best[3])
    return best


def lookahead_point(path: list[Point], position: Point, lookahead: float,
                    start_s: float = 0.0) -> tuple[Point, float]:
    """Return (target, progress): where the path leaves the lookahead circle."""
    distance, progress, index, nearest = closest_point(path, position, start_s)
    if distance > lookahead:
        return nearest, progress  # too far away: head back to the path
    for a, b in zip(path[index:], path[index + 1:]):
        if math.dist(position, b) < lookahead:
            continue
        # Larger root of |a + t * (b - a) - position| = lookahead.
        dx, dy = b[0] - a[0], b[1] - a[1]
        fx, fy = a[0] - position[0], a[1] - position[1]
        qa = dx * dx + dy * dy
        qb = 2 * (fx * dx + fy * dy)
        qc = fx * fx + fy * fy - lookahead**2
        t = (-qb + math.sqrt(max(0.0, qb * qb - 4 * qa * qc))) / (2 * qa)
        return (a[0] + t * dx, a[1] + t * dy), progress
    return path[-1], progress


def curvature(pose: Pose, target: Point) -> float:
    """Signed curvature (positive turns left) of the arc to the target."""
    x, y, theta = pose
    dx, dy = target[0] - x, target[1] - y
    d_squared = dx * dx + dy * dy
    lateral = -math.sin(theta) * dx + math.cos(theta) * dy
    return 2 * lateral / d_squared if d_squared > 0 else 0.0


def drive_arc(pose: Pose, distance: float, kappa: float) -> Pose:
    """Move exactly along an arc of the given length and curvature."""
    x, y, theta = pose
    new_theta = theta + distance * kappa
    if abs(distance * kappa) < 1e-9:
        return x + distance * math.cos(theta), y + distance * math.sin(theta), new_theta
    return (x + (math.sin(new_theta) - math.sin(theta)) / kappa,
            y - (math.cos(new_theta) - math.cos(theta)) / kappa,
            new_theta)


def follow(path: list[Point], pose: Pose, lookahead: float, step: float = 0.05,
           tolerance: float = 0.05, max_steps: int = 2000) -> list[Pose]:
    """Simulate until within tolerance of the path end, or max_steps."""
    if len(path) < 2 or lookahead <= 0 or not 0 < step <= 2 * tolerance:
        raise ValueError("need 2+ points, lookahead > 0, 0 < step <= 2*tolerance")
    total = sum(math.dist(a, b) for a, b in zip(path, path[1:]))
    poses, progress = [pose], 0.0
    for _ in range(max_steps):
        target, progress = lookahead_point(path, pose[:2], lookahead, progress)
        if total - progress <= lookahead and math.dist(pose[:2], path[-1]) <= tolerance:
            break
        pose = drive_arc(pose, step, curvature(pose, target))
        poses.append(pose)
    return poses
