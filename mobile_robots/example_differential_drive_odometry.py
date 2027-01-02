import math

from differential_drive_odometry import Pose, update_euler, update_exact

WHEEL_BASE = 0.5
RADIUS = 1.0


def half_circle_error(update, steps: int) -> float:
    """Drive a left half circle and return the final position error."""
    angle = math.pi / steps
    left = (RADIUS - WHEEL_BASE / 2) * angle
    right = (RADIUS + WHEEL_BASE / 2) * angle
    pose = Pose()
    for _ in range(steps):
        pose = update(pose, left, right, WHEEL_BASE)
    return math.hypot(pose.x, pose.y - 2 * RADIUS)


print("Final position error after a half circle of radius 1 m")
print(f"{'steps':>5}  {'Euler (m)':>10}  {'exact arc (m)':>13}")
for steps in (2, 4, 8, 16, 64):
    euler = half_circle_error(update_euler, steps)
    exact = half_circle_error(update_exact, steps)
    print(f"{steps:>5}  {euler:>10.5f}  {exact:>13.5f}")
