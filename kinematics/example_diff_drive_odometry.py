import math

from diff_drive_odometry import Pose, step_euler, step_exact, wheel_distances

TRACK = 0.5
RADIUS = 1.0

print("Half circle of radius 1 m, true end point (0, 2)")
print(f"{'steps':>5} {'exact error (m)':>16} {'Euler error (m)':>16}")

for steps in (2, 8, 32, 128):
    turn = math.pi / steps
    left, right = wheel_distances(RADIUS * turn, turn, TRACK)
    exact = euler = Pose()
    for _ in range(steps):
        exact = step_exact(exact, left, right, TRACK)
        euler = step_euler(euler, left, right, TRACK)
    exact_error = math.hypot(exact.x, exact.y - 2 * RADIUS)
    euler_error = math.hypot(euler.x, euler.y - 2 * RADIUS)
    print(f"{steps:>5} {exact_error:>16.2e} {euler_error:>16.2e}")
