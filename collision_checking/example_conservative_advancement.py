from math import pi

from conservative_advancement import (
    Circle, Pose, Rod, check_motion, clearance, interpolate)

rod = Rod(half_length=1.0, radius=0.05)
start, goal = Pose(-5.0, 0.0, pi / 2), Pose(5.0, 0.0, pi / 2)
obstacles = [Circle(0.0, 0.5, 0.05)]

print("method                    hit    checks")
for samples in (4, 8, 16):
    hit = any(
        clearance(rod, interpolate(start, goal, i / (samples - 1)),
                  obstacles) <= 0
        for i in range(samples))
    label = f"{samples} uniform samples"
    print(f"{label:<26}{str(hit):<7}{samples}")

result = check_motion(rod, start, goal, obstacles)
print(f"{'conservative advancement':<26}{str(result.hit):<7}{result.checks}")
print(f"first contact at s = {result.fraction:.4f}")
