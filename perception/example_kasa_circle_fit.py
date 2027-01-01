import random
from math import cos, radians, sin
from statistics import mean

from kasa_circle_fit import fit_circle

TRUE_RADIUS = 0.15
NOISE_STD = 0.003
rng = random.Random(1)


def noisy_arc(span_deg: float, count: int = 40) -> list[tuple[float, float]]:
    points = []
    for i in range(count):
        angle = radians(180 - span_deg / 2 + span_deg * i / (count - 1))
        x = 2.0 + TRUE_RADIUS * cos(angle) + rng.gauss(0, NOISE_STD)
        y = TRUE_RADIUS * sin(angle) + rng.gauss(0, NOISE_STD)
        points.append((x, y))
    return points


print(f"true radius {TRUE_RADIUS} m, noise std {NOISE_STD} m, 200 trials")
print("arc (deg)  mean radius (m)  mean RMS error (m)")
for span in (60, 90, 120, 180):
    scans = [noisy_arc(span) for _ in range(200)]
    fits = [fit_circle(scan) for scan in scans]
    radius = mean(c.radius for c in fits)
    error = mean(c.rms_error(s) for c, s in zip(fits, scans))
    print(f"{span:9d}  {radius:15.4f}  {error:18.4f}")
