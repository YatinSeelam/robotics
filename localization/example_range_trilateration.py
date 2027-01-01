from math import dist
from random import Random

from range_trilateration import trilaterate

beacons = [(0.0, 0.0), (10.0, 0.0), (0.0, 10.0), (10.0, 10.0)]
truth = (3.0, 7.0)
rng = Random(7)

print(f"true position: {truth}")
print("noise std | estimate        | error | rms residual")
for sigma in [0.0, 0.05, 0.2, 0.5]:
    ranges = [max(0.0, dist(truth, b) + rng.gauss(0.0, sigma)) for b in beacons]
    fix = trilaterate(beacons, ranges)
    x, y = fix.position
    error = dist(fix.position, truth)
    print(f"{sigma:9.2f} | ({x:5.2f}, {y:5.2f})  | {error:5.3f} | "
          f"{fix.rms_residual:5.3f}")
