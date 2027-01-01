from math import dist

from levenberg_marquardt_trilateration import trilaterate

beacons = [(0.0, 0.0), (10.0, 0.0), (0.0, 10.0), (10.0, 10.0)]
truth = (3.0, 4.0)
noise = [0.10, -0.08, 0.05, 0.12]
ranges = [dist(truth, beacon) + error for beacon, error in zip(beacons, noise)]

fix = trilaterate(beacons, ranges, start=(9.0, 1.0))

print("step        x        y         cost   distance to truth")
for step, (position, cost) in enumerate(fix.history):
    x, y = position
    print(f"{step:4d} {x:8.4f} {y:8.4f} {cost:12.6f} {dist(position, truth):12.4f}")

print(f"\nconverged: {fix.converged}")
print("Noisy ranges leave a nonzero cost and a small position error.")
