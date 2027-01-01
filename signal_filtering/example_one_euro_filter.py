import random

from one_euro_filter import OneEuroFilter

DT = 0.02
rng = random.Random(7)
fixed = OneEuroFilter(min_cutoff=0.5, beta=0.0)
adaptive = OneEuroFilter(min_cutoff=0.5, beta=1.0)

print(" time   truth   noisy   fixed  adaptive")
for n in range(151):
    t = n * DT
    # Rest for 1 s, move at 5 units/s for 1 s, then rest again.
    truth = 5.0 * min(max(t - 1.0, 0.0), 1.0)
    noisy = truth + rng.gauss(0.0, 0.1)
    a = fixed.update(noisy, DT)
    b = adaptive.update(noisy, DT)
    if n % 10 == 0:
        print(f"{t:5.1f} {truth:7.2f} {noisy:7.2f} {a:7.2f} {b:9.2f}")
