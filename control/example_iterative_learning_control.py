import math

from iterative_learning_control import contraction_bound, run_ilc

HORIZON = 30
A, B, GAIN = 0.4, 0.5, 1.2

reference = [math.sin(2.0 * math.pi * (k + 1) / HORIZON) for k in range(HORIZON)]
disturbance = [0.3 if 10 <= k < 20 else 0.0 for k in range(HORIZON)]

result = run_ilc(A, B, reference, GAIN, 12, disturbance)

print(f"contraction bound: {contraction_bound(A, B, GAIN, HORIZON):.3f}")
print("trial  max error")
for trial, error in enumerate(result.max_errors):
    bar = "#" * round(40 * error / result.max_errors[0])
    print(f"{trial:5d}  {error:9.6f}  {bar}")
