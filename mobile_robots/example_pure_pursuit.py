import math

from pure_pursuit import closest_point, follow

path = [(0.0, 0.0), (5.0, 0.0), (5.0, 5.0)]

print("Following an L-shaped path with a 90 degree corner")
print("lookahead  steps  max error  mean error  goal miss")
for lookahead in (0.3, 0.8, 1.5):
    poses = follow(path, (0.0, 0.0, 0.0), lookahead)
    errors = [closest_point(path, pose[:2])[0] for pose in poses]
    miss = math.dist(poses[-1][:2], path[-1])
    print(f"{lookahead:9.1f}  {len(poses) - 1:5d}  {max(errors):9.3f}"
          f"  {sum(errors) / len(errors):10.3f}  {miss:9.3f}")
