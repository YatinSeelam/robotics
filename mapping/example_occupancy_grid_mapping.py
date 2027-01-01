import math

from occupancy_grid_mapping import OccupancyGrid


def wall_distance(x: float, y: float, angle: float) -> float:
    """Distance to the walls of a rectangular room."""
    c, s = math.cos(angle), math.sin(angle)
    tx = ((9.75 if c > 0 else 0.25) - x) / c if abs(c) > 1e-9 else math.inf
    ty = ((4.75 if s > 0 else 0.25) - y) / s if abs(s) > 1e-9 else math.inf
    return min(tx, ty)


grid = OccupancyGrid(width=20, height=10, resolution=0.5)
for x, y in [(2.25, 2.25), (7.25, 2.75)]:
    for _ in range(3):
        for k in range(180):
            bearing = math.radians(2 * k)
            distance = wall_distance(x, y, bearing)
            grid.update_beam((x, y, 0.0), bearing, distance, max_range=12.0)

print("# occupied   . free   ? uncertain")
for j in reversed(range(grid.height)):
    row = ""
    for i in range(grid.width):
        p = grid.probability((i, j))
        row += "#" if p > 0.65 else "." if p < 0.35 else "?"
    print(row)
