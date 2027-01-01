"""Occupancy grid mapping with known robot poses.

Each cell stores the log-odds that it is occupied:

    l = log(p / (1 - p))

Assuming independent cells and measurements, Bayes' rule becomes a sum:

    l_t = l_(t-1) + logit(p(occupied | z_t)) - logit(prior)

With a prior of 0.5, logit(prior) is zero. A range beam lowers the log-odds of
the cells it passes through and raises the log-odds of the cell where it ends.
A reading at or beyond max_range is a miss, so it only clears cells.
Log-odds are clamped so that the map can still change after many updates.

Probability is recovered with p = 1 / (1 + exp(-l)).
Cell (i, j) covers [i*r, (i+1)*r) x [j*r, (j+1)*r) for resolution r.
Rays are traced between cell indices with Bresenham's line algorithm, which
approximates the exact set of cells crossed by the continuous beam.
"""
import math

Cell = tuple[int, int]
Pose = tuple[float, float, float]  # x, y, heading in radians


def logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def bresenham(start: Cell, end: Cell) -> list[Cell]:
    """Return the 8-connected line of cells from start to end, inclusive."""
    x, y = start
    dx, dy = abs(end[0] - x), -abs(end[1] - y)
    step_x = 1 if end[0] >= x else -1
    step_y = 1 if end[1] >= y else -1
    error = dx + dy
    cells = [(x, y)]
    while (x, y) != end:
        doubled = 2 * error
        if doubled >= dy:
            error += dy
            x += step_x
        if doubled <= dx:
            error += dx
            y += step_y
        cells.append((x, y))
    return cells


class OccupancyGrid:
    def __init__(self, width: int, height: int, resolution: float,
                 p_hit: float = 0.7, p_miss: float = 0.4,
                 limit: float = 4.0) -> None:
        if width <= 0 or height <= 0 or resolution <= 0 or limit <= 0:
            raise ValueError("sizes, resolution and limit must be positive")
        if not 0.0 < p_miss < 0.5 < p_hit < 1.0:
            raise ValueError("need 0 < p_miss < 0.5 < p_hit < 1")
        self.width, self.height = width, height
        self.resolution = resolution
        self.limit = limit
        self.hit, self.miss = logit(p_hit), logit(p_miss)
        self.log_odds = [[0.0] * width for _ in range(height)]

    def cell_of(self, x: float, y: float) -> Cell:
        return (math.floor(x / self.resolution),
                math.floor(y / self.resolution))

    def contains(self, cell: Cell) -> bool:
        return 0 <= cell[0] < self.width and 0 <= cell[1] < self.height

    def probability(self, cell: Cell) -> float:
        if not self.contains(cell):
            raise IndexError("cell outside grid")
        return 1.0 / (1.0 + math.exp(-self.log_odds[cell[1]][cell[0]]))

    def _add(self, cell: Cell, delta: float) -> None:
        if self.contains(cell):
            i, j = cell
            value = self.log_odds[j][i] + delta
            self.log_odds[j][i] = max(-self.limit, min(self.limit, value))

    def update_beam(self, pose: Pose, bearing: float, distance: float,
                    max_range: float) -> None:
        """Fuse one beam; bearing is measured relative to the heading."""
        if not distance >= 0 or not 0 < max_range < math.inf:
            raise ValueError("invalid distance or max_range")
        x, y, heading = pose
        angle = heading + bearing
        length = min(distance, max_range)
        end = self.cell_of(x + length * math.cos(angle),
                           y + length * math.sin(angle))
        cells = bresenham(self.cell_of(x, y), end)
        if distance < max_range:
            self._add(cells.pop(), self.hit)
        for cell in cells:
            self._add(cell, self.miss)
