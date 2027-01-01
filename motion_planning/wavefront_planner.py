"""Wavefront (grid brushfire) motion planning on an occupancy grid.

A wave expands outward from the goal through free cells. Each cell receives
its cost-to-go d, the fewest 4-connected moves needed to reach the goal:

    d(goal) = 0
    d(c)    = 1 + min(d(n) for n in free_neighbors(c))    for c != goal

Because every move costs 1, breadth-first search solves these equations
exactly. From any cell with a finite value, repeatedly stepping to a neighbor
with value d - 1 yields a shortest path. The field has no false local minima,
and one field serves every start position that shares the same goal.

Grid cells are 0 (free) or 1 (occupied), addressed as (row, column).
Building the field takes O(rows * columns) time and memory.
"""

from collections import deque
from typing import Iterator, Optional, Sequence

Cell = tuple[int, int]
Grid = Sequence[Sequence[int]]
Field = list[list[Optional[int]]]


def neighbors(cell: Cell, rows: int, cols: int) -> Iterator[Cell]:
    """Yield the in-bounds 4-connected neighbors of a cell."""
    row, col = cell
    for d_row, d_col in ((-1, 0), (0, 1), (1, 0), (0, -1)):
        r, c = row + d_row, col + d_col
        if 0 <= r < rows and 0 <= c < cols:
            yield r, c


def in_bounds(cell: Cell, rows: int, cols: int) -> bool:
    return 0 <= cell[0] < rows and 0 <= cell[1] < cols


def wavefront(grid: Grid, goal: Cell) -> Field:
    """Return the cost-to-go field; None marks obstacles and unreachable cells."""
    if not grid or not grid[0]:
        raise ValueError("grid must be non-empty")
    rows, cols = len(grid), len(grid[0])
    if any(len(row) != cols for row in grid):
        raise ValueError("grid must be rectangular")
    if not in_bounds(goal, rows, cols) or grid[goal[0]][goal[1]]:
        raise ValueError("goal must be a free cell inside the grid")

    field: Field = [[None] * cols for _ in range(rows)]
    field[goal[0]][goal[1]] = 0
    frontier = deque([goal])
    while frontier:
        row, col = frontier.popleft()
        distance = field[row][col]
        assert distance is not None
        for r, c in neighbors((row, col), rows, cols):
            if not grid[r][c] and field[r][c] is None:
                field[r][c] = distance + 1
                frontier.append((r, c))
    return field


def descend(field: Field, start: Cell) -> Optional[list[Cell]]:
    """Follow the field from start to the goal; None if no path exists."""
    rows, cols = len(field), len(field[0])
    if not in_bounds(start, rows, cols):
        raise ValueError("start must be inside the grid")
    distance = field[start[0]][start[1]]
    if distance is None:
        return None

    path = [start]
    while distance > 0:
        distance -= 1
        path.append(next(
            (r, c) for r, c in neighbors(path[-1], rows, cols)
            if field[r][c] == distance
        ))
    return path
