"""Histogram (discrete Bayes) filter on a circular corridor.

The corridor is split into n cells. The belief b[i] is the probability that
the robot is in cell i. Unlike a Kalman filter, this representation can hold
several separate hypotheses at once, which is useful when many places look
alike.

Two steps alternate:

Predict (motion), a circular convolution with the motion distribution p(k)
of moving k cells:

    b_pred[i] = sum_k p(k) * b[(i - k) mod n]

Update (measurement), Bayes' rule with sensor likelihood p(z | i):

    b_new[i] = p(z | i) * b_pred[i] / sum_j p(z | j) * b_pred[j]

Here the sensor reports whether there is a door beside the robot, and the
report is correct with probability `accuracy`.

Prediction never decreases the entropy of the belief, because each new value
is a weighted average under a doubly stochastic circulant matrix. A
measurement reduces entropy on average, although one particular reading can
increase it. Each step costs O(n * m) for n cells and m motion outcomes.
"""

import math
from typing import Mapping, Sequence


def uniform_belief(cells: int) -> list[float]:
    """Return a belief expressing no knowledge of the position."""
    if cells <= 0:
        raise ValueError("cells must be positive")
    return [1.0 / cells] * cells


def predict(belief: Sequence[float], motion: Mapping[int, float]) -> list[float]:
    """Shift and blur the belief by a distribution over cell displacements."""
    if any(p < 0.0 for p in motion.values()):
        raise ValueError("motion probabilities must be non-negative")
    if not math.isclose(sum(motion.values()), 1.0, abs_tol=1e-9):
        raise ValueError("motion probabilities must sum to 1")
    cells = len(belief)
    return [
        sum(p * belief[(i - step) % cells] for step, p in motion.items())
        for i in range(cells)
    ]


def update(
    belief: Sequence[float],
    doors: Sequence[bool],
    sees_door: bool,
    accuracy: float,
) -> list[float]:
    """Weight each cell by how well it explains the door reading."""
    if len(belief) != len(doors):
        raise ValueError("belief and map must have the same length")
    if not 0.0 <= accuracy <= 1.0:
        raise ValueError("accuracy must be between 0 and 1")
    weighted = [
        prior * (accuracy if door == sees_door else 1.0 - accuracy)
        for prior, door in zip(belief, doors)
    ]
    total = sum(weighted)
    if total == 0.0:
        raise ValueError("measurement is impossible under this belief")
    return [value / total for value in weighted]


def most_likely_cell(belief: Sequence[float]) -> int:
    """Return the index of the most probable cell (first one on ties)."""
    return max(range(len(belief)), key=lambda i: belief[i])


def entropy(belief: Sequence[float]) -> float:
    """Shannon entropy in bits; lower means a more concentrated belief."""
    return -sum(p * math.log2(p) for p in belief if p > 0.0)
