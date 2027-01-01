"""P-type iterative learning control (ILC) for a task that repeats.

When a system performs the same finite motion again and again, the tracking
error of one trial can be used to correct the input of the next one.

Plant, for samples k = 0..N-1, restarting from x[0] = 0 on every trial:
    x[k+1] = a*x[k] + b*u[k] + d[k]
where d is a disturbance that is identical in every trial.

Learning law for trial j, with error e_j[k] = r[k] - x_j[k]:
    u_{j+1}[k] = u_j[k] + gain * e_j[k+1]
The one-step shift matters: u[k] first affects the state at k+1.

Subtracting two consecutive trials cancels d and gives
    e_{j+1}[k+1] = (1 - gain*b) * e_j[k+1]
                   - gain*b * sum_{i<k} a^(k-i) * e_j[i+1]
This lower-triangular map has all eigenvalues equal to 1 - gain*b, so the
error converges to zero for every reference when |1 - gain*b| < 1.
Eigenvalues do not rule out large transient growth between trials. A
sufficient condition for the maximum error never to grow is
    |1 - gain*b| + |gain*b| * sum_{m=1}^{N-1} |a|^m < 1
"""

from dataclasses import dataclass
from typing import List, Optional, Sequence


@dataclass(frozen=True)
class ILCResult:
    """Final input and the maximum absolute error of every simulated trial."""

    inputs: List[float]
    max_errors: List[float]


def simulate(a: float, b: float, inputs: Sequence[float],
             disturbance: Sequence[float]) -> List[float]:
    """Run one trial from rest and return the states x[1..N]."""
    if len(inputs) != len(disturbance):
        raise ValueError("inputs and disturbance must have equal length")
    state = 0.0
    states = []
    for u, d in zip(inputs, disturbance):
        state = a * state + b * u + d
        states.append(state)
    return states


def contraction_bound(a: float, b: float, gain: float, horizon: int) -> float:
    """Infinity-norm of the trial-to-trial error map (below 1 is monotonic)."""
    if horizon < 1:
        raise ValueError("horizon must be at least 1")
    coupling = sum(abs(a) ** m for m in range(1, horizon))
    return abs(1.0 - gain * b) + abs(gain * b) * coupling


def run_ilc(a: float, b: float, reference: Sequence[float], gain: float,
            updates: int,
            disturbance: Optional[Sequence[float]] = None) -> ILCResult:
    """Learn an input that tracks reference, given as targets for x[1..N].

    The first trial uses zero input. With `updates` learning steps there are
    updates + 1 trials, and the returned input is the one used in the last.
    """
    if not reference:
        raise ValueError("reference must not be empty")
    if updates < 0:
        raise ValueError("updates must be non-negative")
    horizon = len(reference)
    noise = [0.0] * horizon if disturbance is None else list(disturbance)
    inputs = [0.0] * horizon
    max_errors: List[float] = []
    for trial in range(updates + 1):
        states = simulate(a, b, inputs, noise)
        errors = [r - x for r, x in zip(reference, states)]
        max_errors.append(max(abs(e) for e in errors))
        if trial < updates:
            inputs = [u + gain * e for u, e in zip(inputs, errors)]
    return ILCResult(inputs, max_errors)
