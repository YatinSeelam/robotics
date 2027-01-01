"""One Euro filter: a first-order low-pass filter with an adaptive cutoff.

A fixed low-pass filter forces a trade-off: a low cutoff removes jitter but
lags behind fast motion, while a high cutoff follows motion but passes noise.
The One Euro filter (Casiez, Roussel and Vogel, 2012) chooses the cutoff from
the estimated speed of the signal.

For a sample x, time step dt (seconds) and cutoff fc (hertz):

    tau   = 1 / (2 * pi * fc)
    alpha = dt / (dt + tau)
    y     = alpha * x + (1 - alpha) * y_prev

Each update performs three steps:

    dx     = (x - y_prev) / dt              raw speed estimate
    dx_hat = low-pass of dx at d_cutoff     smoothed speed
    fc     = min_cutoff + beta * |dx_hat|   adaptive cutoff for x

Here the speed is measured against the previous filtered value y_prev.
Some variants use the previous raw sample instead.

Tuning: lower min_cutoff to reduce jitter at rest, and raise beta to reduce
lag during fast motion. With beta = 0 this is an ordinary low-pass filter.
"""

import math
from typing import Optional


def smoothing_factor(cutoff: float, dt: float) -> float:
    """Return alpha in (0, 1) for a cutoff in hertz and a step in seconds."""
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return dt / (dt + tau)


class OneEuroFilter:
    """Filter a scalar signal one sample at a time."""

    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 0.0,
        d_cutoff: float = 1.0,
    ) -> None:
        if min_cutoff <= 0 or d_cutoff <= 0:
            raise ValueError("cutoff frequencies must be positive")
        if beta < 0:
            raise ValueError("beta must be non-negative")
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._value: Optional[float] = None
        self._speed = 0.0

    def reset(self) -> None:
        """Forget all history, so the next sample passes through unchanged."""
        self._value = None
        self._speed = 0.0

    def update(self, x: float, dt: float) -> float:
        """Add sample x, taken dt seconds after the previous one.

        The first sample initialises the state, and its dt is not used in
        the calculation.
        """
        if dt <= 0:
            raise ValueError("dt must be positive")
        if self._value is None:
            self._value = x
            return x
        raw_speed = (x - self._value) / dt
        speed_alpha = smoothing_factor(self.d_cutoff, dt)
        self._speed += speed_alpha * (raw_speed - self._speed)
        cutoff = self.min_cutoff + self.beta * abs(self._speed)
        self._value += smoothing_factor(cutoff, dt) * (x - self._value)
        return self._value
