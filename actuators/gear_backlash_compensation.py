"""Gear backlash as a play operator, with inverse compensation.

A geared actuator has a small gap between meshing teeth. After the motor
reverses, it must cross that gap before the output moves again. With motor
position u (expressed at the output shaft), output position y and total
gap width w, the quasi-static model is

    y[k] = max(u[k] - w/2, min(u[k] + w/2, y[k-1]))

The output holds still while u stays within w/2 of it, and is pushed along
when u reaches either edge of the gap.

The inverse compensator offsets the command by half the gap in the
direction of travel of the target r:

    u[k] = r[k] + s[k] * w/2

where s[k] is +1 if r increased, -1 if r decreased, and s[k-1] if r did not
change. If the output starts on the first target and w is exact, then
y[k] = r[k]. The command jumps by w at each reversal, so a real motor with
limited speed could only approximate it. Inertia, friction and elasticity
are not modelled.
"""

import math
from dataclasses import dataclass


def _check_width(width: float) -> None:
    if not math.isfinite(width) or width < 0.0:
        raise ValueError("width must be finite and non-negative")


@dataclass
class Backlash:
    """Gearbox with total gap `width`; `output` is the current position."""

    width: float
    output: float = 0.0

    def __post_init__(self) -> None:
        _check_width(self.width)

    def step(self, motor: float) -> float:
        """Move the motor to `motor` and return the new output position."""
        half = self.width / 2.0
        self.output = max(motor - half, min(motor + half, self.output))
        return self.output


@dataclass
class BacklashCompensator:
    """Turns desired output positions into motor commands."""

    width: float
    previous_target: float = 0.0
    direction: int = 0

    def __post_init__(self) -> None:
        _check_width(self.width)

    def command(self, target: float) -> float:
        """Return the motor position that places the output on `target`."""
        if target > self.previous_target:
            self.direction = 1
        elif target < self.previous_target:
            self.direction = -1
        self.previous_target = target
        return target + self.direction * self.width / 2.0
