"""Trapezoidal velocity profile for a single-axis, rest-to-rest move.

The axis accelerates at a constant rate, cruises at constant speed, then
decelerates at the same rate. With distance d = |goal - start|, speed limit
v_max and acceleration limit a_max, this is the fastest such move.

Speeding up to v_max and stopping again covers v_max**2 / a_max. Therefore:

* if d >= v_max**2 / a_max (trapezoid):
      t_a = v_max / a_max
      t_c = (d - v_max**2 / a_max) / v_max
* otherwise the limit is never reached (triangle):
      t_a = sqrt(d / a_max),  t_c = 0

The peak speed is v_p = a_max * t_a and the duration is T = 2 * t_a + t_c.
Distance travelled s(t) in each phase:

    accelerate:  s = a_max * t**2 / 2
    cruise:      s = a_max * t_a**2 / 2 + v_p * (t - t_a)
    decelerate:  s = d - a_max * (T - t)**2 / 2
"""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class State:
    position: float
    velocity: float
    acceleration: float


@dataclass(frozen=True)
class TrapezoidalProfile:
    start: float
    goal: float
    accel: float
    accel_time: float
    cruise_time: float

    @property
    def duration(self) -> float:
        return 2.0 * self.accel_time + self.cruise_time

    @property
    def peak_speed(self) -> float:
        return self.accel * self.accel_time

    def sample(self, t: float) -> State:
        """Return the state at time t, holding the endpoints outside [0, T]."""
        if t <= 0.0:
            return State(self.start, 0.0, 0.0)
        if t >= self.duration:
            return State(self.goal, 0.0, 0.0)
        distance = abs(self.goal - self.start)
        sign = math.copysign(1.0, self.goal - self.start)
        if t < self.accel_time:
            s = 0.5 * self.accel * t**2
            v = self.accel * t
            a = self.accel
        elif t < self.accel_time + self.cruise_time:
            ramp = 0.5 * self.accel * self.accel_time**2
            s = ramp + self.peak_speed * (t - self.accel_time)
            v = self.peak_speed
            a = 0.0
        else:
            remaining = self.duration - t
            s = distance - 0.5 * self.accel * remaining**2
            v = self.accel * remaining
            a = -self.accel
        return State(self.start + sign * s, sign * v, sign * a)


def plan(start: float, goal: float, v_max: float, a_max: float) -> TrapezoidalProfile:
    """Plan the fastest rest-to-rest move that respects both limits."""
    if not all(math.isfinite(x) for x in (start, goal, v_max, a_max)):
        raise ValueError("all arguments must be finite")
    if v_max <= 0.0 or a_max <= 0.0:
        raise ValueError("limits must be positive")
    distance = abs(goal - start)
    ramps_distance = v_max**2 / a_max
    if distance >= ramps_distance:
        accel_time = v_max / a_max
        cruise_time = (distance - ramps_distance) / v_max
    else:
        accel_time = math.sqrt(distance / a_max)
        cruise_time = 0.0
    return TrapezoidalProfile(start, goal, a_max, accel_time, cruise_time)
