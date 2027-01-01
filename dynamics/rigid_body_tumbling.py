"""Rigid body rotation using Euler's equations.

In a body-fixed frame aligned with the principal axes of inertia, the
angular velocity w = (w1, w2, w3) obeys

    I1 * dw1/dt = (I2 - I3) * w2 * w3 + t1
    I2 * dw2/dt = (I3 - I1) * w3 * w1 + t2
    I3 * dw3/dt = (I1 - I2) * w1 * w2 + t3

where I are the principal moments of inertia and t is the applied torque.

With zero torque, two quantities are constant:

    kinetic energy              E = 0.5 * sum(Ii * wi**2)
    angular momentum magnitude  L = sqrt(sum((Ii * wi)**2))

When the three moments differ, spin about the largest or smallest axis is
stable, but spin about the intermediate axis is unstable: a tiny
disturbance grows until the body flips over, then flips back, repeatedly.
This is known as the intermediate axis theorem.
"""

import math

Vector = tuple[float, float, float]
NO_TORQUE: Vector = (0.0, 0.0, 0.0)


def check_inertia(inertia: Vector) -> None:
    """Reject moments that no physical rigid body can have."""
    if min(inertia) <= 0:
        raise ValueError("moments of inertia must be positive")
    if 2 * max(inertia) > sum(inertia):
        raise ValueError("each moment must not exceed the sum of the others")


def angular_acceleration(inertia: Vector, omega: Vector, torque: Vector) -> Vector:
    """Solve Euler's equations for dw/dt."""
    i1, i2, i3 = inertia
    w1, w2, w3 = omega
    t1, t2, t3 = torque
    return (
        ((i2 - i3) * w2 * w3 + t1) / i1,
        ((i3 - i1) * w3 * w1 + t2) / i2,
        ((i1 - i2) * w1 * w2 + t3) / i3,
    )


def rk4_step(inertia: Vector, omega: Vector, dt: float,
             torque: Vector = NO_TORQUE) -> Vector:
    """Advance angular velocity by dt, holding torque constant over the step."""
    def shifted(slope: Vector, h: float) -> Vector:
        return tuple(w + h * s for w, s in zip(omega, slope))

    k1 = angular_acceleration(inertia, omega, torque)
    k2 = angular_acceleration(inertia, shifted(k1, dt / 2), torque)
    k3 = angular_acceleration(inertia, shifted(k2, dt / 2), torque)
    k4 = angular_acceleration(inertia, shifted(k3, dt), torque)
    return tuple(
        w + dt / 6 * (a + 2 * b + 2 * c + d)
        for w, a, b, c, d in zip(omega, k1, k2, k3, k4)
    )


def simulate(inertia: Vector, omega: Vector, dt: float, steps: int,
             torque: Vector = NO_TORQUE) -> list[Vector]:
    """Return the angular velocity history, including the initial state."""
    check_inertia(inertia)
    if dt <= 0 or steps < 0:
        raise ValueError("dt must be positive and steps non-negative")
    history = [omega]
    for _ in range(steps):
        history.append(rk4_step(inertia, history[-1], dt, torque))
    return history


def kinetic_energy(inertia: Vector, omega: Vector) -> float:
    """Rotational kinetic energy."""
    return 0.5 * sum(i * w * w for i, w in zip(inertia, omega))


def momentum_magnitude(inertia: Vector, omega: Vector) -> float:
    """Magnitude of the angular momentum vector."""
    return math.hypot(*(i * w for i, w in zip(inertia, omega)))
