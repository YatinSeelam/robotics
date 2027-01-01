"""Pole placement for a two-state, single-input, discrete-time system.

The plant and the state-feedback law are

    x[k+1] = A x[k] + B u[k],    u[k] = -K x[k]

so the closed loop is x[k+1] = (A - B K) x[k]. Its poles (the eigenvalues of
A - B K) set how fast the state decays and whether it oscillates.

For desired poles z1 and z2, the target characteristic polynomial is

    p(z) = z^2 - (z1 + z2) z + z1 z2

and Ackermann's formula gives the gain

    K = [0 1] C^-1 p(A),    C = [B  AB]

C is the controllability matrix. If it is singular, the input cannot move the
state in every direction and arbitrary pole placement is impossible.

Placing both poles at zero gives "deadbeat" control: in exact arithmetic and
with a perfect model, any initial state reaches zero in at most two steps.
"""

from typing import List, Tuple

Vector = Tuple[float, float]
Matrix = Tuple[Vector, Vector]


def mat_vec(m: Matrix, v: Vector) -> Vector:
    """Return the matrix-vector product m v."""
    return (
        m[0][0] * v[0] + m[0][1] * v[1],
        m[1][0] * v[0] + m[1][1] * v[1],
    )


def double_integrator(dt: float) -> Tuple[Matrix, Vector]:
    """Exact zero-order-hold model of position and velocity driven by acceleration."""
    if dt <= 0:
        raise ValueError("dt must be positive")
    return ((1.0, dt), (0.0, 1.0)), (0.5 * dt * dt, dt)


def place_poles(a: Matrix, b: Vector, pole1: complex, pole2: complex) -> Vector:
    """Return the gain K that puts the eigenvalues of A - BK at the given poles.

    The poles must both be real or form a complex-conjugate pair, so that the
    gain is real.
    """
    total = complex(pole1 + pole2)
    product = complex(pole1 * pole2)
    if abs(total.imag) > 1e-12 or abs(product.imag) > 1e-12:
        raise ValueError("complex poles must be a conjugate pair")

    ab = mat_vec(a, b)
    det = b[0] * ab[1] - ab[0] * b[1]
    scale = (abs(b[0]) + abs(b[1])) * (abs(ab[0]) + abs(ab[1]))
    if abs(det) <= 1e-12 * scale:
        raise ValueError("system is not controllable")

    # Build p(A) = A^2 - (z1 + z2) A + z1 z2 I.
    rows: List[Vector] = []
    for i in range(2):
        row = [
            a[i][0] * a[0][j] + a[i][1] * a[1][j]
            - total.real * a[i][j]
            + (product.real if i == j else 0.0)
            for j in range(2)
        ]
        rows.append((row[0], row[1]))

    # The last row of C^-1 is (-b1, b0) / det.
    w0, w1 = -b[1] / det, b[0] / det
    return (
        w0 * rows[0][0] + w1 * rows[1][0],
        w0 * rows[0][1] + w1 * rows[1][1],
    )


def closed_loop_matrix(a: Matrix, b: Vector, k: Vector) -> Matrix:
    """Return A - B K."""
    return (
        (a[0][0] - b[0] * k[0], a[0][1] - b[0] * k[1]),
        (a[1][0] - b[1] * k[0], a[1][1] - b[1] * k[1]),
    )


def simulate(a: Matrix, b: Vector, k: Vector, x0: Vector, steps: int) -> List[Vector]:
    """Return the states x[0] through x[steps] under u = -Kx."""
    closed = closed_loop_matrix(a, b, k)
    states = [x0]
    for _ in range(steps):
        states.append(mat_vec(closed, states[-1]))
    return states
