"""Swing-twist decomposition of a 3D rotation.

Any rotation q can be written as q = swing * twist (Hamilton product, so the
twist is applied first), where twist rotates about a chosen unit axis a and
swing rotates about an axis perpendicular to a.

For a unit quaternion q = (w, v), the twist is the normalized projection

    twist = (w, (v . a) a) / sqrt(w^2 + (v . a)^2)
    swing = q * conjugate(twist)

The signed twist angle is 2 * atan2(v_t . a, w_t), where (w_t, v_t) = twist.
The sign of the twist is chosen so that this angle lies in (-pi, pi].

Singularity: if w = 0 and v . a = 0, the rotation is a half turn about an axis
perpendicular to a. Every twist then gives a valid split, so this module picks
the identity twist.
"""
import math
from dataclasses import dataclass

Vector = tuple[float, float, float]


@dataclass(frozen=True)
class Quaternion:
    w: float
    x: float
    y: float
    z: float

    def __mul__(self, o: "Quaternion") -> "Quaternion":
        return Quaternion(
            self.w * o.w - self.x * o.x - self.y * o.y - self.z * o.z,
            self.w * o.x + self.x * o.w + self.y * o.z - self.z * o.y,
            self.w * o.y - self.x * o.z + self.y * o.w + self.z * o.x,
            self.w * o.z + self.x * o.y - self.y * o.x + self.z * o.w,
        )

    def conjugate(self) -> "Quaternion":
        return Quaternion(self.w, -self.x, -self.y, -self.z)

    def normalized(self) -> "Quaternion":
        n = math.hypot(self.w, self.x, self.y, self.z)
        if n == 0.0:
            raise ValueError("zero quaternion is not a rotation")
        return Quaternion(self.w / n, self.x / n, self.y / n, self.z / n)


def unit_vector(v: Vector) -> Vector:
    n = math.hypot(*v)
    if n == 0.0:
        raise ValueError("axis must be nonzero")
    return (v[0] / n, v[1] / n, v[2] / n)


def from_axis_angle(axis: Vector, angle: float) -> Quaternion:
    x, y, z = unit_vector(axis)
    s = math.sin(angle / 2)
    return Quaternion(math.cos(angle / 2), s * x, s * y, s * z)


def swing_twist(q: Quaternion, axis: Vector) -> tuple[Quaternion, Quaternion]:
    """Return (swing, twist) with swing * twist equal to the normalized q."""
    q = q.normalized()
    ax, ay, az = unit_vector(axis)
    w, p = q.w, q.x * ax + q.y * ay + q.z * az
    n = math.hypot(w, p)
    if n < 1e-12:
        return q, Quaternion(1.0, 0.0, 0.0, 0.0)
    if w < 0 or (w == 0 and p < 0):
        n = -n
    w, p = w / n, p / n
    twist = Quaternion(w, p * ax, p * ay, p * az)
    return q * twist.conjugate(), twist


def twist_angle(twist: Quaternion, axis: Vector) -> float:
    """Signed angle in radians of a twist about the given axis."""
    ax, ay, az = unit_vector(axis)
    p = twist.x * ax + twist.y * ay + twist.z * az
    return 2 * math.atan2(p, twist.w)


def rotation_angle(q: Quaternion) -> float:
    """Unsigned rotation angle in [0, pi]; q and -q give the same value."""
    return 2 * math.atan2(math.hypot(q.x, q.y, q.z), abs(q.w))
