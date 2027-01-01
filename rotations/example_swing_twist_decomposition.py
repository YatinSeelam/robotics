import math

from swing_twist_decomposition import (
    from_axis_angle, rotation_angle, swing_twist, twist_angle,
)

Z_AXIS = (0.0, 0.0, 1.0)

print("Rotate by a about y, then by a about x. Neither axis is z,")
print("yet the combined rotation has a twist about z.")
print(f"{'a (deg)':>8} {'swing (deg)':>12} {'twist z (deg)':>14}")

for degrees in range(0, 151, 30):
    angle = math.radians(degrees)
    q = from_axis_angle((1, 0, 0), angle) * from_axis_angle((0, 1, 0), angle)
    swing, twist = swing_twist(q, Z_AXIS)
    swing_deg = math.degrees(rotation_angle(swing))
    twist_deg = math.degrees(twist_angle(twist, Z_AXIS))
    print(f"{degrees:8d} {swing_deg:12.2f} {twist_deg:14.2f}")
