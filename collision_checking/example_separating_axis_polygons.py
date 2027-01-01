from separating_axis_polygons import minimum_translation, translate

robot = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
obstacle = [(2.0, -0.5), (4.0, 0.5), (2.0, 1.5)]

print("robot_x  status  separating shift (dx, dy)")
for step in range(11):
    x = 0.5 * step
    shift = minimum_translation(translate(robot, (x, 0.0)), obstacle)
    if shift is None:
        print(f"{x:7.1f}  free")
    else:
        print(f"{x:7.1f}  HIT     ({shift[0]:+.3f}, {shift[1]:+.3f})")
