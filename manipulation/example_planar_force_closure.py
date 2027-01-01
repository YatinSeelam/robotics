from planar_force_closure import Contact, is_force_closure

FRICTION = (0.1, 0.3, 0.6, 1.2)
OFFSETS = (0.0, 0.2, 0.5, 1.0)

print("Two-finger grasp on a box of half-width 1")
print("Fingers at (-1, +offset) and (1, -offset)")
print("offset " + "".join(f"  mu={mu:<4}" for mu in FRICTION))

for offset in OFFSETS:
    row = f"{offset:<7}"
    for mu in FRICTION:
        grasp = [Contact((-1.0, offset), (1.0, 0.0), mu),
                 Contact((1.0, -offset), (-1.0, 0.0), mu)]
        row += f"  {'closed' if is_force_closure(grasp) else '-':<7}"
    print(row)
