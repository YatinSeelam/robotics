from histogram_localization import (
    entropy,
    most_likely_cell,
    predict,
    uniform_belief,
    update,
)

doors = [True, True, False, True, False, False, False, False]
motion = {0: 0.1, 1: 0.8, 2: 0.1}
belief = uniform_belief(len(doors))
position = 5

print("map:", "".join("D" if door else "." for door in doors))
print("step true best  p(true)  entropy")
for step in range(1, 17):
    position = (position + 1) % len(doors)
    belief = predict(belief, motion)
    belief = update(belief, doors, doors[position], accuracy=0.9)
    best = most_likely_cell(belief)
    print(f"{step:4d} {position:4d} {best:4d}  {belief[position]:7.3f}  {entropy(belief):7.3f}")

print("\nfinal belief")
for cell, probability in enumerate(belief):
    print(f"{cell} {'D' if doors[cell] else '.'} {'#' * round(probability * 40)}")
