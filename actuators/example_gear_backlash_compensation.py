from gear_backlash_compensation import Backlash, BacklashCompensator

WIDTH = 1.0
targets = [0, 1, 2, 3, 3, 2, 1, 0, -1, 0, 1]

plain_gear = Backlash(WIDTH)
compensated_gear = Backlash(WIDTH)
compensator = BacklashCompensator(WIDTH)

print(f"Backlash width: {WIDTH}")
print(f"{'target':>7} {'plain':>7} {'command':>8} {'compensated':>12}")
for target in targets:
    plain = plain_gear.step(target)
    command = compensator.command(target)
    compensated = compensated_gear.step(command)
    print(f"{target:7.2f} {plain:7.2f} {command:8.2f} {compensated:12.2f}")
