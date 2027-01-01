from rigid_body_tumbling import kinetic_energy, simulate

INERTIA = (1.0, 2.0, 3.0)
DT = 0.005


def main() -> None:
    history = simulate(INERTIA, (0.01, 5.0, 0.01), DT, 1600)
    print("Spin about the intermediate axis with a small disturbance")
    print(" time      w1      w2      w3   energy   w2 plot (-5 to +5)")
    for step in range(0, len(history), 80):
        w1, w2, w3 = history[step]
        column = max(0, min(20, round((w2 + 5.0) * 2)))
        plot = " " * column + "*"
        energy = kinetic_energy(INERTIA, history[step])
        print(f"{step * DT:5.1f} {w1:7.2f} {w2:7.2f} {w3:7.2f} {energy:8.3f}   |{plot:<21}|")


if __name__ == "__main__":
    main()
