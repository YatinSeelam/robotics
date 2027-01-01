from trapezoidal_velocity_profile import plan


def main() -> None:
    profile = plan(start=0.0, goal=10.0, v_max=2.0, a_max=1.0)
    print(f"duration: {profile.duration:.2f} s")
    print("  t [s]  pos [m]  vel [m/s]  velocity plot")
    steps = 14
    for i in range(steps + 1):
        t = profile.duration * i / steps
        state = profile.sample(t)
        bar = "#" * round(10 * state.velocity)
        print(f"{t:7.2f} {state.position:8.2f} {state.velocity:10.2f}  {bar}")


if __name__ == "__main__":
    main()
