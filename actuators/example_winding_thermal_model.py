from winding_thermal_model import Winding

motor = Winding(r_ref=1.0, r_th=4.0, c_th=50.0, t_max=125.0)
rated = motor.continuous_current()
print(f"Continuous current: {rated:.2f} A")
print("\nOverload from ambient")
print("multiple  current [A]  time to limit [s]")
for multiple in (0.9, 1.2, 1.5, 2.0, 3.0, 5.0):
    current = multiple * rated
    time = motor.time_to_limit(motor.t_amb, current)
    print(f"{multiple:8.1f}  {current:11.2f}  {time:17.1f}")

print("\nDuty cycle: 20 s at 2x rated, then 60 s off")
print("cycle  peak [degC]  after rest [degC]")
temp = motor.t_amb
for cycle in range(1, 7):
    peak = motor.step(temp, 2.0 * rated, 20.0)
    temp = motor.step(peak, 0.0, 60.0)
    print(f"{cycle:5d}  {peak:11.1f}  {temp:17.1f}")
