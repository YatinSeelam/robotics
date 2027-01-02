# robotics

Small robotics building blocks in plain Python: kinematics, control, planning, estimation and more. Each module is one idea, explained in its docstring, with tests. Standard library only.

New modules are added daily by an automated job. The code is written with Claude and has to pass its tests before it is published.

## Run the tests

```sh
cd kinematics && python3 -m unittest
```

## Modules

<!-- index:start -->

### Actuators

- [Gear Backlash Model and Inverse Compensation](actuators/gear_backlash_compensation.py)
- [Motor Winding Thermal Model and Overload Time Limit](actuators/winding_thermal_model.py)

### Collision checking

- [Conservative Advancement for a Moving Rod](collision_checking/conservative_advancement.py)
- [Separating Axis Test for Convex Polygons](collision_checking/separating_axis_polygons.py)

### Control

- [Pole Placement with Ackermann's Formula](control/ackermann_pole_placement.py)
- [Iterative Learning Control for Repeated Tasks](control/iterative_learning_control.py)

### Dynamics

- [Rigid Body Tumbling with Euler's Equations](dynamics/rigid_body_tumbling.py)

### Kinematics

- [Exact Differential-Drive Odometry](kinematics/diff_drive_odometry.py)

### Localization

- [Range-Only Trilateration with Gauss-Newton](localization/range_trilateration.py)

### Manipulation

- [Planar Force Closure Test for Frictional Grasps](manipulation/planar_force_closure.py)

### Mapping

- [Log-Odds Occupancy Grid Mapping](mapping/occupancy_grid_mapping.py)

### Mobile robots

- [Pure Pursuit Path Following](mobile_robots/pure_pursuit.py)
- [Differential Drive Odometry with Exact Arc Integration](mobile_robots/differential_drive_odometry.py)

### Motion planning

- [Wavefront Grid Planner](motion_planning/wavefront_planner.py)

### Optimization

- [Levenberg-Marquardt Range-Based Position Fix](optimization/levenberg_marquardt_trilateration.py)

### Perception

- [Adaptive Breakpoint Detector for 2D Range Scans](perception/adaptive_breakpoint_detector.py)
- [Kåsa Algebraic Circle Fit for Range Points](perception/kasa_circle_fit.py)

### Rotations

- [Swing-Twist Decomposition of a Rotation](rotations/swing_twist_decomposition.py)

### Signal filtering

- [One Euro Filter: Speed-Adaptive Low-Pass Smoothing](signal_filtering/one_euro_filter.py)

### State estimation

- [Histogram (Discrete Bayes) Filter for Corridor Localization](state_estimation/histogram_localization.py)

### Trajectories

- [Trapezoidal Velocity Profile](trajectories/trapezoidal_velocity_profile.py)

<!-- index:end -->
