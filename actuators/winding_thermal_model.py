"""Single-node thermal model of an electric motor winding.

A winding heats through copper loss and cools to ambient through a thermal
resistance R_th, storing heat in a thermal capacitance C_th:

    C_th * dT/dt = I^2 * R(T) - (T - T_amb) / R_th
    R(T) = R_ref * (1 + alpha * (T - T_ref))

With rise = T - T_amb this is linear for a constant current I:

    C_th * d(rise)/dt = P_amb - G * rise
    P_amb = I^2 * R(T_amb)
    G = 1 / R_th - I^2 * R_ref * alpha

G is the net cooling conductance. If G <= 0, resistive heating grows at least
as fast as cooling, and the temperature has no finite steady state.
The linear equation is solved exactly, so accuracy does not depend on the step.
"""
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Winding:
    r_ref: float          # electrical resistance at t_ref [ohm]
    r_th: float           # winding-to-ambient thermal resistance [K/W]
    c_th: float           # thermal capacitance [J/K]
    t_max: float          # temperature limit [degC]
    t_amb: float = 25.0   # ambient temperature [degC]
    t_ref: float = 25.0   # reference temperature for r_ref [degC]
    alpha: float = 0.00393  # temperature coefficient of copper [1/K]

    def resistance(self, temp: float) -> float:
        return self.r_ref * (1.0 + self.alpha * (temp - self.t_ref))

    def _net_conductance(self, current: float) -> float:
        return 1.0 / self.r_th - current**2 * self.r_ref * self.alpha

    def _heat_flow(self, temp: float, current: float) -> float:
        """Net power [W] going into the thermal capacitance."""
        loss = current**2 * self.resistance(temp)
        return loss - (temp - self.t_amb) / self.r_th

    def step(self, temp: float, current: float, dt: float) -> float:
        """Temperature after holding a constant current for dt seconds."""
        if dt < 0:
            raise ValueError("dt must be non-negative")
        x = self._net_conductance(current) * dt / self.c_th
        # (1 - exp(-x)) / x tends to 1 as x tends to 0.
        factor = -math.expm1(-x) / x if x != 0.0 else 1.0
        return temp + self._heat_flow(temp, current) * dt / self.c_th * factor

    def continuous_current(self) -> float:
        """Current whose steady-state temperature equals t_max."""
        rise = self.t_max - self.t_amb
        return math.sqrt(rise / (self.r_th * self.resistance(self.t_max)))

    def time_to_limit(self, temp: float, current: float) -> float:
        """Seconds until t_max at constant current (inf if never reached)."""
        if temp >= self.t_max:
            return 0.0
        start_flow = self._heat_flow(temp, current)
        # Heat flow is linear in temperature, so checking both ends suffices.
        if start_flow <= 0 or self._heat_flow(self.t_max, current) <= 0:
            return math.inf
        g = self._net_conductance(current)
        gap = self.t_max - temp
        if g == 0.0:
            return self.c_th * gap / start_flow
        return -self.c_th / g * math.log1p(-g * gap / start_flow)
