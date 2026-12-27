"""How much energy does a van need for one street arc?

The physics follows the usual longitudinal model: air drag, rolling resistance,
acceleration and auxiliary consumers. Because energy is (almost) linear in mass, it is
enough to compute each arc twice, empty and fully loaded, and to interpolate in between.
That turns an expensive simulation into two table look-ups during the search.
"""

from dataclasses import dataclass

G = 9.81  # m/s²
J_PER_KWH = 3.6e6


@dataclass(frozen=True)
class Vehicle:
    """Defaults describe a Nissan e-NV200, the van used in the thesis."""

    curb_kg: float = 1480
    capacity_kg: float = 900
    battery_kwh: float = 24
    frontal_area_m2: float = 0.95 * 3.29795
    drag: float = 0.3
    rolling: float = 0.01
    air_density: float = 1.243
    efficiency: float = 0.85  # battery to wheel
    recuperation: float = 0.5  # share of braking energy that returns to the battery
    rotating_mass_empty: float = 1.04
    rotating_mass_full: float = 1.05
    auxiliary_kw: float = 0.6
    acceleration: float = 1.0  # m/s², also used for braking

    def rotating_mass(self, payload_kg: float) -> float:
        share = payload_kg / self.capacity_kg
        return self.rotating_mass_empty + share * (
            self.rotating_mass_full - self.rotating_mass_empty
        )


def simulate(v: Vehicle, distance_m: float, speed_ms: float, stops: float, payload_kg: float):
    """Energy in kWh for a stop-and-go cycle: accelerate, cruise, brake, repeat."""
    if distance_m <= 0:
        return 0.0
    mass = v.curb_kg + payload_kg
    ramp_m = speed_ms**2 / (2 * v.acceleration)
    cycles = max(1.0, stops)
    # Short hops never reach cruising speed.
    if 2 * ramp_m * cycles > distance_m:
        speed_ms = (distance_m / cycles * v.acceleration) ** 0.5
        ramp_m = speed_ms**2 / (2 * v.acceleration)

    drag_factor = 0.5 * v.air_density * v.drag * v.frontal_area_m2
    cruise_m = distance_m - 2 * ramp_m * cycles
    # Drag grows with v²; averaged over a constant-acceleration ramp that is v²/2.
    drag_j = drag_factor * speed_ms**2 * (cruise_m + ramp_m * cycles)
    rolling_j = mass * G * v.rolling * distance_m
    kinetic_j = cycles * 0.5 * v.rotating_mass(payload_kg) * mass * speed_ms**2

    wheel_j = (drag_j + rolling_j + kinetic_j) / v.efficiency
    recovered_j = kinetic_j * v.recuperation
    return (wheel_j - recovered_j) / J_PER_KWH + v.auxiliary_kw * travel_time(
        v, distance_m, speed_ms, cycles
    ) / 3600


def travel_time(v: Vehicle, distance_m: float, speed_ms: float, stops: float) -> float:
    """Seconds, including the time lost while accelerating and braking."""
    if distance_m <= 0:
        return 0.0
    cycles = max(1.0, stops)
    if speed_ms**2 / v.acceleration * cycles > distance_m:
        speed_ms = (distance_m / cycles * v.acceleration) ** 0.5
    return distance_m / speed_ms + cycles * speed_ms / v.acceleration


def arc_energy_bounds(v: Vehicle, distance_m: float, speed_ms: float, stops: float):
    """(empty, fully loaded) energy of an arc in kWh."""
    return (
        simulate(v, distance_m, speed_ms, stops, 0),
        simulate(v, distance_m, speed_ms, stops, v.capacity_kg),
    )


def interpolate(lower: float, upper: float, payload_kg: float, capacity_kg: float) -> float:
    return lower + (upper - lower) * payload_kg / capacity_kg
