from itertools import permutations

import pytest

from urban_evrp import Instance, Params, Vehicle, generate, interpolate, solve
from urban_evrp.energy import arc_energy_bounds, simulate
from urban_evrp.solver import Evaluator, construct

FAST = Params(samples=600, rounds_without_gain=4, time_limit_s=5)


@pytest.mark.parametrize("payload", [0, 100, 450, 700, 900])
def test_interpolation_matches_the_full_simulation(payload):
    v = Vehicle()
    lo, up = arc_energy_bounds(v, 3000, 11, 6)
    exact = simulate(v, 3000, 11, 6, payload)
    assert interpolate(lo, up, payload, v.capacity_kg) == pytest.approx(exact, rel=1e-3)


def test_consumption_is_plausible_for_a_small_electric_van():
    kwh_per_100km = simulate(Vehicle(), 100_000, 11, 200, 300)
    assert 12 < kwh_per_100km < 30


def test_route_energy_adds_up_arc_by_arc():
    inst = generate(6, seed=1)
    route, cap = (3, 1, 5, 2), inst.vehicle.capacity_kg
    load, total, prev = sum(inst.stops[c].demand_kg for c in route), 0.0, 0
    for c in (*route, 0):
        total += interpolate(inst.e_empty[prev][c], inst.e_full[prev][c], load, cap)
        load -= inst.stops[c].demand_kg
        prev = c
    assert Evaluator(inst, FAST).energy(route) == pytest.approx(total)


def test_order_of_stops_changes_energy_through_the_payload():
    inst = generate(2, seed=3)
    ev = Evaluator(inst, FAST)
    # Same distance both ways round, so only the payload along the way differs.
    a, b = ev.energy((1, 2)), ev.energy((2, 1))
    assert ev.distance_km((1, 2)) == pytest.approx(ev.distance_km((2, 1)))
    assert a != pytest.approx(b, rel=1e-6)


@pytest.mark.parametrize("seed", range(4))
def test_solution_serves_everyone_once_and_is_feasible(seed):
    inst = generate(40, seed)
    ev, sol = Evaluator(inst, FAST), solve(inst, FAST, seed)
    assert sorted(c for r in sol.routes for c in r) == list(inst.customers)
    assert all(ev.feasible(r) for r in sol.routes)
    assert sol.cost <= sum(ev.cost(r) for r in construct(ev)) + 1e-9


@pytest.mark.parametrize("seed", range(5))
def test_small_instances_are_solved_to_optimality(seed):
    inst = generate(7, seed)
    ev = Evaluator(inst, FAST)
    best_of_set = {}
    for size in range(1, 8):
        for p in permutations(inst.customers, size):
            cost = ev.cost(p)
            key = frozenset(p)
            if cost is not None and cost < best_of_set.get(key, float("inf")):
                best_of_set[key] = cost

    def partition(rest):
        if not rest:
            return 0.0
        first = min(rest)
        return min(c + partition(rest - s) for s, c in best_of_set.items()
                   if first in s and s <= rest)

    assert solve(inst, FAST, seed).cost == pytest.approx(partition(frozenset(inst.customers)))


def test_battery_limits_the_route():
    inst = generate(30, 1, Vehicle(battery_kwh=6))
    ev = Evaluator(inst, FAST)
    assert all(ev.energy(r) <= 6 for r in solve(inst, FAST).routes)


def test_unreachable_customer_is_reported():
    with pytest.raises(ValueError, match="cannot be served"):
        solve(generate(5, 1, Vehicle(battery_kwh=0.01)), FAST)


def test_instance_round_trip(tmp_path):
    inst = generate(5, 2)
    inst.save(tmp_path / "i.json")
    assert Instance.load(tmp_path / "i.json").stops == inst.stops
