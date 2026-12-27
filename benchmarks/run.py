"""Two questions, answered on synthetic instances:

1. Is the solver any good? PyVRP, a state-of-the-art solver, plans the same day with the
   same time limit. It minimises distance, both plans are priced with the same model.
2. Does the load-dependent model matter? The same search runs once with it and once with
   a flat consumption per kilometre.

    pip install -e ".[benchmark]" && python benchmarks/run.py
"""

import argparse
from statistics import mean

import pyvrp
from pyvrp.stop import MaxRuntime

from urban_evrp import Params, generate, solve
from urban_evrp.solver import Evaluator, construct, summarise


def pyvrp_plan(inst, params, seed):
    m = pyvrp.Model()
    cap = round(inst.vehicle.capacity_kg * 10)
    s0 = inst.stops[0]
    places = [m.add_location(s.lon, s.lat) for s in inst.stops]
    m.add_depot(places[0])
    # The same trade-off between one more van and extra distance, expressed in metres.
    fixed = round(params.route_cost / params.energy_cost / 0.2 * 1000)
    m.add_vehicle_type(len(inst.stops), cap, fixed_cost=fixed, tw_late=int(s0.latest_s))
    for place, s in zip(places[1:], inst.stops[1:], strict=True):
        m.add_client(
            place, delivery=round(s.demand_kg * 10), service_duration=round(s.service_s),
            tw_early=round(s.earliest_s), tw_late=round(s.latest_s),
        )
    for i, a in enumerate(places):
        for j, b in enumerate(places):
            if i != j:
                m.add_edge(a, b, distance=round(inst.dist[i][j]), duration=int(inst.time[i][j]) + 1)
    res = m.solve(stop=MaxRuntime(params.time_limit_s), seed=seed, display=False)
    return [
        tuple(a.idx + 1 for a in route.schedule() if a.is_client()) for route in res.best.routes()
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[50, 100, 150])
    ap.add_argument("--instances", type=int, default=3)
    ap.add_argument("--time", type=float, default=20)
    a = ap.parse_args()
    params = Params(time_limit_s=a.time, rounds_without_gain=10**9)
    print("| Customers | Method | Vans | Distance (km) | Energy (kWh) | Cost (€) |")
    print("|---|---|---|---|---|---|")
    for n in a.sizes:
        rows = {}
        for seed in range(a.instances):
            inst = generate(n, seed)
            ev = Evaluator(inst, params)
            plans = {
                "Construction only": summarise(inst, construct(ev), params),
                "This solver, distance only": solve(inst, params, seed, load_aware=False),
                "This solver, load-aware": solve(inst, params, seed),
                "PyVRP, distance only": summarise(inst, pyvrp_plan(inst, params, seed), params),
            }
            for name, s in plans.items():
                assert sorted(c for r in s.routes for c in r) == list(inst.customers)
                assert all(ev.feasible(r) for r in s.routes), name
                rows.setdefault(name, []).append(s)
        for name, sols in rows.items():
            print(f"| {n} | {name} | {mean(len(s.routes) for s in sols):.1f} "
                  f"| {mean(s.distance_km for s in sols):.1f} "
                  f"| {mean(s.energy_kwh for s in sols):.2f} "
                  f"| {mean(s.cost for s in sols):.2f} |", flush=True)


if __name__ == "__main__":
    main()
