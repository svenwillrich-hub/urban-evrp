import argparse

from .instance import Instance, generate
from .plot import plot_plan
from .solver import Evaluator, Params, construct, solve, summarise


def main() -> None:
    p = argparse.ArgumentParser(description="Plan electric delivery routes")
    p.add_argument("--customers", type=int, default=80)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--time", type=float, default=30, help="time limit in seconds")
    p.add_argument("--instance", help="JSON file instead of a generated instance")
    p.add_argument("--save-instance", help="write the instance to this JSON file")
    p.add_argument("--plot", help="write a picture of the routes to this file")
    a = p.parse_args()

    inst = Instance.load(a.instance) if a.instance else generate(a.customers, a.seed)
    if a.save_instance:
        inst.save(a.save_instance)
    params = Params(time_limit_s=a.time)
    first = summarise(inst, construct(Evaluator(inst, params)), params)
    best = solve(inst, params, seed=a.seed)
    for name, s in (("construction", first), ("VNS / tabu search", best)):
        print(f"{name:18} {len(s.routes):3} vans {s.distance_km:7.1f} km "
              f"{s.energy_kwh:7.2f} kWh {s.cost:8.2f} €")
    for i, r in enumerate(best.routes, 1):
        print(f"  van {i}: depot → {' → '.join(map(str, r))} → depot")
    if a.plot:
        plot_plan(inst, {"Construction": first, "VNS / tabu search": best}, a.plot)


if __name__ == "__main__":
    main()
