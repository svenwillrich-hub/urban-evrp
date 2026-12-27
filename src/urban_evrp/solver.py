"""Hybrid variable neighbourhood search and tabu search.

The outline follows the thesis: cheapest insertion builds a first plan, a reduction step
tries to dissolve the smallest route, then a variable neighbourhood descent runs inside a
tabu loop with perturbation. Moves are collected, sorted by gain and applied together as
long as they touch different routes ("operation queue").
"""

import math
import random
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

from .instance import Instance

Route = tuple[int, ...]
Change = dict[int, Route]  # route index -> new customer sequence


@dataclass(frozen=True)
class Params:
    route_cost: float = 45.0  # € per van and day: driver-independent fixed cost
    energy_cost: float = 0.30  # € per kWh
    samples: int = 800  # moves drawn per randomised neighbourhood
    rounds_without_gain: int = 8
    shakes: int = 400  # ruin-and-recreate steps between two descents
    temperature: float = 0.05  # €, how readily a shake accepts a worse plan
    tabu_size: int = 50
    neighbours: int = 15  # moves connect a customer only with its closest customers
    min_gain: float = 1e-6
    time_limit_s: float = 30.0


@dataclass
class Solution:
    routes: list[Route]
    cost: float
    energy_kwh: float
    distance_km: float
    history: list[tuple[float, float]] = field(default_factory=list)  # (seconds, best cost)


class Evaluator:
    """Checks a route against all constraints and prices it. Results are cached."""

    def __init__(self, inst: Instance, params: Params, load_aware: bool = True):
        self.inst, self.params, self.load_aware = inst, params, load_aware
        self._cache: dict[Route, float | None] = {}
        self._empty, self._full = inst.e_empty, inst.e_full
        self._demand = [s.demand_kg for s in inst.stops]
        self._capacity = inst.vehicle.capacity_kg

    def energy(self, route: Route) -> float:
        """kWh including the falling payload along the route.

        Runs backwards: the van returns empty, and every stop before that adds its parcels.
        """
        empty, full, demand = self._empty, self._full, self._demand
        base = extra = load = 0.0
        after = 0
        for c in reversed(route):
            base += empty[c][after]
            extra += (full[c][after] - empty[c][after]) * load
            load += demand[c]
            after = c
        base += empty[0][after]
        extra += (full[0][after] - empty[0][after]) * load
        return base + extra / self._capacity

    def feasible(self, route: Route) -> bool:
        demand, time, stops = self._demand, self.inst.time, self.inst.stops
        if sum([demand[c] for c in route]) > self._capacity:
            return False
        clock, prev = 0.0, 0
        for c in route:
            stop = stops[c]
            clock += time[prev][c]
            if clock < stop.earliest_s:
                clock = stop.earliest_s
            if clock > stop.latest_s:
                return False
            clock += stop.service_s
            prev = c
        if clock + time[prev][0] > stops[0].latest_s:
            return False
        return self.energy(route) <= self.inst.vehicle.battery_kwh

    def cost(self, route: Route) -> float | None:
        """Cost in €, or None if the route breaks a constraint."""
        if not route:
            return 0.0
        if route not in self._cache:
            value = None
            if self.feasible(route):
                kwh = self.energy(route) if self.load_aware else self._flat_energy(route)
                value = self.params.route_cost + self.params.energy_cost * kwh
            if len(self._cache) > 2_000_000:
                self._cache.clear()
            self._cache[route] = value
        return self._cache[route]

    def _flat_energy(self, route: Route) -> float:
        """Distance-only proxy: a constant 0.2 kWh per km, whatever the load."""
        return 0.2 * self.distance_km(route)

    def distance_km(self, route: Route) -> float:
        path = (0, *route, 0)
        return sum(self.inst.dist[a][b] for a, b in zip(path, path[1:], strict=False)) / 1000


def construct(ev: Evaluator) -> list[Route]:
    """Greedy cheapest insertion. Customers with narrow time windows go first."""
    stops = ev.inst.stops
    pending = sorted(ev.inst.customers, key=lambda c: stops[c].latest_s - stops[c].earliest_s)
    routes: list[Route] = []
    while pending:
        route: Route = ()
        for c in list(pending):
            best = _best_insertion(ev, route, c)
            if best is not None:
                route = best[1]
                pending.remove(c)
        if not route:
            raise ValueError(f"Customer {pending[0]} cannot be served by any vehicle")
        routes.append(route)
    return routes


def _best_insertion(ev: Evaluator, route: Route, c: int) -> tuple[float, Route] | None:
    base, best = ev.cost(route), None
    for i in range(len(route) + 1):
        candidate = route[:i] + (c,) + route[i:]
        cost = ev.cost(candidate)
        if cost is not None and (best is None or cost - base < best[0]):
            best = (cost - base, candidate)
    return best


def reduce_routes(ev: Evaluator, routes: list[Route]) -> list[Route]:
    """Dissolve the smallest routes as long as all their customers fit elsewhere."""
    total_kg = sum(ev.inst.stops[c].demand_kg for r in routes for c in r)
    needed = max(1, math.ceil(total_kg / ev.inst.vehicle.capacity_kg))
    while len(routes) > needed:  # fewer vans cannot carry the goods
        smallest = min(routes, key=len)
        rest = list(routes)
        rest.remove(smallest)
        for c in sorted(smallest, key=lambda c: -ev.inst.stops[c].demand_kg):
            options = [(ins, i) for i, r in enumerate(rest) if (ins := _best_insertion(ev, r, c))]
            if not options:
                return routes
            (_, new_route), i = min(options, key=lambda o: o[0][0])
            rest[i] = new_route
        routes = rest
    return routes


class Neighbourhoods:
    """Each neighbourhood yields candidate changes for the current routes."""

    def __init__(self, inst: Instance, params: Params, rng: random.Random):
        self.params, self.rng = params, rng
        self.near = {
            c: sorted((d for d in inst.customers if d != c), key=lambda d: inst.dist[c][d])[
                : params.neighbours
            ]
            for c in inst.customers
        }
        self.all: list[Callable[[list[Route]], Iterator[Change]]] = [
            self.three_cycle, self.two_cycle, self.relocate, self.or_opt, self.two_opt,
        ]

    def _positions(self, routes: list[Route]) -> dict[int, tuple[int, int]]:
        return {c: (r, i) for r, route in enumerate(routes) for i, c in enumerate(route)}

    def _pairs(self, routes: list[Route], same: bool) -> Iterator[tuple[int, int, int, int]]:
        pos, customers = self._positions(routes), [c for r in routes for c in r]
        for _ in range(self.params.samples):
            a = self.rng.choice(customers)
            if not self.near[a]:
                return
            (ra, i), (rb, j) = pos[a], pos[self.rng.choice(self.near[a])]
            if (ra == rb) == same:
                yield ra, i, rb, j

    def two_cycle(self, routes: list[Route]) -> Iterator[Change]:
        """Swap segments (0-3 customers, or the whole tail) between two routes."""
        for ra, i, rb, j in self._pairs(routes, same=False):
            a, b = routes[ra], routes[rb]
            if self.rng.random() < 0.3:
                yield {ra: a[: i + 1] + b[j:], rb: b[:j] + a[i + 1 :]}
            else:
                la, lb = self.rng.randint(1, 3), self.rng.randint(0, 3)
                yield {
                    ra: a[:i] + b[j : j + lb] + a[i + la :],
                    rb: b[:j] + a[i : i + la] + b[j + lb :],
                }

    def three_cycle(self, routes: list[Route]) -> Iterator[Change]:
        """Pass segments around a ring of three routes."""
        if len(routes) < 3:
            return
        pos = self._positions(routes)
        for ra, i, rb, j in self._pairs(routes, same=False):
            c = self.rng.choice(self.near[routes[rb][j]])
            rc, k = pos[c]
            if rc in (ra, rb):
                continue
            a, b, d = routes[ra], routes[rb], routes[rc]
            la, lb, lc = (self.rng.randint(1, 2) for _ in range(3))
            yield {
                ra: a[:i] + d[k : k + lc] + a[i + la :],
                rb: b[:j] + a[i : i + la] + b[j + lb :],
                rc: d[:k] + b[j : j + lb] + d[k + lc :],
            }

    def relocate(self, routes: list[Route]) -> Iterator[Change]:
        for ra, i, rb, j in self._pairs(routes, same=False):
            a, b = routes[ra], routes[rb]
            j += self.rng.randint(0, 1)
            yield {ra: a[:i] + a[i + 1 :], rb: b[:j] + (a[i],) + b[j:]}

    def or_opt(self, routes: list[Route]) -> Iterator[Change]:
        """Move a short segment within its route, optionally reversed (a 3-opt special case)."""
        for ra, i, _, j in self._pairs(routes, same=True):
            route, length = routes[ra], self.rng.randint(1, 3)
            segment, rest = route[i : i + length], route[:i] + route[i + length :]
            j = min(j, len(rest))
            if self.rng.random() < 0.5:
                segment = segment[::-1]
            yield {ra: rest[:j] + segment + rest[j:]}

    def two_opt(self, routes: list[Route]) -> Iterator[Change]:
        """Reverse any part of a route. Small enough to search completely."""
        for r, route in enumerate(routes):
            for i in range(len(route) - 1):
                for j in range(i + 2, len(route) + 1):
                    yield {r: route[:i] + route[i:j][::-1] + route[j:]}


def _gain(ev: Evaluator, routes: list[Route], change: Change) -> float | None:
    gain = 0.0
    for r, new in change.items():
        cost = ev.cost(new)
        if cost is None:
            return None
        gain += ev.cost(routes[r]) - cost
    return gain


def _key(routes: list[Route]) -> frozenset[Route]:
    return frozenset(routes)


def _descend(ev, hoods, routes, tabu, deadline) -> list[Route]:
    k = 0
    while k < len(hoods.all) and time.perf_counter() < deadline:
        routes = reduce_routes(ev, routes)
        queue = []
        for change in hoods.all[k](routes):
            gain = _gain(ev, routes, change)
            if gain is not None and gain > ev.params.min_gain:
                queue.append((gain, change))
        queue.sort(key=lambda q: -q[0])
        touched: set[int] = set()
        candidate = list(routes)
        for _, change in queue:
            if touched.isdisjoint(change):
                touched.update(change)
                for r, new in change.items():
                    candidate[r] = new
        candidate = [r for r in candidate if r]
        if touched and _key(candidate) not in tabu:
            routes, k = candidate, 0
        else:
            k += 1
    return routes


def _shake(ev, hoods, routes, rng, deadline) -> list[Route]:
    """Leave the local optimum: take out customers that are close together, reinsert them.

    The thesis applied random moves here. Removing a small district and rebuilding it with
    cheapest insertion disturbs the plan just as much, but ends in far better places. Slightly
    worse plans are accepted on the way, less and less as the temperature falls.
    """
    current = best = routes
    cost = best_cost = sum(ev.cost(r) for r in routes)
    for step in range(ev.params.shakes):
        if time.perf_counter() > deadline:
            break
        heat = ev.params.temperature * (1 - step / ev.params.shakes)
        centre = rng.choice(list(ev.inst.customers))
        district = [centre, *hoods.near[centre]]
        gone = set(rng.sample(district, min(len(district), rng.randint(2, 12))))
        candidate = [tuple(c for c in r if c not in gone) for r in current]
        candidate = [r for r in candidate if r]
        order = list(gone)
        rng.shuffle(order)
        if rng.random() < 0.5:
            order.sort(key=lambda c: -ev.inst.stops[c].demand_kg)
        for c in order:
            near = set(hoods.near[c])
            options = [
                (*ins, i) for i, r in enumerate(candidate)
                if not near.isdisjoint(r) and (ins := _best_insertion(ev, r, c))
            ]
            if options:
                _, new_route, i = min(options)
                candidate[i] = new_route
            else:
                candidate.append((c,))
        new_cost = sum(ev.cost(r) for r in candidate)
        if new_cost < cost - heat * math.log(1 - rng.random()):
            current, cost = candidate, new_cost
            if cost < best_cost:
                best, best_cost = current, cost
    return best if best_cost < sum(ev.cost(r) for r in routes) else current


def solve(
    inst: Instance, params: Params | None = None, seed: int = 0, load_aware: bool = True
) -> Solution:
    """Plan the day. With ``load_aware=False`` the search only sees distance."""
    params, rng = params or Params(), random.Random(seed)
    ev = Evaluator(inst, params, load_aware)
    hoods = Neighbourhoods(inst, params, rng)
    start = time.perf_counter()
    deadline = start + params.time_limit_s

    def total(rs):
        return sum(ev.cost(r) for r in rs)

    best = construct(ev)
    history = [(0.0, total(best))]
    current, tabu, stale = best, [], 0
    while stale < params.rounds_without_gain and time.perf_counter() < deadline:
        current = _descend(ev, hoods, current, tabu, deadline)
        tabu = [*tabu, _key(current)][-params.tabu_size :]
        if total(current) < total(best) - params.min_gain:
            best, stale = current, 0
            history.append((time.perf_counter() - start, total(best)))
        else:
            stale += 1
        current = _shake(ev, hoods, best, rng, deadline)
    return summarise(inst, best, params, history)


def summarise(inst, routes, params: Params | None = None, history=None) -> Solution:
    """Price a plan with the full load-dependent model, whoever produced it."""
    ev = Evaluator(inst, params or Params())
    kwh = sum(ev.energy(r) for r in routes)
    cost = ev.params.route_cost * len(routes) + ev.params.energy_cost * kwh
    km = sum(ev.distance_km(r) for r in routes)
    return Solution(list(routes), cost, kwh, km, history or [])
