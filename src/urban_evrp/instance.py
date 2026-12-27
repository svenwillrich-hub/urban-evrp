"""Problem data and a generator for synthetic, Berlin-shaped delivery days."""

import json
import math
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .energy import Vehicle, arc_energy_bounds, travel_time

DEPOT_BERLIN = (52.5200, 13.4050)
DETOUR = 1.3  # street distance divided by beeline, a common value for European cities
SHIFT_S = 9 * 3600


@dataclass(frozen=True)
class Stop:
    lat: float
    lon: float
    demand_kg: float = 0.0
    service_s: float = 0.0
    earliest_s: float = 0.0
    latest_s: float = SHIFT_S


@dataclass
class Instance:
    """Index 0 is the depot, 1..n are customers."""

    stops: list[Stop]
    vehicle: Vehicle = field(default_factory=Vehicle)

    def __post_init__(self):
        n = len(self.stops)
        self.dist = [[0.0] * n for _ in range(n)]
        self.time = [[0.0] * n for _ in range(n)]
        self.e_empty = [[0.0] * n for _ in range(n)]
        self.e_full = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                d = DETOUR * haversine_m(self.stops[i], self.stops[j])
                speed, stops_per_km = traffic(self.stops[i], self.stops[j])
                k = d / 1000 * stops_per_km
                self.dist[i][j] = d
                self.time[i][j] = travel_time(self.vehicle, d, speed, k)
                self.e_empty[i][j], self.e_full[i][j] = arc_energy_bounds(
                    self.vehicle, d, speed, k
                )

    @property
    def customers(self) -> range:
        return range(1, len(self.stops))

    def save(self, path: str | Path) -> None:
        data = {"vehicle": asdict(self.vehicle), "stops": [asdict(s) for s in self.stops]}
        Path(path).write_text(json.dumps(data, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Instance":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls([Stop(**s) for s in data["stops"]], Vehicle(**data["vehicle"]))


def haversine_m(a: Stop, b: Stop) -> float:
    p1, p2 = math.radians(a.lat), math.radians(b.lat)
    dp, dl = p2 - p1, math.radians(b.lon - a.lon)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6_371_000 * math.asin(math.sqrt(h))


def traffic(a: Stop, b: Stop) -> tuple[float, float]:
    """Cruising speed (m/s) and stops per km. The centre is slower and stops more often."""
    centre = Stop(*DEPOT_BERLIN)
    mid = Stop((a.lat + b.lat) / 2, (a.lon + b.lon) / 2)
    share_outside = min(1.0, haversine_m(mid, centre) / 9000)
    return (30 + 20 * share_outside) / 3.6, 3.0 - 1.8 * share_outside


def generate(customers: int, seed: int = 0, vehicle: Vehicle | None = None) -> Instance:
    """Random orders around a few hot spots, 16 % of them with a time window.

    The share of time windows and the range of service times follow the figures reported
    in the thesis. Locations and weights are synthetic.
    """
    rng = random.Random(seed)
    lat0, lon0 = DEPOT_BERLIN
    depot = Stop(lat0 - 0.03, lon0 + 0.05)
    hubs = [(rng.gauss(lat0, 0.035), rng.gauss(lon0, 0.06)) for _ in range(6)]
    stops = [depot]
    for _ in range(customers):
        if rng.random() < 0.7:
            hub = rng.choice(hubs)
            lat, lon = rng.gauss(hub[0], 0.01), rng.gauss(hub[1], 0.016)
        else:
            lat, lon = rng.gauss(lat0, 0.045), rng.gauss(lon0, 0.075)
        window = (0.0, SHIFT_S)
        if rng.random() < 0.16:
            start = rng.uniform(0, 5) * 3600
            window = (start, start + rng.uniform(1.5, 3) * 3600)
        stops.append(
            Stop(
                round(lat, 5), round(lon, 5),
                demand_kg=round(min(150, rng.lognormvariate(3.2, 0.7)), 1),
                service_s=round(min(570, 60 + rng.expovariate(1 / 90))),
                earliest_s=round(window[0]), latest_s=round(window[1]),
            )
        )
    return Instance(stops, vehicle or Vehicle())
