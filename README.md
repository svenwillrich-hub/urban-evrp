# Urban EVRP

[![CI](https://github.com/svenwillrich-hub/urban-evrp/actions/workflows/ci.yml/badge.svg)](https://github.com/svenwillrich-hub/urban-evrp/actions/workflows/ci.yml)

Route planning for electric delivery vans. It decides which van serves which customer in which order, with time windows, payload and a battery that drains faster when the van is full.

![The same 60 customers, planned by simple insertion and by the metaheuristic](docs/routes.png)

This is a fresh Python implementation of the ideas in my master's thesis, *Solving the Urban Electric Vehicle Routing Problem with Metaheuristics* (Freie Universität Berlin, 2016). It contains neither the original Java code nor the original data.

## Does the energy model matter?

Most planners treat consumption as a constant per kilometre. In reality a loaded van needs more, so it pays to deliver heavy parcels early. Averages over three synthetic days per size, 20 seconds each on one core, every plan priced with the same load-dependent model:

| Customers | Method | Vans | Distance (km) | Energy (kWh) | Cost (€) |
|---|---|---|---|---|---|
| 50 | This solver, distance only | 2.3 | 145.9 | 22.14 | 111.64 |
| 50 | This solver, load-aware | 2.3 | 151.4 | 21.60 | 111.48 |
| 50 | PyVRP, distance only | 2.3 | 145.4 | 22.22 | 111.67 |
| 100 | This solver, distance only | 4.0 | 218.1 | 32.68 | 189.80 |
| 100 | This solver, load-aware | 4.0 | 217.6 | 31.61 | 189.48 |
| 100 | PyVRP, distance only | 4.0 | 211.3 | 31.30 | 189.39 |
| 150 | This solver, distance only | 6.0 | 288.2 | 43.00 | 282.90 |
| 150 | This solver, load-aware | 6.0 | 291.4 | 41.79 | 282.54 |
| 150 | PyVRP, distance only | 6.0 | 269.5 | 40.38 | 282.11 |

- **Yes, by about 3 %.** With the same search and the same time, the load-aware version uses 2 to 3 % less energy than the distance-only version. For 50 customers it does so on *longer* routes.
- **A strong solver beats a clever model once the problem grows.** [PyVRP](https://github.com/PyVRP/PyVRP) knows nothing about load, but its C++ core finds shorter routes. It needs more energy for 50 customers, slightly less for 100 and clearly less for 150.
- **Vans dominate the bill.** Both solvers find the same fleet size. The remaining differences are well below one euro per day here, which is why the number of routes comes first in the objective.

In a real project I would therefore start with PyVRP plus a load-dependent check. My [fork](https://github.com/svenwillrich-hub/PyVRP/blob/main/notebooks/limited_range.ipynb) contains a notebook on exactly that.

## How it works

```mermaid
flowchart LR
    A[Cheapest insertion] --> B[Dissolve smallest route] --> C[Variable neighbourhood descent]
    C --> D[Keep the best plan] --> E[Shake: remove and reinsert a district]
    E --> B
    C -.- T[(Tabu list)]
```

- **Energy model.** Air drag, rolling resistance, acceleration with recuperation and auxiliary consumers for a Nissan e-NV200. Because energy is almost linear in mass, each street arc is simulated only twice, empty and full, and interpolated in between. A test confirms that the error stays below 0.1 %.
- **Five neighbourhoods.** Exchanges between three and two routes, relocation, Or-opt and 2-opt.
- **Constraints.** Payload, time windows, shift length and battery are checked for every candidate route.
- **Verified.** For small instances the tests enumerate all possible plans, and the solver has to hit the optimum.

What I changed compared to the thesis: the shake removes and reinserts a whole district instead of applying random moves, the search only connects customers with their nearest neighbours, and the energy model includes recuperation.

## Run it

```bash
pip install -e ".[dev]"
urban-evrp --customers 80 --seed 1 --time 30 --plot routes.png
pytest

pip install -e ".[benchmark]"
python benchmarks/run.py               # reproduce the table, about ten minutes
```

Use `--save-instance` and `--instance` to write and read your own data as JSON.

## Limits

- Distances are beelines times 1.3, and traffic depends only on the distance to the centre. For real plans, plug in a matrix from OSRM or Valhalla.
- No charging on the road. In dense cities the payload usually runs out before the battery does.
- Pure Python. Good for reading and experimenting, not for a fleet of 200 vans.

## Author

Dr. Sven-Erik Willrich, [svenwillrich.de](https://svenwillrich.de/en/). MIT license.
