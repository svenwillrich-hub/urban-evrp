from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .instance import Instance  # noqa: E402
from .solver import Solution  # noqa: E402


def plot_plan(inst: Instance, plans: dict[str, Solution], path: str | Path) -> None:
    fig, axes = plt.subplots(1, len(plans), figsize=(6.2 * len(plans), 5.4), squeeze=False)
    colours = plt.get_cmap("tab10").colors
    depot = inst.stops[0]
    for ax, (title, sol) in zip(axes[0], plans.items(), strict=True):
        for k, route in enumerate(sol.routes):
            pts = [inst.stops[c] for c in (0, *route, 0)]
            ax.plot([p.lon for p in pts], [p.lat for p in pts], "-o", ms=4, lw=1.6,
                    color=colours[k % 10])
        ax.plot(depot.lon, depot.lat, "s", ms=11, color="black")
        ax.set_title(f"{title}\n{len(sol.routes)} vans, {sol.energy_kwh:.1f} kWh, "
                     f"{sol.distance_km:.0f} km", fontsize=11, loc="left")
        ax.set_aspect(1.64)
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
