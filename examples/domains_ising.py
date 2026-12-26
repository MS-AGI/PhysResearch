"""domains: Monte Carlo of the 2-D Ising model against Onsager's exact energy.

Run:  python examples/domains_ising.py

Plots are saved to example_outputs/domains_ising/.
"""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from physresearch.visualization import plot_solution_1d, plot_solution_2d
from physresearch.domains import statsmech

OUT_DIR = Path("example_outputs") / "domains_ising"  # where the plots are written


def report_result(loss, rel_err=None, **extra):
    """Print the one machine-readable line that the CI summary parses."""
    record = {"loss": float(loss), "rel_err": None if rel_err is None else float(rel_err)}
    record.update({key: float(value) for key, value in extra.items()})
    print("PHYSRESEARCH_RESULT " + json.dumps(record), flush=True)


def save_figure(fig, name):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run(steps=1000):
    """``steps`` is the number of measurement steps."""
    T = 3.0  # above the critical temperature, about 2.27
    model = statsmech.IsingModel(L=16, seed=0, start="up")
    samples = statsmech.simulate(model, T, n_therm=200, n_meas=steps, algorithm="wolff")
    energy = float(samples["e"].mean())
    exact = float(statsmech.onsager_energy(T))
    sweeps = np.arange(1, len(samples["e"]) + 1)
    fig, _ = plot_solution_1d(sweeps, np.cumsum(samples["e"]) / sweeps, np.full(sweeps.size, exact),
                              xlabel="measurement", ylabel="energy per site",
                              title="Running mean vs Onsager", show_error=False)
    save_figure(fig, "energy.png")
    site = np.arange(model.L)
    fig, _ = plot_solution_2d(site, site, model.state.astype(float), clabel="spin",
                              title=f"Spins at T = {T}", show_contours=False)
    save_figure(fig, "spins.png")
    return {"energy": energy, "rel_err": abs(energy - exact) / abs(exact)}


if __name__ == "__main__":
    result = run()
    print(result)
    report_result(result["rel_err"], result["rel_err"])
