"""domains: a stellar polytrope and an anti-reflection coating, checked against theory.

Run:  python examples/domains_star_optics.py

Plots are saved to example_outputs/domains_star_optics/.
"""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from physresearch.visualization import plot_solution_1d
from physresearch.domains import cosmology, optics

OUT_DIR = Path("example_outputs") / "domains_star_optics"  # where the plots are written


def report_result(loss, rel_err=None, **extra):
    """Print the one machine-readable line that the CI summary parses."""
    record = {"loss": float(loss), "rel_err": None if rel_err is None else float(rel_err)}
    record.update({key: float(value) for key, value in extra.items()})
    print("PHYSRESEARCH_RESULT " + json.dumps(record), flush=True)


def save_figure(fig, name):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run(steps=1):
    """Repeat the calculation ``steps`` times."""
    for _ in range(steps):
        # Lane-Emden with n = 1 has its first zero (the stellar surface) at xi = pi.
        star = cosmology.lane_emden(1.0)
        # A quarter-wave layer with n = sqrt(n_glass) removes the reflection from glass.
        n_film = optics.quarter_wave_ar_index(1.0, 1.5)
        film = optics.thin_film(550e-9, 0.0, 1.0, [(n_film, 550e-9 / (4 * n_film))], 1.5, pol="s")
    wavelengths = np.linspace(400e-9, 750e-9, 200)
    coating = [(n_film, 550e-9 / (4 * n_film))]
    coated = [optics.thin_film(w, 0.0, 1.0, coating, 1.5, pol="s")["R"] for w in wavelengths]
    bare = [optics.thin_film(w, 0.0, 1.0, [], 1.5, pol="s")["R"] for w in wavelengths]
    fig, ax = plot_solution_1d(wavelengths * 1e9, np.array(coated), np.array(bare), xlabel="wavelength (nm)",
                               ylabel="reflectance", title="Anti-reflection coating", show_error=False)
    ax.legend(["quarter-wave coating", "bare glass"])
    save_figure(fig, "reflectance.png")
    print(star)
    print(film)
    xi = float(star["xi1"])
    return {"rel_err": abs(xi - np.pi) / np.pi, "reflectance": float(np.real(film["R"]))}


if __name__ == "__main__":
    result = run()
    print(result)
    report_result(result["rel_err"], result["rel_err"])
