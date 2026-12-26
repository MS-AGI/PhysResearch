"""experiment: find the period of an unevenly sampled signal (Lomb-Scargle).

Run:  python examples/experiment_periodogram.py

Plots are saved to example_outputs/experiment_periodogram/.
"""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from physresearch.visualization import plot_solution_1d
from physresearch import experiment as ex

OUT_DIR = Path("example_outputs") / "experiment_periodogram"  # where the plots are written


def report_result(loss, rel_err=None, **extra):
    """Print the one machine-readable line that the CI summary parses."""
    record = {"loss": float(loss), "rel_err": None if rel_err is None else float(rel_err)}
    record.update({key: float(value) for key, value in extra.items()})
    print("PHYSRESEARCH_RESULT " + json.dumps(record), flush=True)


def save_figure(fig, name):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / name, dpi=150, bbox_inches="tight")
    plt.close(fig)

FREQ = 1.7  # cycles per unit time


def run(steps=1):
    """Repeat the search ``steps`` times."""
    rng = np.random.default_rng(0)
    t = np.sort(rng.uniform(0, 20, 150))
    y = np.sin(2 * np.pi * FREQ * t) + rng.normal(0, 0.3, t.size)
    for _ in range(steps):
        result = ex.lomb_scargle(t, y, fmin=0.1, fmax=5.0, oversample=20)
        best = float(result.freq[np.argmax(result.power)])
    fig, ax = plot_solution_1d(result.freq, result.power, xlabel="frequency", ylabel="power",
                               title="Lomb-Scargle periodogram")
    ax.axvline(FREQ, color="#ff7f0e", linestyle="--", label="true frequency")
    ax.legend(["periodogram", "true frequency"])
    save_figure(fig, "periodogram.png")
    return {"freq": best, "rel_err": abs(best - FREQ) / FREQ}


if __name__ == "__main__":
    result = run()
    print(result)
    report_result(result["rel_err"], result["rel_err"])
