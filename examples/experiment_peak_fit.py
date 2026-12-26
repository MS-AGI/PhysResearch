"""experiment: find and fit two spectral peaks on a sloping, noisy background.

Run:  python examples/experiment_peak_fit.py

Plots are saved to example_outputs/experiment_peak_fit/.
"""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from physresearch.visualization import plot_solution_1d
from physresearch import experiment as ex

OUT_DIR = Path("example_outputs") / "experiment_peak_fit"  # where the plots are written


def report_result(loss, rel_err=None, **extra):
    """Print the one machine-readable line that the CI summary parses."""
    record = {"loss": float(loss), "rel_err": None if rel_err is None else float(rel_err)}
    record.update({key: float(value) for key, value in extra.items()})
    print("PHYSRESEARCH_RESULT " + json.dumps(record), flush=True)


def save_figure(fig, name):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / name, dpi=150, bbox_inches="tight")
    plt.close(fig)

TRUE_CENTERS = np.array([3.0, 6.5])


def run(steps=1):
    """Fit ``steps`` independent noisy spectra; return chi2 and the worst centre error."""
    x = np.linspace(0, 10, 500)
    clean = ex.gaussian(x, 5.0, 3.0, 0.8) + ex.gaussian(x, 3.0, 6.5, 1.2) + 0.2 + 0.05 * x
    worst = 0.0
    for seed in range(steps):
        y = clean + np.random.default_rng(seed).normal(0, 0.05, x.size)
        fit = ex.fit_peaks(x, y, list(TRUE_CENTERS + 0.2), profile="gaussian",
                           background=1, yerr=np.full(x.size, 0.05))
        centers = np.sort([v for n, v in zip(fit.names, fit.values) if "center" in n])
        worst = max(worst, float(np.max(np.abs(centers - TRUE_CENTERS) / TRUE_CENTERS)))
    fig, axes = plot_solution_1d(x, fit.predict(x), y, ylabel="signal", title="Two-peak fit (last spectrum)")
    axes[0].legend(["fit", "data"])
    save_figure(fig, "fit.png")
    return {"reduced_chi2": float(fit.chi2 / fit.dof), "rel_err": worst}


if __name__ == "__main__":
    result = run()
    print(result)
    report_result(result["reduced_chi2"], result["rel_err"])
