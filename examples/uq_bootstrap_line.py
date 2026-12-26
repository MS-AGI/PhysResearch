"""uq: bootstrap errors of a straight-line fit, compared with the Fisher errors.

Run:  python examples/uq_bootstrap_line.py

Plots are saved to example_outputs/uq_bootstrap_line/.
"""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from physresearch.visualization import plot_solution_1d
from physresearch import uq

OUT_DIR = Path("example_outputs") / "uq_bootstrap_line"  # where the plots are written


def report_result(loss, rel_err=None, **extra):
    """Print the one machine-readable line that the CI summary parses."""
    record = {"loss": float(loss), "rel_err": None if rel_err is None else float(rel_err)}
    record.update({key: float(value) for key, value in extra.items()})
    print("PHYSRESEARCH_RESULT " + json.dumps(record), flush=True)


def save_figure(fig, name):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def line(x, slope, offset):
    return slope * x + offset


def run(steps=500):
    """``steps`` is the number of bootstrap replicates."""
    x = np.linspace(0, 10, 80)
    y = line(x, 2.0, 1.0) + np.random.default_rng(0).normal(0, 0.5, x.size)
    boot = uq.bootstrap(line, x, y, 0.5, theta=[1.0, 0.0], n_boot=steps, rng=1)
    fisher = uq.fisher_uncertainty(line, x, y, 0.5, theta=[1.0, 0.0])
    print(boot.summary())
    slope = float(boot.params["slope"])
    ratio = float(boot.stderr[0] / fisher.stderr[0])
    fitted = line(x, boot.params["slope"], boot.params["offset"])
    fig, axes = plot_solution_1d(x, fitted, y, ylabel="y", title="Straight-line fit")
    axes[0].legend(["fit", "data"])
    save_figure(fig, "fit.png")
    return {"slope": slope, "rel_err": abs(slope - 2.0) / 2.0, "stderr_ratio": ratio}


if __name__ == "__main__":
    result = run()
    print(result)
    report_result(result["rel_err"], result["rel_err"])
