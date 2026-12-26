"""uq: uncertainty of a decay time, three ways (Fisher, profile likelihood, MCMC).

Model y = A exp(-t / tau) with Gaussian noise. Run:  python examples/uq_decay_fit.py

Plots are saved to example_outputs/uq_decay_fit/.
"""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from physresearch.visualization import plot_solution_1d
from physresearch import uq

OUT_DIR = Path("example_outputs") / "uq_decay_fit"  # where the plots are written


def report_result(loss, rel_err=None, **extra):
    """Print the one machine-readable line that the CI summary parses."""
    record = {"loss": float(loss), "rel_err": None if rel_err is None else float(rel_err)}
    record.update({key: float(value) for key, value in extra.items()})
    print("PHYSRESEARCH_RESULT " + json.dumps(record), flush=True)


def save_figure(fig, name):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / name, dpi=150, bbox_inches="tight")
    plt.close(fig)

A, TAU, NOISE = 2.0, 1.5, 0.05


def model(t, A, tau):
    return A * np.exp(-t / tau)


def run(steps=2000):
    """``steps`` is the number of MCMC steps."""
    t = np.linspace(0, 5, 60)
    y = model(t, A, TAU) + np.random.default_rng(0).normal(0, NOISE, t.size)

    fisher = uq.fisher_uncertainty(model, t, y, NOISE, theta=[1.0, 1.0])
    profile = uq.profile_likelihood(model, t, y, NOISE, theta=[1.0, 1.0])
    mcmc = uq.sample_posterior(model, t, y, NOISE, theta=[1.0, 1.0], n_steps=steps, rng=1)
    for name, estimate in (("Fisher", fisher), ("profile", profile), ("MCMC", mcmc)):
        print(f"--- {name} ---")
        print(estimate.summary())

    half_life = uq.propagate(lambda p: p[1] * np.log(2), fisher)
    print("half-life:", half_life)
    tau = float(mcmc.params["tau"])
    fitted = model(t, mcmc.params["A"], tau)
    fig, axes = plot_solution_1d(t, fitted, y, xlabel="t", ylabel="y", title="Decay fit (MCMC estimate)")
    axes[0].legend(["fit", "data"])
    save_figure(fig, "fit.png")
    return {"tau": tau, "rel_err": abs(tau - TAU) / TAU}


if __name__ == "__main__":
    result = run()
    print(result)
    report_result(result["rel_err"], result["rel_err"])
