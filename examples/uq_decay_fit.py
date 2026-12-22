"""uq: uncertainty of a decay time, three ways (Fisher, profile likelihood, MCMC).

Model y = A exp(-t / tau) with Gaussian noise. Run:  python examples/uq_decay_fit.py
"""
import numpy as np

from _common import report_result
from physai import uq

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
    return {"tau": tau, "rel_err": abs(tau - TAU) / TAU}


if __name__ == "__main__":
    result = run()
    print(result)
    report_result(result["rel_err"], result["rel_err"])