"""experiment: find and fit two spectral peaks on a sloping, noisy background.

Run:  python examples/experiment_peak_fit.py
"""
import numpy as np

from _common import report_result
from physai import experiment as ex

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
    return {"reduced_chi2": float(fit.chi2 / fit.dof), "rel_err": worst}


if __name__ == "__main__":
    result = run()
    print(result)
    report_result(result["reduced_chi2"], result["rel_err"])