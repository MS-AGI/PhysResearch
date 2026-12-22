"""experiment: find the period of an unevenly sampled signal (Lomb-Scargle).

Run:  python examples/experiment_periodogram.py
"""
import numpy as np

from _common import report_result
from physai import experiment as ex

FREQ = 1.7  # cycles per unit time


def run(steps=1):
    """Repeat the search ``steps`` times."""
    rng = np.random.default_rng(0)
    t = np.sort(rng.uniform(0, 20, 150))
    y = np.sin(2 * np.pi * FREQ * t) + rng.normal(0, 0.3, t.size)
    for _ in range(steps):
        result = ex.lomb_scargle(t, y, fmin=0.1, fmax=5.0, oversample=20)
        best = float(result.freq[np.argmax(result.power)])
    return {"freq": best, "rel_err": abs(best - FREQ) / FREQ}


if __name__ == "__main__":
    result = run()
    print(result)
    report_result(result["rel_err"], result["rel_err"])