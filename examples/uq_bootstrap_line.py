"""uq: bootstrap errors of a straight-line fit, compared with the Fisher errors.

Run:  python examples/uq_bootstrap_line.py
"""
import numpy as np

from _common import report_result
from physai import uq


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
    return {"slope": slope, "rel_err": abs(slope - 2.0) / 2.0, "stderr_ratio": ratio}


if __name__ == "__main__":
    result = run()
    print(result)
    report_result(result["rel_err"], result["rel_err"])