"""Accuracy and time of the classical Volterra and Fredholm solvers (NumPy/SciPy).

``--steps`` sets the Volterra time-step count.
"""
import numpy as np

from _bench import main
from physresearch.integro import solve_fredholm, solve_volterra_ide


def run(n_steps):
    # u' = -int_0^t u, u(0) = 1  ->  u = cos t
    volterra = solve_volterra_ide(lambda t, u, i: -i, lambda t, s, u: u,
                                  (0.0, 3.0), 1.0, n_steps=n_steps)
    # u = x + int_0^1 x y u(y) dy  ->  u = 1.5 x
    fredholm = solve_fredholm(lambda x, y, u: x * y * u, lambda x: x, 0.0, 1.0)
    return {
        "volterra_max_error": float(np.abs(volterra["u"] - np.cos(volterra["t"])).max()),
        "fredholm_max_error": float(np.abs(fredholm["u"] - 1.5 * fredholm["x"]).max()),
    }


if __name__ == "__main__":
    main("classical-IDE", "numpy", 800, run)