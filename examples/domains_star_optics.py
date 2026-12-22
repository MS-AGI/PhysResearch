"""domains: a stellar polytrope and an anti-reflection coating, checked against theory.

Run:  python examples/domains_star_optics.py
"""
import numpy as np

from _common import report_result
from physai.domains import cosmology, optics


def run(steps=1):
    """Repeat the calculation ``steps`` times."""
    for _ in range(steps):
        # Lane-Emden with n = 1 has its first zero (the stellar surface) at xi = pi.
        star = cosmology.lane_emden(1.0)
        # A quarter-wave layer with n = sqrt(n_glass) removes the reflection from glass.
        n_film = optics.quarter_wave_ar_index(1.0, 1.5)
        film = optics.thin_film(550e-9, 0.0, 1.0, [(n_film, 550e-9 / (4 * n_film))], 1.5, pol="s")
    print(star)
    print(film)
    xi = float(star["xi1"])
    return {"rel_err": abs(xi - np.pi) / np.pi, "reflectance": float(np.real(film["R"]))}


if __name__ == "__main__":
    result = run()
    print(result)
    report_result(result["rel_err"], result["rel_err"])