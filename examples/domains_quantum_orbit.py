"""domains: a quantum spin pair and a planetary orbit, each checked against theory.

Run:  python examples/domains_quantum_orbit.py

Plots are saved to example_outputs/domains_quantum_orbit/.
"""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from physresearch.visualization import plot_solution_1d
from physresearch.domains import nbody, quantum

OUT_DIR = Path("example_outputs") / "domains_quantum_orbit"  # where the plots are written


def report_result(loss, rel_err=None, **extra):
    """Print the one machine-readable line that the CI summary parses."""
    record = {"loss": float(loss), "rel_err": None if rel_err is None else float(rel_err)}
    record.update({key: float(value) for key, value in extra.items()})
    print("PHYSRESEARCH_RESULT " + json.dumps(record), flush=True)


def save_figure(fig, name):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run(steps=2000):
    """``steps`` is the number of integrator steps for one orbit."""
    # Two-site Heisenberg chain: the singlet ground state has E = -3J/4.
    energies, _ = quantum.exact_diagonalization(quantum.heisenberg_chain(2, J=1.0), k=1)
    spin_error = abs(float(energies[0]) + 0.75) / 0.75

    # Kepler orbit (a = 1, e = 0.5, mu = 1): integrate one period, compare with the exact orbit.
    period = 2 * np.pi
    r0, v0 = nbody.kepler_orbit(np.array([0.0]), a=1.0, e=0.5)

    def accel(q, *_):
        return -q / np.linalg.norm(q, axis=-1, keepdims=True) ** 3

    path = nbody.integrate(r0, v0, accel, period / steps, steps, scheme="yoshida4")
    orbit_error = float(np.linalg.norm(path["q"][-1] - r0))
    q = path["q"].reshape(-1, 2)
    fig, ax = plot_solution_1d(q[:, 0], q[:, 1], xlabel="x", ylabel="y", title="Kepler orbit, e = 0.5")
    ax.get_legend().remove()
    ax.set_aspect("equal")
    save_figure(fig, "orbit.png")
    return {"spin_rel_err": spin_error, "orbit_err": orbit_error}


if __name__ == "__main__":
    result = run()
    print(result)
    report_result(result["orbit_err"], result["spin_rel_err"])
