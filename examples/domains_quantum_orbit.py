"""domains: a quantum spin pair and a planetary orbit, each checked against theory.

Run:  python examples/domains_quantum_orbit.py
"""
import numpy as np

from _common import report_result
from physai.domains import nbody, quantum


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
    return {"spin_rel_err": spin_error, "orbit_err": orbit_error}


if __name__ == "__main__":
    result = run()
    print(result)
    report_result(result["orbit_err"], result["spin_rel_err"])