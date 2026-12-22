"""domains: Monte Carlo of the 2-D Ising model against Onsager's exact energy.

Run:  python examples/domains_ising.py
"""
from _common import report_result
from physai.domains import statsmech


def run(steps=1000):
    """``steps`` is the number of measurement steps."""
    T = 3.0  # above the critical temperature, about 2.27
    model = statsmech.IsingModel(L=16, seed=0, start="up")
    samples = statsmech.simulate(model, T, n_therm=200, n_meas=steps, algorithm="wolff")
    energy = float(samples["e"].mean())
    exact = float(statsmech.onsager_energy(T))
    return {"energy": energy, "rel_err": abs(energy - exact) / abs(exact)}


if __name__ == "__main__":
    result = run()
    print(result)
    report_result(result["rel_err"], result["rel_err"])