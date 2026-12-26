"""units: unit conversion, dimensionless numbers and Buckingham pi for water in a pipe.

Run:  python examples/units_pipe_flow.py

Plots are saved to example_outputs/units_pipe_flow/.
"""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from physresearch.visualization import plot_solution_1d
from physresearch.units import Q, buckingham_pi, dimensionless_numbers

OUT_DIR = Path("example_outputs") / "units_pipe_flow"  # where the plots are written


def report_result(loss, rel_err=None, **extra):
    """Print the one machine-readable line that the CI summary parses."""
    record = {"loss": float(loss), "rel_err": None if rel_err is None else float(rel_err)}
    record.update({key: float(value) for key, value in extra.items()})
    print("PHYSRESEARCH_RESULT " + json.dumps(record), flush=True)


def save_figure(fig, name):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run(steps=1):
    """Repeat the calculation ``steps`` times; return Re and its error."""
    for _ in range(steps):
        rho = Q(1000.0, "kg/m^3")
        speed = Q(7.2, "km/h")          # 2 m/s
        diameter = Q(5.0, "cm")
        mu = Q(1.0e-3, "Pa*s")

        reynolds = (rho * speed * diameter / mu).to("1").magnitude
        report = dimensionless_numbers(rho=rho, U=speed, L=diameter, mu=mu)
        groups = buckingham_pi({"rho": rho, "U": speed, "L": diameter, "mu": mu})
    speeds = np.linspace(0.1, 3.0, 100)
    numbers = np.array([(rho * Q(float(v), "m/s") * diameter / mu).to("1").magnitude for v in speeds])
    fig, ax = plot_solution_1d(speeds, numbers, xlabel="speed (m/s)", ylabel="Re",
                               title="Pipe Reynolds number")
    ax.axvline(2.0, color="#ff7f0e", linestyle="--")
    ax.legend(["Re(speed)", "this flow"])
    save_figure(fig, "reynolds.png")
    print(report)
    print("pi groups:", groups)
    return {"Re": float(reynolds), "rel_err": abs(float(reynolds) - 1.0e5) / 1.0e5}


if __name__ == "__main__":
    result = run()
    print(result)
    report_result(result["rel_err"], result["rel_err"])
