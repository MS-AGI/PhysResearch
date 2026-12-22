"""units: unit conversion, dimensionless numbers and Buckingham pi for water in a pipe.

Run:  python examples/units_pipe_flow.py
"""
from _common import report_result
from physai.units import Q, buckingham_pi, dimensionless_numbers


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
    print(report)
    print("pi groups:", groups)
    return {"Re": float(reynolds), "rel_err": abs(float(reynolds) - 1.0e5) / 1.0e5}


if __name__ == "__main__":
    result = run()
    print(result)
    report_result(result["rel_err"], result["rel_err"])