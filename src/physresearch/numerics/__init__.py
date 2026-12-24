"""Native classical numerics (NumPy/SciPy only).

* :mod:`~physresearch.numerics.solvers`  stiff/IMEX/exponential time-steppers, P1 finite elements with adaptive
  refinement, shock-capturing finite volumes (WENO5, adaptive 1-D), eigen back-ends, adjoint design and control.
* :mod:`~physresearch.numerics.analysis` continuation, bifurcations, Floquet multipliers, perturbation and asymptotics.
"""
import importlib

__all__ = ["solvers", "analysis"]


def __getattr__(name):
    if name in __all__:
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")