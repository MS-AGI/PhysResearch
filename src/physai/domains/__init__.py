"""Reference toolkits for problems that are not one PDE (NumPy/SciPy only).

Each area is its own module and is imported on first use, so ``import physai`` stays light::

    from physai.domains import quantum, statsmech
    statsmech.simulate(model, T=2.0)         # lattice Monte Carlo

    import physai
    physai.domains.qft.gamma_matrices("weyl")  # also works, no extra import needed

Names are deliberately not re-exported flat: several areas define the same short name
(``statsmech.simulate`` vs the main :func:`physai.simulate`).
"""
from __future__ import annotations

import importlib
from typing import Any, List

_MODULES = (
    "angular_momentum", "condensed", "cosmology", "eigenvalues", "eqs_from_tfposa", "fluids_plasma",
    "nbody", "optics", "particle", "qft", "quantum", "spectral", "statsmech", "stochastic",
)

__all__ = list(_MODULES)


def __getattr__(name: str) -> Any:
    if name in _MODULES:
        module = importlib.import_module(f".{name}", __name__)
        globals()[name] = module  # cache: later lookups skip __getattr__
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> List[str]:
    return sorted(set(globals()) | set(_MODULES))