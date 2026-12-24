"""Dimensional reference forms of the scalar registry PDEs.

The registry residuals are Python code with their coefficients baked in, so they cannot be introspected for units.
This table gives each equation's *physical* form in LaTeX (the same operator the residual implements, with the
registry's parameter names) so that its units can be checked, inferred and nondimensionalised::

    physresearch.units.check_registry_dimensions("heat", field_unit="K")           # -> [alpha] = m^2/s
    physresearch.units.nondimensionalise_pde("burgers", fields={"u": Quantity(2, "m/s")}, ...)

Equations that are written for an arbitrary number of spatial dimensions use ``\\nabla^2`` and take
``spatial_dims``; the registry's default parameters correspond to unit scales in a consistent unit system.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .dimcheck import DimensionReport, check_equation_dimensions
from .nondim import NondimResult, nondimensionalise
from .quantity import Quantity

__all__ = ["REFERENCE_EQUATIONS", "check_registry_dimensions", "nondimensionalise_pde", "reference_equation"]

# name -> (equations, fields, parameters, steady?, note)
REFERENCE_EQUATIONS: Dict[str, Dict[str, Any]] = {
    "heat": {"equations": [r"u_{t} = \alpha \nabla^2 u + f"], "fields": ["u", "f"], "parameters": ["alpha"],
             "note": "du/dt - alpha lap u = f"},
    "wave": {"equations": [r"u_{tt} = c^2 \nabla^2 u + f"], "fields": ["u", "f"], "parameters": ["c"],
             "note": "d2u/dt2 - c^2 lap u = f"},
    "burgers": {"equations": [r"u_{t} + u u_{x} = \nu u_{xx}"], "fields": ["u"], "parameters": ["nu"], "dims": 1,
                "note": "u is a velocity"},
    "advection": {"equations": [r"u_{t} + c u_{x} = 0"], "fields": ["u"], "parameters": ["c"], "dims": 1,
                  "note": "1-D reference form; the registry takes a velocity vector"},
    "helmholtz": {"equations": [r"\nabla^2 u + k^2 u = f"], "fields": ["u", "f"], "parameters": ["k"], "steady": True,
                  "note": "k is a wavenumber"},
    "poisson": {"equations": [r"-\nabla^2 u = f"], "fields": ["u", "f"], "parameters": [], "steady": True,
                "note": "f is the source term"},
    "fisher_kpp": {"equations": [r"u_{t} = D \nabla^2 u + r u (1 - u)"], "fields": ["u"], "parameters": ["D", "r"],
                   "note": "u is dimensionless"},
    "klein_gordon": {"equations": [r"u_{tt} = c^2 \nabla^2 u - m^2 u + f"], "fields": ["u", "f"], "parameters": ["c", "m"],
                     "note": "m has dimension 1/time here (m c^2/hbar in physical mass units)"},
}
_AXES = ("x", "y", "z")


def reference_equation(name: str, spatial_dims: int = 1) -> Tuple[List[str], List[str], List[str], List[str], Optional[str]]:
    """``(equations, fields, coordinates, parameters, time_coordinate)`` for a registry PDE."""
    if name not in REFERENCE_EQUATIONS:
        raise KeyError(f"no reference form for {name!r}; available: {sorted(REFERENCE_EQUATIONS)}")
    ref = REFERENCE_EQUATIONS[name]
    dims = ref.get("dims", spatial_dims)
    if not 1 <= dims <= 3:
        raise ValueError("spatial_dims must be 1, 2 or 3")
    eqs = list(ref["equations"])
    coords = list(_AXES[:dims]) + ([] if ref.get("steady") else ["t"])
    return eqs, list(ref["fields"]), coords, list(ref["parameters"]), None if ref.get("steady") else "t"


def check_registry_dimensions(
    name: str, *, spatial_dims: int = 1, field_unit: Any = None, length_unit: Any = "m", time_unit: Any = "s",
    parameters: Optional[Mapping[str, Any]] = None, source_unit: Any = None, raise_on_error: bool = True,
) -> DimensionReport:
    """Check / infer the units of a registry PDE.

    Anything left as ``None`` is inferred from the equation (e.g. ``check_registry_dimensions("heat", field_unit="K")``
    reports ``[alpha] = m^2/s`` and ``[f] = K/s``).
    """
    eqs, fields, coords, plist, tcoord = reference_equation(name, spatial_dims)
    field_units = {"u": field_unit}
    if "f" in fields:
        field_units["f"] = source_unit
    coord_units = {c: (time_unit if c == tcoord else length_unit) for c in coords}
    params = {p: (parameters or {}).get(p) for p in plist}
    return check_equation_dimensions(
        eqs, fields=fields, coordinates=coords, field_units=field_units, coordinate_units=coord_units,
        parameters=params, time_coordinate=tcoord, raise_on_error=raise_on_error,
    )


def nondimensionalise_pde(
    name: str, *, fields: Mapping[str, Quantity], coordinates: Mapping[str, Quantity],
    parameters: Mapping[str, Any], spatial_dims: int = 1, time_scale: Any = "auto",
) -> NondimResult:
    """Nondimensionalise a registry PDE; ``coordinates`` need an entry per axis (and ``t`` for time-dependent ones)."""
    eqs, flds, coords, plist, tcoord = reference_equation(name, spatial_dims)
    missing = [c for c in coords if c not in coordinates]
    if missing:
        raise ValueError(f"coordinates is missing extents for {missing}")
    # Fields not supplied (e.g. an absent source term f) are dropped by solving it out of the equation.
    absent = [f for f in flds if f not in fields]
    if absent:
        eqs = [_drop_source(e, absent) for e in eqs]
        flds = [f for f in flds if f in fields]
    return nondimensionalise(
        eqs, fields={f: fields[f] for f in flds}, coordinates={c: coordinates[c] for c in coords},
        parameters={p: parameters[p] for p in plist}, time_coordinate=tcoord, time_scale=time_scale,
    )


def _drop_source(equation: str, absent: Sequence[str]) -> str:
    out = equation
    for f in absent:
        out = out.replace(f" + {f}", "").replace(f"+ {f}", "")
        if out.rstrip().endswith(f"= {f}"):
            out = out.rstrip()[: -len(f)] + "0"
    return out
