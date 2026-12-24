"""Nondimensionalisation: dimensionless groups (Re, Pe, Ma, Bo, ...), Buckingham-Pi, and automatic scaling.

* :func:`dimensionless_numbers` reports every classical group computable from the properties you give.
* :func:`buckingham_pi` returns a basis of independent dimensionless groups for any set of variables.
* :func:`nondimensionalise` rescales a LaTeX PDE system: it checks dimensions, picks characteristic scales
  (domain extents and field amplitudes from you, the time scale by dominant balance), and returns the
  dimensionless equation, the dimensionless groups multiplying each term, and before/after conditioning
  of the coefficient spread -- the quantity that governs how stiff the rescaled loss/system is.
"""
from __future__ import annotations

import ast
import math
import re
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import sympy as sp

from . import constants as _C
from .dimcheck import DimensionReport, check_equation_dimensions
from .dimensions import DIMENSIONLESS, Dimension, DimensionError
from .quantity import Quantity
from .registry import as_dimension, as_unit

__all__ = [
    "DimensionlessNumber", "DimensionlessReport", "dimensionless_numbers", "PiGroup", "buckingham_pi",
    "NondimResult", "NondimGroup", "nondimensionalise",
]


# ------------------------------------------------------------------------------------------ named groups
@dataclass
class DimensionlessNumber:
    name: str
    symbol: str
    value: float
    formula: str
    meaning: str
    regime: str = ""

    def __float__(self) -> float:
        return self.value


@dataclass
class DimensionlessReport:
    numbers: Dict[str, DimensionlessNumber] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)
    missing: Dict[str, List[str]] = field(default_factory=dict)

    def __getitem__(self, key: str) -> float:
        return self.numbers[key].value

    def __contains__(self, key: str) -> bool:
        return key in self.numbers

    def __iter__(self):
        return iter(self.numbers.values())

    def __len__(self) -> int:
        return len(self.numbers)

    def __str__(self) -> str:
        if not self.numbers:
            return "no dimensionless numbers computable from the supplied properties"
        rows = [f"{n.symbol:>5s} = {n.value:<12.5g} {n.formula:<28s} {n.regime}" for n in self.numbers.values()]
        return "\n".join(rows + [f"note: {m}" for m in self.notes])


def _re_regime(v: float) -> str:
    return "creeping/viscous" if v < 1 else "laminar" if v < 2300 else "transitional" if v < 4000 else "turbulent"


def _ma_regime(v: float) -> str:
    return "incompressible" if v < 0.3 else "subsonic compressible" if v < 0.8 else "transonic" if v < 1.2 else "supersonic" if v < 5 else "hypersonic"


def _bo_regime(v: float) -> str:
    return "surface tension dominates" if v < 0.1 else "comparable" if v < 10 else "gravity dominates"


def _kn_regime(v: float) -> str:
    return "continuum" if v < 0.01 else "slip flow" if v < 0.1 else "transitional" if v < 10 else "free molecular"


def _pe_regime(v: float) -> str:
    return "diffusion dominates" if v < 1 else "advection dominates"


def _fr_regime(v: float) -> str:
    return "subcritical" if v < 1 else "supercritical"


def _ra_regime(v: float) -> str:
    return "conductive (below ~1708 for a plate pair)" if v < 1708 else "convecting"


# name, symbol, required props, function of resolved props, formula text, meaning, regime
_NUMBERS: List[Tuple[str, str, Tuple[str, ...], Callable[[Dict[str, Quantity]], Quantity], str, str, Optional[Callable[[float], str]]]] = [
    ("Reynolds", "Re", ("U", "L", "nu"), lambda p: p["U"] * p["L"] / p["nu"], "U L / nu", "inertia / viscous", _re_regime),
    ("Peclet", "Pe", ("U", "L", "D"), lambda p: p["U"] * p["L"] / p["D"], "U L / D", "advection / mass diffusion", _pe_regime),
    ("Peclet (thermal)", "Pe_T", ("U", "L", "alpha"), lambda p: p["U"] * p["L"] / p["alpha"], "U L / alpha", "advection / heat diffusion", _pe_regime),
    ("Mach", "Ma", ("U", "c"), lambda p: p["U"] / p["c"], "U / c", "flow speed / sound speed", _ma_regime),
    ("Bond", "Bo", ("delta_rho", "g", "L", "sigma"), lambda p: p["delta_rho"] * p["g"] * p["L"] ** 2 / p["sigma"], "drho g L^2 / sigma", "gravity / surface tension", _bo_regime),
    ("Froude", "Fr", ("U", "g", "L"), lambda p: p["U"] / (p["g"] * p["L"]).sqrt(), "U / sqrt(g L)", "inertia / gravity", _fr_regime),
    ("Weber", "We", ("rho", "U", "L", "sigma"), lambda p: p["rho"] * p["U"] ** 2 * p["L"] / p["sigma"], "rho U^2 L / sigma", "inertia / surface tension", None),
    ("Capillary", "Ca", ("mu", "U", "sigma"), lambda p: p["mu"] * p["U"] / p["sigma"], "mu U / sigma", "viscous / surface tension", None),
    ("Prandtl", "Pr", ("nu", "alpha"), lambda p: p["nu"] / p["alpha"], "nu / alpha", "momentum / heat diffusivity", None),
    ("Schmidt", "Sc", ("nu", "D"), lambda p: p["nu"] / p["D"], "nu / D", "momentum / mass diffusivity", None),
    ("Lewis", "Le", ("alpha", "D"), lambda p: p["alpha"] / p["D"], "alpha / D", "heat / mass diffusivity", None),
    ("Rayleigh", "Ra", ("g", "beta", "dT", "L", "nu", "alpha"), lambda p: p["g"] * p["beta"] * p["dT"] * p["L"] ** 3 / (p["nu"] * p["alpha"]), "g beta dT L^3 / (nu alpha)", "buoyancy / dissipation", _ra_regime),
    ("Grashof", "Gr", ("g", "beta", "dT", "L", "nu"), lambda p: p["g"] * p["beta"] * p["dT"] * p["L"] ** 3 / p["nu"] ** 2, "g beta dT L^3 / nu^2", "buoyancy / viscous", None),
    ("Nusselt", "Nu", ("h", "L", "k"), lambda p: p["h"] * p["L"] / p["k"], "h L / k", "convective / conductive heat transfer", None),
    ("Strouhal", "St", ("f", "L", "U"), lambda p: p["f"] * p["L"] / p["U"], "f L / U", "oscillation / advection time", None),
    ("Knudsen", "Kn", ("lambda_mfp", "L"), lambda p: p["lambda_mfp"] / p["L"], "lambda / L", "mean free path / length", _kn_regime),
    ("Euler", "Eu", ("dp", "rho", "U"), lambda p: p["dp"] / (p["rho"] * p["U"] ** 2), "dp / (rho U^2)", "pressure / inertia", None),
    ("Rossby", "Ro", ("U", "omega", "L"), lambda p: p["U"] / (2 * p["omega"] * p["L"]), "U / (2 Omega L)", "inertia / Coriolis", None),
    ("Ekman", "Ek", ("nu", "omega", "L"), lambda p: p["nu"] / (2 * p["omega"] * p["L"] ** 2), "nu / (2 Omega L^2)", "viscous / Coriolis", None),
    ("Fourier", "Fo", ("alpha", "t", "L"), lambda p: p["alpha"] * p["t"] / p["L"] ** 2, "alpha t / L^2", "diffusion time / elapsed time", None),
    ("Magnetic Reynolds", "Rm", ("mu0", "sigma_e", "U", "L"), lambda p: p["mu0"] * p["sigma_e"] * p["U"] * p["L"], "mu0 sigma_e U L", "advection / magnetic diffusion", None),
    ("Hartmann", "Ha", ("B", "L", "sigma_e", "mu"), lambda p: p["B"] * p["L"] * (p["sigma_e"] / p["mu"]).sqrt(), "B L sqrt(sigma_e/mu)", "Lorentz / viscous", None),
    ("Alfven Mach", "M_A", ("U", "B", "rho", "mu0"), lambda p: p["U"] * (p["mu0"] * p["rho"]).sqrt() / p["B"], "U sqrt(mu0 rho) / B", "flow / Alfven speed", None),
]


def dimensionless_numbers(properties: Optional[Mapping[str, Any]] = None, **kwargs: Any) -> DimensionlessReport:
    """Compute every classical dimensionless group the supplied properties allow.

    Recognised property names (all :class:`Quantity`): ``rho`` density, ``U`` velocity, ``L`` length, ``mu``
    dynamic viscosity, ``nu`` kinematic viscosity, ``D`` mass diffusivity, ``alpha`` thermal diffusivity, ``c`` sound speed,
    ``sigma`` surface tension, ``g`` gravity, ``delta_rho`` density difference, ``beta`` thermal expansion,
    ``dT`` temperature difference, ``k`` thermal conductivity, ``cp`` specific heat, ``h`` heat-transfer
    coefficient, ``omega`` rotation rate, ``f`` frequency, ``lambda_mfp`` mean free path, ``dp`` pressure
    difference, ``t`` time, ``B`` magnetic field, ``sigma_e`` electrical conductivity, ``mu0`` (defaults to CODATA).
    ``nu`` and ``alpha`` are derived from ``mu, rho`` and ``k, rho, cp`` when absent.  Wrong units raise
    :class:`DimensionError` (a group that is not dimensionless means an input has the wrong dimension).

    >>> dimensionless_numbers(rho=Quantity(1000, "kg/m^3"), U=Quantity(1, "m/s"), L=Quantity(0.1, "m"),
    ...                       mu=Quantity(1e-3, "Pa*s"))["Re"]
    100000.0
    """
    props: Dict[str, Quantity] = {}
    for name, val in {**dict(properties or {}), **kwargs}.items():
        props[name] = val if isinstance(val, Quantity) else Quantity(val, "1")
    report = DimensionlessReport()
    if "nu" not in props and {"mu", "rho"} <= props.keys():
        props["nu"] = props["mu"] / props["rho"]
    if "alpha" not in props and {"k", "rho", "cp"} <= props.keys():
        props["alpha"] = props["k"] / (props["rho"] * props["cp"])
    if "delta_rho" not in props and "rho" in props:
        props["delta_rho"] = props["rho"]
        report.notes.append("Bond number uses rho for delta_rho; pass delta_rho for a two-fluid interface.")
    if "mu0" not in props:
        props["mu0"] = _C.mu0
    for name, symbol, req, fn, formula, meaning, regime in _NUMBERS:
        miss = [r for r in req if r not in props]
        if miss:
            report.missing[symbol] = miss
            continue
        val = fn(props)
        if not val.dimensionless:
            raise DimensionError(f"{name} number ({formula}) is not dimensionless with the given inputs: it has "
                                 f"dimension {val.dimension}; check the units of {', '.join(req)}")
        v = float(val)
        report.numbers[symbol] = DimensionlessNumber(name, symbol, v, formula, meaning, regime(v) if regime else "")
    return report


# -------------------------------------------------------------------------------------------- Buckingham Pi
@dataclass
class PiGroup:
    exponents: Dict[str, Fraction]

    @property
    def expression(self) -> str:
        pos = [f"{k}^{v}" if v != 1 else k for k, v in self.exponents.items() if v > 0]
        neg = [f"{k}^{-v}" if -v != 1 else k for k, v in self.exponents.items() if v < 0]
        return (" ".join(pos) or "1") + (" / (" + " ".join(neg) + ")" if neg else "")

    def evaluate(self, values: Mapping[str, Quantity]) -> float:
        out = Quantity(1.0, "1")
        for k, e in self.exponents.items():
            out = out * values[k] ** float(e)
        return float(out)

    def __str__(self) -> str:
        return self.expression


def buckingham_pi(variables: Mapping[str, Any]) -> List[PiGroup]:
    """Basis of independent dimensionless groups for ``variables`` (name -> unit/dimension/Quantity).

    The number of groups is ``n_variables - rank(dimension matrix)``.
    """
    names = list(variables)
    dims = [as_dimension(variables[n]) for n in names]
    M = sp.Matrix([[sp.Rational(d.exp[i].numerator, d.exp[i].denominator) for d in dims] for i in range(7)])
    groups = []
    for vec in M.nullspace():
        den = sp.ilcm(*[sp.Rational(x).q for x in vec])
        ints = [int(x * den) for x in vec]
        g = math.gcd(*[abs(i) for i in ints if i]) or 1
        ints = [i // g for i in ints]
        first = next(i for i in ints if i)
        if first < 0:
            ints = [-i for i in ints]
        groups.append(PiGroup({n: Fraction(i) for n, i in zip(names, ints) if i}))
    return groups


# ------------------------------------------------------------------------------------ equation scaling
@dataclass
class NondimGroup:
    name: str
    expression: str      # symbolic, in terms of parameters and scales
    value: float
    term: str            # which term of the equation it multiplies


@dataclass
class NondimResult:
    scales: Dict[str, Quantity]
    equations: List[str]
    parameters: Dict[str, float]
    groups: List[NondimGroup]
    time_extent: Optional[float]
    conditioning_before: float
    conditioning_after: float
    dimension_report: DimensionReport
    coordinates: Tuple[str, ...] = ()
    fields: Tuple[str, ...] = ()

    def to_dimensionless(self, name: str, quantity: Quantity) -> Any:
        """Dimensionless value of a physical coordinate/field quantity."""
        return (quantity / self.scales[name]).to_si().magnitude

    def to_physical(self, name: str, value: Any) -> Quantity:
        """Physical quantity for a dimensionless coordinate/field value."""
        return (self.scales[name] * np.asarray(value, dtype=float)) if not np.isscalar(value) else self.scales[name] * float(value)

    def scale_bounds(self, bounds: Mapping[str, Tuple[Quantity, Quantity]]) -> Dict[str, Tuple[float, float]]:
        """Dimensionless ``(lo, hi)`` for physical ``bounds[name] = (lo, hi)``."""
        return {n: (float(self.to_dimensionless(n, lo)), float(self.to_dimensionless(n, hi))) for n, (lo, hi) in bounds.items()}

    def report(self) -> str:
        lines = ["Nondimensionalisation"]
        for n, s in self.scales.items():
            lines.append(f"  scale {n}: {s}")
        for i, eq in enumerate(self.equations):
            lines.append(f"  equation {i + 1}: {eq}")
        for g in self.groups:
            lines.append(f"  {g.name} = {g.expression} = {g.value:.5g}   (multiplies {g.term})")
        if self.time_extent is not None:
            lines.append(f"  dimensionless time extent: {self.time_extent:.5g}")
        lines.append(f"  coefficient spread (max/min): {self.conditioning_before:.3g} -> {self.conditioning_after:.3g}")
        return "\n".join(lines)

    __str__ = report


_FUNCS = {"sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "tanh": sp.tanh, "exp": sp.exp, "log": sp.log,
          "sqrt": sp.sqrt, "abs": sp.Abs}


class _Converter:
    """AST -> SymPy with one symbol per field, coordinate, parameter and (field; derivative) pair."""

    def __init__(self, fields: Sequence[str], coords: Sequence[str], params: Sequence[str], spatial: Sequence[str]) -> None:
        self.fields, self.coords, self.params, self.spatial = set(fields), set(coords), set(params), list(spatial)
        self.field_syms: Dict[sp.Symbol, Tuple[str, str]] = {}     # symbol -> (field, index-suffix)
        self.deriv_syms: Dict[sp.Symbol, Tuple[str, str, Tuple[str, ...]]] = {}
        self.coord_syms = {c: sp.Symbol(c) for c in coords}
        self.param_syms = {p: sp.Symbol(p) for p in params}

    def field_symbol(self, node: ast.AST) -> Tuple[str, str, sp.Symbol]:
        suffix = ""
        if isinstance(node, ast.Subscript):
            suffix = ast.unparse(node.slice).replace(" ", "")
            node = node.value
        name = node.id  # validated upstream
        sym = sp.Symbol(f"{name}[{suffix}]" if suffix else name)
        self.field_syms[sym] = (name, suffix)
        return name, suffix, sym

    def deriv_symbol(self, name: str, suffix: str, coords: Sequence[str]) -> sp.Symbol:
        key = tuple(sorted(coords))
        sym = sp.Symbol(f"D({name}{'['+suffix+']' if suffix else ''};{','.join(key)})")
        self.deriv_syms[sym] = (name, suffix, key)
        return sym

    def conv(self, node: ast.AST) -> sp.Expr:
        if isinstance(node, ast.Expression):
            return self.conv(node.body)
        if isinstance(node, ast.Constant):
            return sp.nsimplify(node.value, rational=True) if isinstance(node.value, float) and float(node.value).is_integer() else sp.Float(node.value) if isinstance(node.value, float) else sp.Integer(node.value)
        if isinstance(node, ast.Name):
            if node.id in self.param_syms:
                return self.param_syms[node.id]
            if node.id in self.coord_syms:
                return self.coord_syms[node.id]
            if node.id in self.fields:
                return self.field_symbol(node)[2]
            if node.id == "pi":
                return sp.pi
            if node.id == "e":
                return sp.E
            raise DimensionError(f"unknown symbol {node.id!r}")
        if isinstance(node, ast.Subscript):
            return self.field_symbol(node)[2]
        if isinstance(node, ast.UnaryOp):
            v = self.conv(node.operand)
            return -v if isinstance(node.op, ast.USub) else v
        if isinstance(node, ast.BinOp):
            a, b = self.conv(node.left), self.conv(node.right)
            op = node.op
            return a + b if isinstance(op, ast.Add) else a - b if isinstance(op, ast.Sub) else a * b if isinstance(op, ast.Mult) \
                else a / b if isinstance(op, ast.Div) else a ** b
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            name = node.func.id
            if name == "D":
                fname, suffix, _ = self.field_symbol(node.args[0])
                return self.deriv_symbol(fname, suffix, [a.id for a in node.args[1:]])
            if name == "Lap":
                fname, suffix, _ = self.field_symbol(node.args[0])
                return sum((self.deriv_symbol(fname, suffix, [c, c]) for c in self.spatial), sp.Integer(0))
            if name in _FUNCS:
                return _FUNCS[name](*[self.conv(a) for a in node.args])
        raise DimensionError(f"cannot nondimensionalise expression `{ast.unparse(node)}`")


def _si(value: Any) -> float:
    return float(value.si) if isinstance(value, Quantity) else float(value)


def _spread(coeffs: Sequence[float]) -> float:
    vals = [abs(c) for c in coeffs if c and math.isfinite(c)]
    return max(vals) / min(vals) if vals else 1.0


def _latex_name(field: str, suffix: str) -> str:
    return f"{field}_{{{suffix}}}" if suffix else field


def _deriv_latex(field: str, suffix: str, coords: Tuple[str, ...]) -> str:
    n = len(coords)
    counts: Dict[str, int] = {}
    for c in coords:
        counts[c] = counts.get(c, 0) + 1
    den = " ".join(r"\partial " + c + (f"^{{{k}}}" if k > 1 else "") for c, k in counts.items())
    num = r"\partial" + (f"^{{{n}}}" if n > 1 else "") + " " + _latex_name(field, suffix)
    return r"\frac{" + num + "}{" + den + "}"


def nondimensionalise(
    equations: "str | Sequence[str]",
    *,
    fields: Mapping[str, Quantity],
    coordinates: Mapping[str, Quantity],
    parameters: Optional[Mapping[str, Any]] = None,
    time_coordinate: Optional[str] = "t",
    time_scale: Any = "auto",
    field_shapes: Optional[Mapping[str, Sequence[int]]] = None,
) -> NondimResult:
    """Rescale LaTeX PDE(s) to dimensionless form and report the dimensionless groups.

    ``fields[name]`` is the characteristic **amplitude** of each field, ``coordinates[name]`` the characteristic
    **extent** of each coordinate (a domain length, or for time the simulated duration), ``parameters[name]`` the
    physical value (:class:`Quantity`, or a bare number for dimensionless parameters).

    Spatial scales are used as given.  The time scale ``T`` is chosen by dominant balance (``time_scale="auto"``):
    the highest-order time-derivative term is balanced against the largest non-time term, so the rescaled
    equation has ``O(1)`` coefficients on the time scale on which the physics acts (for ``u_t = alpha u_xx`` that is
    ``T = L^2 / alpha``); ``"domain"`` uses the supplied time extent; a :class:`Quantity` sets it explicitly.
    With several equations the shortest of their balance times is used.

    The equation set is first dimension-checked (:class:`DimensionError` on any mismatch).
    """
    from physresearch.core.latex_pde import _parse_equations

    params = dict(parameters or {})
    fields_t, coords_t = tuple(fields), tuple(coordinates)
    spatial = [c for c in coords_t if c != time_coordinate]
    t_name = time_coordinate if time_coordinate in coords_t else None

    # 1. dimension check (verifies units; raises on mismatch).
    def _dim(v: Any) -> Dimension:
        return as_dimension(v)

    dim_report = check_equation_dimensions(
        equations, fields=fields_t, coordinates=coords_t,
        field_units={k: _dim(v) for k, v in fields.items()}, coordinate_units={k: _dim(v) for k, v in coordinates.items()},
        parameters={k: _dim(v) for k, v in params.items()}, field_shapes=field_shapes, time_coordinate=time_coordinate,
        spatial_coordinates=spatial,
    )

    parsed = _parse_equations(equations, fields_t, coords_t, {k: 1.0 for k in params}, field_shapes, (), {})
    conv = _Converter(fields_t, coords_t, tuple(params), spatial)
    physical = [conv.conv(p.lhs.body) - conv.conv(p.rhs.body) for p in parsed]

    # scale symbols
    S_field = {f: sp.Symbol(f"U_{f}", positive=True) for f in fields_t}
    S_coord = {c: sp.Symbol(f"T_{c}" if c == t_name else f"L_{c}", positive=True) for c in coords_t}
    hat: Dict[sp.Symbol, sp.Symbol] = {}

    def hat_of(sym: sp.Symbol) -> sp.Symbol:
        return hat.setdefault(sym, sp.Symbol(sym.name + "^"))

    repl: Dict[sp.Symbol, sp.Expr] = {}
    for sym, (f, suf) in conv.field_syms.items():
        repl[sym] = S_field[f] * hat_of(sym)
    for c, sym in conv.coord_syms.items():
        repl[sym] = S_coord[c] * hat_of(sym)
    for sym, (f, suf, cs) in conv.deriv_syms.items():
        denom = sp.Integer(1)
        for c in cs:
            denom *= S_coord[c]
        repl[sym] = S_field[f] / denom * hat_of(sym)

    values: Dict[sp.Symbol, float] = {conv.param_syms[k]: _si(v) for k, v in params.items()}
    for f, amp in fields.items():
        values[S_field[f]] = _si(amp)
    for c, ext in coordinates.items():
        values[S_coord[c]] = _si(ext)
    time_extent_si = _si(coordinates[t_name]) if t_name else None

    hats = list(hat.values())

    def split_terms(expr: sp.Expr, extra_hats: Sequence[sp.Symbol]) -> Dict[sp.Expr, sp.Expr]:
        """Group ``expr`` into {hat-monomial: coefficient}."""
        out: Dict[sp.Expr, sp.Expr] = {}
        for term in sp.Add.make_args(sp.expand_mul(expr)):
            coeff, rest = term.as_independent(*extra_hats, as_Add=False)
            out[rest] = out.get(rest, sp.Integer(0)) + coeff
        return out

    scaled = [split_terms(e.xreplace(repl), hats) for e in physical]

    # 2. conditioning before: the same equation in the raw SI symbols.
    phys_syms = list(conv.field_syms) + list(conv.coord_syms.values()) + list(conv.deriv_syms)
    before = []
    for e in physical:
        coeffs = []
        for rest, coeff in split_terms(e, phys_syms).items():
            try:
                coeffs.append(float(coeff.subs(values)))
            except (TypeError, ValueError):
                pass
        before.append(_spread(coeffs))

    # 3. time scale
    S_t = S_coord[t_name] if t_name else None
    if t_name and isinstance(time_scale, Quantity):
        values[S_t] = _si(time_scale)
    elif t_name and time_scale == "domain":
        pass
    elif t_name and time_scale == "auto":
        known = {k: v for k, v in values.items() if k != S_t}
        candidates = []
        for terms in scaled:
            time_terms, other = [], []
            for rest, coeff in terms.items():
                powers = coeff.as_powers_dict()
                n = -float(powers.get(S_t, 0))
                try:
                    c0 = abs(float(coeff.subs(known).subs(S_t, 1)))
                except (TypeError, ValueError):
                    continue
                (time_terms if n >= 1 else other).append((n, c0))
            if time_terms and other and max(c for _, c in other) > 0:
                n, c_t = max(time_terms, key=lambda x: (x[0], x[1]))
                if c_t > 0:
                    candidates.append((c_t / max(c for _, c in other)) ** (1.0 / n))
        if candidates:
            values[S_t] = min(candidates)
        else:
            values[S_t] = time_extent_si if time_extent_si else 1.0
    elif t_name:
        raise ValueError("time_scale must be 'auto', 'domain' or a Quantity")

    # 4. normalise each equation and emit groups
    scales_out: Dict[str, Quantity] = {}
    for f, amp in fields.items():
        scales_out[f] = Quantity(float(amp.si), as_unit(amp.dimension))
    for c, ext in coordinates.items():
        if c == t_name:
            scales_out[c] = Quantity(values[S_t], as_unit(ext.dimension))
        else:
            scales_out[c] = Quantity(float(ext.si), as_unit(ext.dimension))

    def hat_latex(sym: sp.Symbol) -> str:
        base = next(s for s, h in hat.items() if h == sym)
        if base in conv.deriv_syms:
            f, suf, cs = conv.deriv_syms[base]
            return _deriv_latex(f, suf, cs)
        if base in conv.field_syms:
            f, suf = conv.field_syms[base]
            return _latex_name(f, suf)
        return base.name

    def rest_to_str(rest: sp.Expr) -> str:
        num_rest = rest.subs(values)
        placeholders, back = {}, {}
        for i, h in enumerate([s for s in num_rest.free_symbols if s in hat.values()]):
            ph = sp.Symbol(f"HAT{i}x")
            placeholders[h] = ph
            back[f"HAT{i}x"] = hat_latex(h)
        text = sp.sstr(num_rest.xreplace(placeholders))
        text = re.sub(r"(\d+(?:\.\d+)?)e([-+]?\d+)", r"(\1*10**(\2))", text)
        for k in sorted(back, key=len, reverse=True):
            text = text.replace(k, back[k])
        return text

    eq_strings: List[str] = []
    groups: List[NondimGroup] = []
    out_params: Dict[str, float] = {}
    after: List[float] = []
    count = 0
    for terms, source in zip(scaled, (p.source for p in parsed)):
        items = []
        for rest, coeff in terms.items():
            try:
                c_val = float(coeff.subs(values))
            except (TypeError, ValueError):
                raise DimensionError(f"could not evaluate a coefficient numerically: {coeff}")
            items.append((rest, coeff, c_val))
        items = [it for it in items if it[2] != 0.0]
        if not items:
            continue

        def time_order(coeff: sp.Expr) -> float:
            return -float(coeff.as_powers_dict().get(S_t, 0)) if S_t is not None else 0.0
        ref_i = max(range(len(items)), key=lambda i: (time_order(items[i][1]) >= 1, time_order(items[i][1]), abs(items[i][2])))
        ref_rest, ref_coeff, ref_val = items[ref_i]
        after.append(_spread([it[2] / ref_val for it in items]))
        pieces = [rest_to_str(ref_rest)]
        for i, (rest, coeff, c_val) in enumerate(items):
            if i == ref_i:
                continue
            ratio = c_val / ref_val
            count += 1
            gname = f"G{count}"
            expr = sp.simplify(coeff / ref_coeff)
            if ratio < 0:
                expr = sp.simplify(-expr)
            groups.append(NondimGroup(gname, str(expr), abs(ratio), rest_to_str(rest)))
            out_params[gname] = abs(ratio)
            pieces.append(f"{'+' if ratio > 0 else '-'} {gname} {rest_to_str(rest)}")
        eq_strings.append(" ".join(pieces) + " = 0")

    time_ext_hat = (time_extent_si / values[S_t]) if (t_name and time_extent_si) else None
    return NondimResult(
        scales=scales_out, equations=eq_strings, parameters=out_params, groups=groups, time_extent=time_ext_hat,
        conditioning_before=max(before) if before else 1.0, conditioning_after=max(after) if after else 1.0,
        dimension_report=dim_report, coordinates=coords_t, fields=fields_t,
    )