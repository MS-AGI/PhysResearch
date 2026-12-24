"""Dimensional analysis of LaTeX PDE equations.

Every symbol's dimension is an *exponent vector* over the seven SI base dimensions.  A symbol whose dimension
is not supplied becomes an unknown vector; every additive consistency condition (``a + b``, ``lhs = rhs``,
"argument of ``sin`` is dimensionless", ``Lap`` needs equal spatial scales) is a linear equation in those
unknowns, solved exactly over the rationals.  So one engine both **verifies** a fully-specified equation
(``u_t + k u_x`` with ``k`` in ``kg`` fails) and **infers** what an unspecified parameter must be
(``u_t + k u_x = 0`` forces ``[k] = velocity``).

The parser is the one used by :func:`physresearch.build_latex_residual`, so every equation that compiles can be checked.
"""
from __future__ import annotations

import ast
import re
from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import sympy as sp

from .dimensions import DIMENSIONLESS, Dimension, DimensionError
from .registry import as_dimension

__all__ = [
    "check_equation_dimensions", "DimensionReport", "EquationDimensions", "TermInfo",
]

_ZERO: Tuple[Fraction, ...] = tuple(Fraction(0) for _ in range(7))
_DIMLESS_FUNCS = {"sin", "cos", "tan", "tanh", "exp", "log"}


class _Form:
    """``const + sum_i coef_i * x_i`` where each ``x_i`` is an unknown dimension vector."""

    __slots__ = ("const", "unk")

    def __init__(self, const: Sequence[Fraction] = _ZERO, unk: Optional[Dict[str, Fraction]] = None) -> None:
        self.const = tuple(const)
        self.unk = {k: v for k, v in (unk or {}).items() if v != 0}

    def __add__(self, o: "_Form") -> "_Form":
        unk = dict(self.unk)
        for k, v in o.unk.items():
            unk[k] = unk.get(k, Fraction(0)) + v
        return _Form([a + b for a, b in zip(self.const, o.const)], unk)

    def __sub__(self, o: "_Form") -> "_Form":
        return self + o.scaled(Fraction(-1))

    def scaled(self, k: Fraction) -> "_Form":
        return _Form([a * k for a in self.const], {n: v * k for n, v in self.unk.items()})

    @property
    def known(self) -> bool:
        return not self.unk

    @property
    def is_zero(self) -> bool:
        return self.known and all(c == 0 for c in self.const)


def _known(dim: Dimension) -> _Form:
    return _Form(dim.exp)


@dataclass
class TermInfo:
    """One additive term of an equation and its (inferred) dimension (``None`` if undetermined)."""

    text: str
    dimension: Optional[Dimension]


@dataclass
class EquationDimensions:
    source: str
    terms: List[TermInfo]
    dimension: Optional[Dimension]  # common dimension of every term == dimension of the residual


@dataclass
class DimensionReport:
    equations: List[EquationDimensions] = field(default_factory=list)
    inferred: Dict[str, Dimension] = field(default_factory=dict)
    undetermined: List[str] = field(default_factory=list)
    consistent: bool = True
    message: str = ""

    def __str__(self) -> str:
        if not self.consistent:
            return f"DimensionReport: INCONSISTENT — {self.message}"
        out = ["DimensionReport: consistent"]
        for eq in self.equations:
            d = eq.dimension
            out.append(f"  {eq.source}\n    every term has dimension "
                       f"{'?' if d is None else (d.si_unit_string() if not d.is_dimensionless else 'dimensionless')}")
        for k, d in self.inferred.items():
            out.append(f"  inferred [{k}] = {d.si_unit_string() if not d.is_dimensionless else 'dimensionless'}")
        if self.undetermined:
            out.append("  undetermined (only fixed up to a free scale): " + ", ".join(self.undetermined))
        return "\n".join(out)


def _pretty(node: ast.AST) -> str:
    """Render an expression with derivative notation instead of the internal D()/Lap() calls."""
    text = ast.unparse(node)

    def d_repl(m: "re.Match[str]") -> str:
        parts = [p.strip() for p in m.group(1).split(",")]
        f, coords = parts[0], parts[1:]
        n = len(coords)
        counts = Counter(coords)
        den = "".join(f"∂{c}" + (f"^{k}" if k > 1 else "") for c, k in counts.items())
        return f"∂{'^%d' % n if n > 1 else ''}{f}/{den}"

    text = re.sub(r"D\(([^()]*)\)", d_repl, text)
    return re.sub(r"Lap\(([^()]*)\)", r"∇²\1", text)


def _frac(x: Any) -> Optional[Fraction]:
    try:
        f = Fraction(x).limit_denominator(1000)
    except (TypeError, ValueError, OverflowError):
        return None
    return f if abs(float(f) - float(x)) < 1e-9 else None


def _numeric(node: ast.AST, ns: Mapping[str, Any]) -> Optional[float]:
    """Value of a purely numeric constant expression, else ``None``."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id in ("pi", "e") and node.id not in ns:
        import math
        return math.pi if node.id == "pi" else math.e
    if isinstance(node, ast.UnaryOp):
        v = _numeric(node.operand, ns)
        return None if v is None else (-v if isinstance(node.op, ast.USub) else v)
    if isinstance(node, ast.BinOp):
        a, b = _numeric(node.left, ns), _numeric(node.right, ns)
        if a is None or b is None:
            return None
        try:
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                return a * b
            if isinstance(node.op, ast.Div):
                return a / b
            if isinstance(node.op, ast.Pow):
                return float(a ** b)
        except (ZeroDivisionError, OverflowError, ValueError):
            return None
    return None


class _Walker:
    def __init__(self, forms: Dict[str, _Form], fields: Sequence[str], coords: Sequence[str],
                 spatial: Sequence[str], operators: Mapping[str, Callable]) -> None:
        self.forms, self.fields, self.coords, self.spatial = forms, set(fields), set(coords), list(spatial)
        self.operators = dict(operators)
        self.constraints: List[Tuple[_Form, str, Optional[_Form], Optional[_Form]]] = []  # (form == 0, what, lhs, rhs)

    def require_equal(self, a: _Form, b: _Form, what: str) -> None:
        self.constraints.append((a - b, what, a, b))

    def require_zero(self, a: _Form, what: str) -> None:
        self.constraints.append((a, what, a, None))

    def terms_of(self, node: ast.AST) -> List[ast.AST]:
        """Top-level additive terms (sign irrelevant for dimensions)."""
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
            return self.terms_of(node.left) + self.terms_of(node.right)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            return self.terms_of(node.operand)
        return [node]

    def field_form(self, node: ast.AST) -> _Form:
        if isinstance(node, ast.Subscript):
            node = node.value
        if not isinstance(node, ast.Name) or node.id not in self.fields:
            raise DimensionError(f"derivative operand must be a declared field, got {ast.unparse(node)!r}")
        return self.forms[node.id]

    def visit(self, node: ast.AST) -> _Form:
        if isinstance(node, ast.Expression):
            return self.visit(node.body)
        if isinstance(node, ast.Constant):
            return _Form()
        if isinstance(node, ast.Name):
            if node.id in self.forms:
                return self.forms[node.id]
            if node.id in ("pi", "e"):
                return _Form()
            raise DimensionError(f"symbol {node.id!r} has no declared dimension")
        if isinstance(node, ast.Subscript):
            return self.field_form(node)
        if isinstance(node, ast.UnaryOp):
            return self.visit(node.operand)
        if isinstance(node, ast.BinOp):
            op = node.op
            if isinstance(op, (ast.Add, ast.Sub)):
                # A literal zero has every dimension, so it never constrains the other operand.
                if _numeric(node.left, {}) == 0.0:
                    return self.visit(node.right)
                if _numeric(node.right, {}) == 0.0:
                    return self.visit(node.left)
            if isinstance(op, (ast.Add, ast.Sub, ast.Mod)):
                a, b = self.visit(node.left), self.visit(node.right)
                sym = "+" if isinstance(op, ast.Add) else "-" if isinstance(op, ast.Sub) else "%"
                self.require_equal(a, b, f"operands of '{sym}' in `{_pretty(node)}`")
                return a
            a, b = self.visit(node.left), self.visit(node.right)
            if isinstance(op, ast.Mult):
                return a + b
            if isinstance(op, ast.Div):
                return a - b
            if isinstance(op, ast.Pow):
                value = _numeric(node.right, {})
                if value is not None:
                    f = _frac(value)
                    if f is None:
                        if a.is_zero:
                            return _Form()
                        raise DimensionError(f"exponent {value} in `{_pretty(node)}` is not a simple rational number")
                    return a.scaled(f)
                self.require_zero(a, f"base of a non-constant power in `{_pretty(node)}`")
                self.require_zero(b, f"exponent in `{_pretty(node)}`")
                return _Form()
            raise DimensionError(f"unsupported operator in `{_pretty(node)}`")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            name = node.func.id
            if name == "D":
                f = self.field_form(node.args[0])
                out = f
                for c in node.args[1:]:
                    if not isinstance(c, ast.Name) or c.id not in self.coords:
                        raise DimensionError(f"D() differentiates with respect to declared coordinates, got {ast.unparse(c)!r}")
                    out = out - self.forms[c.id]
                return out
            if name == "Lap":
                if not self.spatial:
                    raise DimensionError("Laplacian used but no spatial coordinate is declared")
                f = self.field_form(node.args[0])
                base = self.forms[self.spatial[0]]
                for other in self.spatial[1:]:
                    self.require_equal(self.forms[other], base,
                                       f"spatial coordinates '{self.spatial[0]}' and '{other}' in `{_pretty(node)}` "
                                       "(a Laplacian needs equal length scales)")
                return f - base.scaled(Fraction(2))
            args = [self.visit(a) for a in node.args]
            if name in _DIMLESS_FUNCS:
                self.require_zero(args[0], f"argument of {name}() in `{_pretty(node)}`")
                return _Form()
            if name == "sqrt":
                return args[0].scaled(Fraction(1, 2))
            if name == "abs":
                return args[0]
            if name in self.operators:
                if not all(a.known for a in args):
                    raise DimensionError(f"custom operator {name!r} was given arguments of undetermined dimension")
                dims = [Dimension.from_vector(a.const) for a in args]
                return _known(as_dimension(self.operators[name](*dims)))
            raise DimensionError(f"function or operator {name!r} has no dimensional rule; pass "
                                 f"operator_dimensions={{'{name}': callable}} (callable maps argument dimensions to the result dimension)")
        raise DimensionError(f"unsupported expression `{ast.unparse(node)}` for dimensional analysis")


def _rat(f: Fraction) -> sp.Rational:
    return sp.Rational(f.numerator, f.denominator)


def _solve(constraints: Sequence[Tuple[Any, ...]], unknowns: Sequence[str]):
    """Solve all constraints.  Returns (solution, None) or (None, index of the first contradicting constraint)."""
    k = len(unknowns)
    idx = {n: i for i, n in enumerate(unknowns)}

    def rows(upto: int):
        out = []
        for form, *_ in constraints[:upto]:
            coef = [_rat(Fraction(0))] * k
            for n, v in form.unk.items():
                coef[idx[n]] = _rat(v)
            out.append(coef + [_rat(-c) for c in form.const])
        return out

    def rref(upto: int):
        rr = rows(upto)
        if not rr:
            return sp.zeros(0, k + 7), []
        return sp.Matrix(rr).rref()

    def inconsistent(upto: int) -> bool:
        R, piv = rref(upto)
        if k == 0:
            return any(any(c != 0 for c in item[0].const) for item in constraints[:upto])
        return any(p >= k for p in piv)

    if inconsistent(len(constraints)):
        for i in range(1, len(constraints) + 1):
            if inconsistent(i):
                return None, i - 1
    R, piv = rref(len(constraints))
    sol: Dict[str, Optional[Tuple[Fraction, ...]]] = {n: None for n in unknowns}
    for r, p in enumerate(piv):
        if p >= k:
            continue
        others = [j for j in range(k) if j != p and R[r, j] != 0]
        if not others:
            sol[unknowns[p]] = tuple(Fraction(int(R[r, k + j].p), int(R[r, k + j].q)) for j in range(7))
    return sol, None


def _evaluate(form: _Form, sol: Mapping[str, Optional[Tuple[Fraction, ...]]]) -> Optional[Dimension]:
    vec = list(form.const)
    for n, c in form.unk.items():
        s = sol.get(n)
        if s is None:
            return None
        vec = [a + c * b for a, b in zip(vec, s)]
    return Dimension.from_vector(vec)


def _fmt_dim(d: Optional[Dimension]) -> str:
    if d is None:
        return "?"
    return "dimensionless" if d.is_dimensionless else f"{d.si_unit_string()}  [{d}]"


def _spec_form(spec: Any) -> Optional[_Form]:
    return None if spec is None else _known(as_dimension(spec))


def check_equation_dimensions(
    equations: "str | Sequence[str]",
    *,
    fields: Sequence[str] = ("u",),
    coordinates: Sequence[str] = ("x", "t"),
    field_units: Optional[Mapping[str, Any]] = None,
    coordinate_units: Optional[Mapping[str, Any]] = None,
    parameters: Optional[Mapping[str, Any]] = None,
    field_shapes: Optional[Mapping[str, Sequence[int]]] = None,
    operator_dimensions: Optional[Mapping[str, Callable[..., Any]]] = None,
    time_coordinate: Optional[str] = "t",
    spatial_coordinates: Optional[Sequence[str]] = None,
    raise_on_error: bool = True,
) -> DimensionReport:
    """Verify (and infer) the dimensions of LaTeX PDE equations.

    ``field_units`` / ``coordinate_units`` / ``parameters`` map a symbol to a unit string (``"m/s"``), a named
    dimension (``"velocity"``), a :class:`Quantity`, :class:`Unit` or :class:`Dimension`; a plain number means
    *dimensionless*; ``None`` (or omission, for parameters listed with ``None``) means *unknown — infer it*.
    Every symbol used in the equations must appear in one of the three groups.

    Raises :class:`DimensionError` on an inconsistent equation (unless ``raise_on_error=False``); the returned
    :class:`DimensionReport` lists the dimension of every term, the inferred dimension of every unknown symbol
    and any symbol that is only determined up to a free scale.

    >>> check_equation_dimensions("u_t + k u_x = 0", fields=["u"], coordinates=["x", "t"],
    ...     field_units={"u": "K"}, coordinate_units={"x": "m", "t": "s"}, parameters={"k": None}).inferred["k"]
    Dimension(L T^-1)
    """
    from physresearch.core.latex_pde import _parse_equations  # local import: avoids a circular import at package load

    fields_t = (fields,) if isinstance(fields, str) else tuple(fields)
    coords_t = (coordinates,) if isinstance(coordinates, str) else tuple(coordinates)
    params = dict(parameters or {})
    field_units, coordinate_units = dict(field_units or {}), dict(coordinate_units or {})
    operator_dimensions = dict(operator_dimensions or {})

    forms: Dict[str, _Form] = {}
    unknown_names: List[str] = []
    for group, names, specs in (("field", fields_t, field_units), ("coordinate", coords_t, coordinate_units),
                                ("parameter", tuple(params), params)):
        for n in names:
            f = _spec_form(specs.get(n)) if n in specs else None
            if f is None:
                f = _Form(_ZERO, {n: Fraction(1)})
                unknown_names.append(n)
            forms[n] = f
    extra = (set(field_units) - set(fields_t)) | (set(coordinate_units) - set(coords_t))
    if extra:
        raise ValueError(f"units given for undeclared symbols: {sorted(extra)}")

    parsed = _parse_equations(
        equations, fields_t, coords_t, {k: 1.0 for k in params}, field_shapes,
        tuple(operator_dimensions), {k: 0 for k in operator_dimensions},
    )

    if spatial_coordinates is None:
        spatial = [c for c in coords_t if c != time_coordinate]
    else:
        spatial = list(spatial_coordinates)
    walker = _Walker(forms, fields_t, coords_t, spatial, operator_dimensions)

    layout: List[Tuple[str, List[Tuple[str, _Form]]]] = []
    failure: Optional[str] = None
    try:
        for eq in parsed:
            terms = walker.terms_of(eq.lhs.body) + walker.terms_of(eq.rhs.body)
            nonzero = [t for t in terms if _numeric(t, {}) != 0.0]
            terms = nonzero or terms[:1]
            term_forms = [(_pretty(t), walker.visit(t)) for t in terms]
            first_text, first_form = term_forms[0]
            for text, tf in term_forms[1:]:
                walker.require_equal(first_form, tf, f"terms `{first_text}` and `{text}` of `{eq.source.strip()}`")
            layout.append((eq.source.strip(), term_forms))
    except DimensionError as exc:
        failure = str(exc)

    report = DimensionReport()
    if failure is None:
        sol, bad = _solve(walker.constraints, unknown_names)
        if sol is None:
            form, what, a, b = walker.constraints[bad]
            if a is not None and b is not None and a.known and b.known:
                da, db = Dimension.from_vector(a.const), Dimension.from_vector(b.const)
                failure = f"dimensional mismatch in {what}:\n    {_fmt_dim(da)}\n  vs\n    {_fmt_dim(db)}"
            elif a is not None and b is None and a.known:
                failure = f"dimensional mismatch in {what}: it has dimension {_fmt_dim(Dimension.from_vector(a.const))} but must be dimensionless"
            else:
                failure = (f"dimensional mismatch in {what}: no choice of the unknown dimensions "
                           "(together with the constraints above it) makes it consistent")
    if failure is not None:
        report.consistent = False
        report.message = failure
        if raise_on_error:
            raise DimensionError(failure)
        return report

    for source, term_forms in layout:
        infos = [TermInfo(t, _evaluate(f, sol)) for t, f in term_forms]
        report.equations.append(EquationDimensions(source, infos, infos[0].dimension))
    for n in unknown_names:
        if sol[n] is not None:
            report.inferred[n] = Dimension.from_vector(sol[n])
        else:
            report.undetermined.append(n)
    return report
