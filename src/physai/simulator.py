"""
physai/simulator.py

Built-in simulator: evaluate, solve and plot *any* equation, not only
differential ones. Write an equation as LaTeX or plain text; PhysAI works out
what kind it is and simulates it.

    from physai import simulate, Simulator

    simulate(r"y = \\sin(x) e^{-x/5}", domain=(0, 20)).plot()          # explicit
    simulate("x^2 + y^2 = 4").plot()                                   # implicit curve
    simulate(r"(\\cos t, \\sin 2t)", domain=(0, 6.3)).plot()            # parametric
    simulate(r"r = 1 + \\cos\\theta").plot()                            # polar
    simulate("x^3 - x - 1 = 0").plot()                                 # roots
    simulate("y'' + 0.2 y' + y = 0", initial={"y": [1, 0]}).plot()     # ODE, any order
    simulate(r"x_{n+1} = r x_n (1 - x_n)", params={"r": 3.7},
             initial={"x": 0.2}).plot()                                # iterated map

Recognised equation kinds (``SimulationResult.kind``):

    function    y = f(x)  or just  f(x)
    surface     z = f(x, y)                       (heat map, or view="surface")
    parametric  (x(t), y(t))  or  (x(t), y(t), z(t))
    polar       r = f(theta)
    implicit    F(x, y) = G(x, y)                 (contour at F - G = 0)
    roots       F(x) = G(x)                       (zeros of F - G are located)
    ode         dy/dt = ..., y'' = ..., \\dot{y} = ...   (systems; any order)
    map         x_{n+1} = f(x_n, x_{n-1}, ...)    (recurrences, systems)

Symbols that are not the independent variables are *parameters* and must be
given in ``params``. ``pi`` and ``e`` are constants unless overridden.

Parsing reuses the LaTeX front end of ``physai.core.latex_pde`` (macro
translation and the safe-AST check). Expressions are interpreted with numpy
over that validated AST; user text is never passed to ``eval``.

Everything here is numpy/scipy/matplotlib only; no deep-learning backend is
needed to simulate or plot.
"""
from __future__ import annotations

import ast
import math
import re
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from physai.core.latex_pde import _latex_to_python, _validate_ast

__all__ = ["Simulator", "SimulationResult", "simulate", "animate_parameter"]

Number = Union[int, float]
Domain = Union[Tuple[Number, Number], Mapping[str, Tuple[Number, Number]], None]

# ---------------------------------------------------------------------------
# Notation: constants, functions, and the pre-pass for what latex_pde omits
# ---------------------------------------------------------------------------

_FUNCS = {
    "sin": np.sin, "cos": np.cos, "tan": np.tan, "tanh": np.tanh,
    "sinh": np.sinh, "cosh": np.cosh,
    "arcsin": np.arcsin, "arccos": np.arccos, "arctan": np.arctan,
    "exp": np.exp, "log": np.log, "sqrt": np.sqrt, "abs": np.abs,
    "sign": np.sign, "floor": np.floor, "ceil": np.ceil,
}
# Names latex_pde's own function whitelist lacks; allowed through custom_operators.
_EXTRA_FUNCS = ("sinh", "cosh", "arcsin", "arccos", "arctan", "sign", "floor", "ceil")
_CONSTANTS = {"pi": math.pi, "e": math.e}

_GREEK_LOWER = (
    "alpha beta gamma delta epsilon zeta eta theta iota kappa mu nu xi rho "
    "sigma tau upsilon phi chi psi omega"
).split()
_GREEK_UPPER = "Gamma Delta Theta Lambda Xi Sigma Phi Psi Omega".split()
# \lambda must not become the Python keyword "lambda".
_GREEK_ALIAS = {
    "lambda": "lam", "varphi": "phi", "varepsilon": "epsilon",
    "vartheta": "theta", "varrho": "rho", "varsigma": "sigma",
}
_GREEK_RE = re.compile(
    r"\\(" + "|".join(sorted(_GREEK_LOWER + _GREEK_UPPER + list(_GREEK_ALIAS), key=len, reverse=True))
    + r")(?![A-Za-z])"
)
_FUNC_MACROS = ("sinh", "cosh", "tanh", "arcsin", "arccos", "arctan", "sin", "cos", "tan", "exp", "log", "ln")
_FUNC_MACRO_RE = re.compile(r"\\(" + "|".join(_FUNC_MACROS) + r")(?![A-Za-z])")
_FUNC_NAMES = "|".join(sorted(["sinh", "cosh", "tanh", "arcsin", "arccos", "arctan", "sin", "cos", "tan", "exp", "log", "sqrt", "abs"], key=len, reverse=True))
_ATOM = r"(?:\\pi|[A-Za-z][A-Za-z0-9_]*)"
_FUNC_ARG_RE = re.compile(
    rf"\b({_FUNC_NAMES})\s+((?:\d+\.?\d*\s*{_ATOM}?|{_ATOM})(?:\s*\^\s*(?:\{{[^{{}}]*\}}|\d+|[A-Za-z]))?)"
)
_FUNC_PAREN_RE = re.compile(rf"\b({_FUNC_NAMES})\s+\(")
_SCI_RE = re.compile(r"(?<![A-Za-z0-9_.])(\d+\.?\d*|\.\d+)[eE]([+-]?\d+)(?![A-Za-z0-9_.])")

_NAME = r"[A-Za-z][A-Za-z0-9_]*"
_FRAC_D_RE = re.compile(
    r"\\[dt]?frac\s*\{\s*d\s*(?:\^\s*\{?\s*(\d+)\s*\}?)?\s*(" + _NAME + r")\s*\}\s*"
    r"\{\s*d\s*(" + _NAME + r")\s*(?:\^\s*\{?\s*(\d+)\s*\}?)?\s*\}"
)
_DOT_RE = re.compile(r"\\(dot|ddot)\s*\{\s*(" + _NAME + r")\s*\}")
_PRIME_RE = re.compile(r"\b([A-Za-z][A-Za-z0-9]*)('{1,4})")
_LEIBNIZ_RE = re.compile(
    r"\bd(?:\^?(\d))?([A-Za-z])/d([A-Za-z])(?:\^?(\d))?(?![A-Za-z0-9_])"
)
_MAP_BRACED_RE = re.compile(r"\b([A-Za-z][A-Za-z0-9]*)_\{\s*n\s*(?:([+-])\s*(\d+))?\s*\}")
_MAP_PLAIN_RE = re.compile(r"\b([A-Za-z][A-Za-z0-9]*)_n(?![A-Za-z0-9_])")

_DERIV_NAME_RE = re.compile(r"^(?P<v>[A-Za-z][A-Za-z0-9]*)__d(?P<k>\d+)$")
_MAP_NAME_RE = re.compile(r"^(?P<v>[A-Za-z][A-Za-z0-9]*)__(?:(?P<c>c)|p(?P<p>\d+)|m(?P<m>\d+))$")


def _deriv_name(var: str, order: int) -> str:
    return var if order == 0 else f"{var}__d{order}"


def _map_offset(name: str) -> Optional[Tuple[str, int]]:
    m = _MAP_NAME_RE.match(name)
    if not m:
        return None
    if m.group("c"):
        return m.group("v"), 0
    if m.group("p"):
        return m.group("v"), int(m.group("p"))
    return m.group("v"), -int(m.group("m"))


def _prepare(source: str) -> Tuple[str, Optional[str]]:
    """Rewrite simulator-specific notation; return (text, independent variable
    named by a d/dt fraction, if any)."""
    text = source.strip()
    text = re.sub(r"^\$+|\$+$", "", text).strip()
    text = re.sub(r"\\begin\{(?:equation\*?|aligned|split)\}|\\end\{(?:equation\*?|aligned|split)\}", "", text)
    text = text.replace(r"\[", "").replace(r"\]", "")
    text = text.replace(r"\left", "").replace(r"\right", "")
    for spacing in (r"\,", r"\;", r"\:", r"\!", r"\quad", r"\qquad", r"\ "):
        text = text.replace(spacing, " ")
    text = _SCI_RE.sub(lambda m: repr(float(m.group(0))), text)
    def greek(m: "re.Match[str]") -> str:
        name = _GREEK_ALIAS.get(m.group(1), m.group(1))
        # No trailing space before a subscript/prime, so theta_{n+1} and theta' still match.
        tight = m.string[m.end():m.end() + 1] in ("_", "'", "^")
        return f" {name}" if tight else f" {name} "

    text = _GREEK_RE.sub(greek, text)
    text = _FUNC_MACRO_RE.sub(lambda m: f" {'log' if m.group(1) == 'ln' else m.group(1)} ", text)

    indep: List[str] = []

    def frac(m: "re.Match[str]") -> str:
        k_num, var, wrt, k_den = m.group(1), m.group(2), m.group(3), m.group(4)
        order = int(k_num or 1)
        if int(k_den or 1) != order:
            raise ValueError(f"Mismatched derivative order in {m.group(0)!r}.")
        indep.append(wrt)
        return f" {_deriv_name(var, order)} "

    text = _FRAC_D_RE.sub(frac, text)
    text = _DOT_RE.sub(lambda m: f" {_deriv_name(m.group(2), 1 if m.group(1) == 'dot' else 2)} ", text)

    def leibniz(m: "re.Match[str]") -> str:
        k_num, var, wrt, k_den = m.group(1), m.group(2), m.group(3), m.group(4)
        order = int(k_num or 1)
        if int(k_den or 1) != order:
            raise ValueError(f"Mismatched derivative order in {m.group(0)!r}.")
        indep.append(wrt)
        return f" {_deriv_name(var, order)} "

    text = _LEIBNIZ_RE.sub(leibniz, text)
    text = _PRIME_RE.sub(lambda m: f"{m.group(1)}__d{len(m.group(2))}", text)

    def braced(m: "re.Match[str]") -> str:
        if m.group(3) is None:
            return f"{m.group(1)}__c"
        k = int(m.group(3))
        if k == 0:
            return f"{m.group(1)}__c"
        return f"{m.group(1)}__{'p' if m.group(2) == '+' else 'm'}{k}"

    text = _MAP_BRACED_RE.sub(braced, text)
    text = _MAP_PLAIN_RE.sub(lambda m: f"{m.group(1)}__c", text)

    text = _FUNC_PAREN_RE.sub(r"\1(", text)
    text = _FUNC_ARG_RE.sub(r"\1(\2)", text)
    if len(set(indep)) > 1:
        raise ValueError(f"One independent variable per system, found {sorted(set(indep))}.")
    return text, (indep[0] if indep else None)


@dataclass
class _Eq:
    source: str
    lhs: Optional[ast.Expression]
    rhs: ast.Expression
    indep: Optional[str] = None


def _to_tree(side: str, source: str) -> ast.Expression:
    py = _latex_to_python(side, (), ())
    try:
        tree = ast.parse(py, mode="eval")
    except SyntaxError as exc:
        raise ValueError(
            f"Cannot parse {source!r}: {exc.msg} (translated to {py!r}). "
            "Write multiplication explicitly where it is ambiguous, e.g. 2*x or x*(1-x)."
        ) from None
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    try:
        _validate_ast(py, names, source, (), (), None, _EXTRA_FUNCS)
    except ValueError as exc:
        raise ValueError(str(exc).replace("PDE expression", "expression").replace("PDE syntax", "syntax")) from None
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and node.func.id not in _FUNCS:  # D, Lap, ...
            raise ValueError(f"Unsupported function {node.func.id!r} in {source!r}.")
        if isinstance(node, ast.Call) and len(node.args) != 1:
            raise ValueError(f"Function {node.func.id} takes one argument in {source!r}.")
        if isinstance(node, ast.Constant) and (isinstance(node.value, bool) or not isinstance(node.value, (int, float))):
            raise ValueError(f"Only numeric constants are allowed in {source!r}.")
    return tree


def _parse_equation(source: str) -> _Eq:
    if not isinstance(source, str) or not source.strip():
        raise ValueError("An equation must be a non-empty string.")
    text, indep = _prepare(source)
    if text.count("=") > 1:
        raise ValueError(f"An equation may contain at most one '=': {source!r}.")
    if "=" in text:
        left, right = text.split("=", 1)
        return _Eq(source, _to_tree(left, source), _to_tree(right, source), indep)
    return _Eq(source, None, _to_tree(text, source), indep)


# ---------------------------------------------------------------------------
# Evaluation (numpy interpreter over the validated AST)
# ---------------------------------------------------------------------------

_BINOPS = {
    ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply,
    ast.Div: np.true_divide, ast.Pow: np.power, ast.Mod: np.mod,
}


def _ev(node: ast.AST, env: Mapping[str, Any]) -> Any:
    if isinstance(node, ast.Constant):
        return np.float64(node.value)
    if isinstance(node, ast.Name):
        try:
            return env[node.id]
        except KeyError:
            raise ValueError(
                f"Unknown symbol {node.id!r}. Give it a value with params={{{node.id!r}: ...}}, "
                "or check the spelling."
            ) from None
    if isinstance(node, ast.BinOp):
        return _BINOPS[type(node.op)](_ev(node.left, env), _ev(node.right, env))
    if isinstance(node, ast.UnaryOp):
        value = _ev(node.operand, env)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.Call):
        return _FUNCS[node.func.id](_ev(node.args[0], env))
    if isinstance(node, ast.Tuple):
        return tuple(_ev(e, env) for e in node.elts)
    raise ValueError(f"Unsupported syntax: {type(node).__name__}.")


def _evaluate(tree: ast.Expression, env: Mapping[str, Any]) -> Any:
    with np.errstate(all="ignore"):
        return _ev(tree.body, env)


def _ordered_names(tree: ast.AST) -> List[str]:
    """Free symbols in order of first appearance (function names excluded)."""
    out: List[str] = []

    def visit(node: ast.AST) -> None:
        if isinstance(node, ast.Call):
            for arg in node.args:
                visit(arg)
            return
        if isinstance(node, ast.Name):
            if node.id not in out:
                out.append(node.id)
            return
        for child in ast.iter_child_nodes(node):
            visit(child)

    visit(tree)
    return out


def _is_pseudo(name: str) -> bool:
    return bool(_DERIV_NAME_RE.match(name) or _MAP_NAME_RE.match(name))


def _clean_params(params: Optional[Mapping[str, Number]]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for key, value in (params or {}).items():
        name = "lam" if key == "lambda" else key
        if not isinstance(name, str) or not re.fullmatch(_NAME, name):
            raise ValueError(f"Invalid parameter name {key!r}.")
        if isinstance(value, bool) or not isinstance(value, (int, float, np.number)) or not math.isfinite(float(value)):
            raise ValueError(f"Parameter {key!r} must be a finite real number.")
        out[name] = float(value)
    return out


def _range(var: str, domain: Domain, default: Tuple[float, float]) -> Tuple[float, float]:
    spec = domain.get(var) if isinstance(domain, Mapping) else domain
    if spec is None:
        return default
    lo, hi = float(spec[0]), float(spec[1])
    if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= lo:
        raise ValueError(f"domain for {var!r} must be a finite (low, high) with high > low; got {spec!r}.")
    return lo, hi


def _default_range(var: str, ndim: int = 1) -> Tuple[float, float]:
    if var in ("theta", "phi", "varphi", "psi"):
        return 0.0, 2.0 * math.pi
    if var in ("t", "s", "u", "tau") and ndim == 1:
        return 0.0, 10.0
    return (-10.0, 10.0) if ndim == 1 else (-5.0, 5.0)


def _break_discontinuities(y: np.ndarray) -> np.ndarray:
    y = np.where(np.isfinite(y) & (np.abs(y) < 1e12), y, np.nan)
    finite = np.abs(y[np.isfinite(y)])
    if finite.size < 3:
        return y
    scale = float(np.median(finite)) + 1e-12
    with np.errstate(invalid="ignore"):
        jump = (np.sign(y[:-1]) != np.sign(y[1:])) & (np.abs(np.diff(y)) > 10.0 * scale + 1.0)
    y = y.copy()
    y[1:][jump] = np.nan
    return y


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class SimulationResult:
    """Output of :func:`simulate`.

    ``kind`` is one of ``function, surface, parametric, polar, implicit,
    roots, ode, map``. ``data`` holds the numerical arrays (see below), and
    :meth:`plot` draws them. Plot methods never call ``plt.show()``.

    ``data`` keys by kind:
        function    <x name>, <y name>
        surface     <x name>, <y name>, <z name> (2-D, indexed [y, x])
        parametric  <t name>, x, y (and z)
        polar       <theta name>, r, x, y
        implicit    <x name>, <y name>, F (2-D), lines (list of (m, 2) arrays)
        roots       <x name>, F, roots
        ode         <t name>, plus one array per state: y, y', ...
        map         n, plus one array per variable
    """

    kind: str
    equation: str
    data: Dict[str, Any]
    variables: Tuple[str, ...] = ()
    params: Dict[str, float] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)
    label: Optional[str] = None

    def __repr__(self) -> str:
        keys = ", ".join(k for k in self.data if k != "lines")
        return f"SimulationResult(kind={self.kind!r}, equation={self.equation!r}, data=[{keys}])"

    def plot(self, ax: Any = None, *, title: Optional[str] = None) -> Tuple[Any, Any]:
        """Draw the result. Returns ``(fig, ax)`` (``ax`` is an array of axes
        when the result has a second view, such as a phase portrait)."""
        return _plot_result(self, ax, title)


# ---------------------------------------------------------------------------
# simulate(): classify and dispatch
# ---------------------------------------------------------------------------

def simulate(
    equation: Union[str, Sequence[str]],
    *,
    params: Optional[Mapping[str, Number]] = None,
    domain: Domain = None,
    initial: Optional[Mapping[str, Any]] = None,
    n: Optional[int] = None,
    method: str = "RK45",
    view: Optional[str] = None,
    label: Optional[str] = None,
) -> SimulationResult:
    """Simulate one equation, or one ODE / map system given as a list.

    Parameters
    ----------
    equation : LaTeX or plain-text equation, or a list for an ODE or map system.
    params   : values for every symbol that is not an independent variable,
               e.g. ``{"k": 0.5}``. (Write ``\\lambda`` as ``lam`` here.)
    domain   : ``(low, high)``, or ``{"x": (-1, 1), "t": (0, 5)}`` per variable.
    initial  : ODE initial values ``{"y": [y0, y0']}`` (a scalar for first
               order; ``"y'": value`` is also accepted), or the first terms of
               a map ``{"x": 0.2}``.
    n        : grid points (curves 1000, implicit 400 per axis, surface 150 per
               axis, ODE 1000 output times) or number of map terms (100).
    method   : scipy ``solve_ivp`` method for ODEs (``RK45``, ``DOP853``,
               ``LSODA``, ``Radau``, ``BDF``).
    view     : ``"heatmap"`` (default) or ``"surface"`` for ``z = f(x, y)``.
    """
    sources = [equation] if isinstance(equation, str) else list(equation)
    if not sources:
        raise ValueError("equation must not be empty.")
    parsed = [_parse_equation(s) for s in sources]
    p = _clean_params(params)
    names = {name for e in parsed for tree in (e.lhs, e.rhs) if tree is not None for name in _ordered_names(tree)}
    has_ode = any(_DERIV_NAME_RE.match(x) for x in names)
    has_map = any(_MAP_NAME_RE.match(x) for x in names)
    if has_ode and has_map:
        raise ValueError("An equation system cannot mix derivatives (y') with sequence indices (x_n).")
    if has_ode:
        res = _simulate_ode(parsed, p, domain, initial, n, method)
    elif has_map:
        res = _simulate_map(parsed, p, initial, n)
    else:
        if len(parsed) != 1:
            raise ValueError(
                "Several independent equations: simulate them one by one, or overlay them with "
                "Simulator().add(...).add(...).plot()."
            )
        res = _simulate_single(parsed[0], p, domain, n, view)
    res.params = p
    res.label = label or (sources[0] if len(sources) == 1 else "; ".join(sources))
    return res


def _free_vars(*trees: Optional[ast.AST], skip: set) -> List[str]:
    out: List[str] = []
    for tree in trees:
        if tree is None:
            continue
        for name in _ordered_names(tree):
            if name not in skip and name not in out:
                out.append(name)
    return out


def _simulate_single(eq: _Eq, params: Dict[str, float], domain: Domain, n: Optional[int], view: Optional[str]) -> SimulationResult:
    base = dict(_CONSTANTS)
    base.update(params)
    skip = set(base)
    rhs_vars = _free_vars(eq.rhs, skip=skip)
    lhs_name = eq.lhs.body.id if eq.lhs is not None and isinstance(eq.lhs.body, ast.Name) else None
    if lhs_name is not None and (lhs_name in skip or lhs_name in rhs_vars):
        lhs_name = None  # not a plain "dependent = expression" form
    if lhs_name == "x" and not rhs_vars:
        lhs_name = None  # "x = 3": locate the root rather than plot x against itself

    if eq.lhs is None and isinstance(eq.rhs.body, ast.Tuple):
        return _parametric(eq, base, skip, domain, n)
    if lhs_name in ("r", "rho") and len(rhs_vars) == 1:
        return _polar(eq, lhs_name, rhs_vars[0], base, domain, n)
    if eq.lhs is None or lhs_name is not None:
        dep = lhs_name or "f"
        if len(rhs_vars) <= 1:
            return _function(eq, dep, rhs_vars[0] if rhs_vars else "x", base, domain, n)
        if len(rhs_vars) == 2:
            return _surface(eq, dep, rhs_vars, base, domain, n, view)
        raise ValueError(
            f"{eq.source!r} has {len(rhs_vars)} free variables {rhs_vars}; fix all but two of them with params=."
        )
    variables = _free_vars(eq.lhs, eq.rhs, skip=skip)
    if len(variables) == 1:
        return _roots(eq, variables[0], base, domain, n)
    if len(variables) == 2:
        return _implicit(eq, variables, base, domain, n)
    if not variables:
        raise ValueError(f"{eq.source!r} contains no variable to solve or plot.")
    raise ValueError(
        f"{eq.source!r} has {len(variables)} free variables {variables}; implicit surfaces in 3-D are not "
        "supported. Solve for one variable (z = f(x, y)) or fix one with params=."
    )


def _residual(eq: _Eq, env: Mapping[str, Any]) -> Any:
    return _evaluate(eq.lhs, env) - _evaluate(eq.rhs, env)


def _function(eq: _Eq, dep: str, var: str, base: Dict[str, float], domain: Domain, n: Optional[int]) -> SimulationResult:
    lo, hi = _range(var, domain, _default_range(var))
    x = np.linspace(lo, hi, int(n or 1000))
    env = dict(base)
    env[var] = x
    y = np.asarray(_evaluate(eq.rhs, env), dtype=float) * np.ones_like(x)
    y = _break_discontinuities(y)
    return SimulationResult("function", eq.source, {var: x, dep: y}, (var,), meta={"x": var, "y": dep})


def _surface(eq: _Eq, dep: str, vars_: List[str], base: Dict[str, float], domain: Domain, n: Optional[int], view: Optional[str]) -> SimulationResult:
    if view not in (None, "heatmap", "surface"):
        raise ValueError("view must be 'heatmap' or 'surface'.")
    vx, vy = vars_
    n_axis = int(n or 150)
    xs = np.linspace(*_range(vx, domain, _default_range(vx, 2)), n_axis)
    ys = np.linspace(*_range(vy, domain, _default_range(vy, 2)), n_axis)
    X, Y = np.meshgrid(xs, ys)
    env = dict(base)
    env[vx], env[vy] = X, Y
    Z = np.asarray(_evaluate(eq.rhs, env), dtype=float) * np.ones_like(X)
    Z = np.where(np.isfinite(Z), Z, np.nan)
    return SimulationResult("surface", eq.source, {vx: xs, vy: ys, dep: Z}, (vx, vy),
                            meta={"x": vx, "y": vy, "z": dep, "view": view or "heatmap", "is3d": view == "surface"})


def _parametric(eq: _Eq, base: Dict[str, float], skip: set, domain: Domain, n: Optional[int]) -> SimulationResult:
    comps = eq.rhs.body.elts
    if len(comps) not in (2, 3):
        raise ValueError("A parametric curve needs 2 or 3 components, e.g. (cos t, sin t).")
    variables = _free_vars(eq.rhs, skip=skip)
    if len(variables) != 1:
        raise ValueError(f"A parametric curve needs exactly one parameter variable; found {variables}.")
    var = variables[0]
    lo, hi = _range(var, domain, (0.0, 2.0 * math.pi))
    t = np.linspace(lo, hi, int(n or 1000))
    env = dict(base)
    env[var] = t
    cols = [np.asarray(_evaluate(ast.Expression(c), env), dtype=float) * np.ones_like(t) for c in comps]
    cols = [np.where(np.isfinite(c), c, np.nan) for c in cols]
    data: Dict[str, Any] = {var: t, "x": cols[0], "y": cols[1]}
    if len(cols) == 3:
        data["z"] = cols[2]
    return SimulationResult("parametric", eq.source, data, (var,), meta={"param": var, "is3d": len(cols) == 3})


def _polar(eq: _Eq, dep: str, var: str, base: Dict[str, float], domain: Domain, n: Optional[int]) -> SimulationResult:
    lo, hi = _range(var, domain, (0.0, 2.0 * math.pi))
    th = np.linspace(lo, hi, int(n or 1000))
    env = dict(base)
    env[var] = th
    r = np.asarray(_evaluate(eq.rhs, env), dtype=float) * np.ones_like(th)
    r = np.where(np.isfinite(r), r, np.nan)
    return SimulationResult("polar", eq.source, {var: th, "r": r, "x": r * np.cos(th), "y": r * np.sin(th)}, (var,),
                            meta={"theta": var})


def _roots(eq: _Eq, var: str, base: Dict[str, float], domain: Domain, n: Optional[int]) -> SimulationResult:
    from scipy.optimize import brentq

    lo, hi = _range(var, domain, (-10.0, 10.0))
    x = np.linspace(lo, hi, max(int(n or 4001), 2001))
    env = dict(base)
    env[var] = x
    F = np.asarray(_residual(eq, env), dtype=float) * np.ones_like(x)

    def f(value: float) -> float:
        e = dict(base)
        e[var] = np.float64(value)
        return float(_residual(eq, e))

    found: List[float] = []
    for i in range(len(x) - 1):
        a, b = F[i], F[i + 1]
        if not (np.isfinite(a) and np.isfinite(b)):
            continue
        if a == 0.0:
            found.append(float(x[i]))
        elif a * b < 0.0:
            root = brentq(f, x[i], x[i + 1], xtol=1e-14, rtol=1e-14, maxiter=200)
            if abs(f(root)) <= 1e-6 * (1.0 + abs(a) + abs(b)):  # rejects poles such as tan
                found.append(float(root))
    if np.isfinite(F[-1]) and F[-1] == 0.0:
        found.append(float(x[-1]))
    roots = np.array(sorted(set(round(r, 12) for r in found)))
    return SimulationResult("roots", eq.source, {var: x, "F": _break_discontinuities(F), "roots": roots}, (var,),
                            meta={"x": var})


def _implicit(eq: _Eq, vars_: List[str], base: Dict[str, float], domain: Domain, n: Optional[int]) -> SimulationResult:
    from contourpy import contour_generator

    vx, vy = vars_
    n_axis = int(n or 400)
    xs = np.linspace(*_range(vx, domain, _default_range(vx, 2)), n_axis)
    ys = np.linspace(*_range(vy, domain, _default_range(vy, 2)), n_axis)
    X, Y = np.meshgrid(xs, ys)
    env = dict(base)
    env[vx], env[vy] = X, Y
    F = np.asarray(_residual(eq, env), dtype=float) * np.ones_like(X)
    F = np.where(np.isfinite(F), F, np.nan)
    lines = contour_generator(x=xs, y=ys, z=np.ma.masked_invalid(F)).lines(0.0)
    lines = [np.asarray(seg) for seg in lines if len(seg) > 1]
    if not lines:
        warnings.warn(f"No solution curve of {eq.source!r} found in the domain; widen domain=.", stacklevel=3)
    return SimulationResult("implicit", eq.source, {vx: xs, vy: ys, "F": F, "lines": lines}, (vx, vy),
                            meta={"x": vx, "y": vy})


# ---------------------------------------------------------------------------
# ODE systems of any order
# ---------------------------------------------------------------------------

def _initial_values(dep: Sequence[str], order: Mapping[str, int], initial: Optional[Mapping[str, Any]]) -> List[float]:
    given: Dict[str, Dict[int, float]] = {v: {} for v in dep}
    for key, value in (initial or {}).items():
        m = re.fullmatch(r"([A-Za-z][A-Za-z0-9]*)('*)", str(key))
        if not m or m.group(1) not in given:
            raise ValueError(f"initial has {key!r}, which is not an unknown of the system {list(dep)}.")
        var, k = m.group(1), len(m.group(2))
        if k == 0 and isinstance(value, (list, tuple, np.ndarray)):
            vals = list(np.asarray(value, dtype=float).ravel())
            if len(vals) != order[var]:
                raise ValueError(f"initial[{var!r}] needs {order[var]} value(s) ({var}, then its derivatives); got {len(vals)}.")
            for i, v in enumerate(vals):
                given[var][i] = float(v)
        else:
            given[var][k] = float(value)
    out: List[float] = []
    for v in dep:
        for k in range(order[v]):
            if k not in given[v]:
                primes = "'" * k
                example = "[" + ", ".join(f"{v}{'' + chr(39) * j}0" for j in range(order[v])) + "]"
                raise ValueError(
                    f"Missing initial value for {v}{primes}. Provide initial={{{v!r}: {example}}} "
                    f"(order {order[v]} needs {order[v]} values)."
                )
            out.append(given[v][k])
    return out


def _simulate_ode(parsed: List[_Eq], params: Dict[str, float], domain: Domain, initial: Optional[Mapping[str, Any]],
                  n: Optional[int], method: str) -> SimulationResult:
    from scipy.integrate import solve_ivp

    if any(e.lhs is None for e in parsed):
        raise ValueError("Every equation of an ODE system needs an '=' sign.")
    base = dict(_CONSTANTS)
    base.update(params)
    orders: Dict[str, int] = {}
    for e in parsed:
        for tree in (e.lhs, e.rhs):
            for name in _ordered_names(tree):
                m = _DERIV_NAME_RE.match(name)
                if m:
                    orders[m.group("v")] = max(orders.get(m.group("v"), 0), int(m.group("k")))
    dep = list(orders)
    indeps = {e.indep for e in parsed if e.indep}
    indep = next(iter(indeps)) if indeps else "t"
    if indep in orders:
        raise ValueError(f"{indep!r} is both the independent variable and an unknown.")
    if len(parsed) != len(dep):
        raise ValueError(f"{len(parsed)} equation(s) for {len(dep)} unknown(s) {dep}: a system needs one equation per unknown.")
    top = [_deriv_name(v, orders[v]) for v in dep]
    known = set(base) | {indep} | set(dep) | {_deriv_name(v, k) for v in dep for k in range(orders[v] + 1)}
    for e in parsed:
        for name in _free_vars(e.lhs, e.rhs, skip=set()):
            if name not in known:
                raise ValueError(f"Unknown symbol {name!r} in {e.source!r}: give it a value with params={{{name!r}: ...}}.")

    lo, hi = _range(indep, domain, (0.0, 10.0))
    s0 = np.array(_initial_values(dep, orders, initial), dtype=float)
    state_names = [_deriv_name(v, k) for v in dep for k in range(orders[v])]
    # Fast path: each equation is "highest derivative = RHS(no highest derivatives)".
    explicit = all(
        isinstance(e.lhs.body, ast.Name) and e.lhs.body.id in top
        and not (set(_ordered_names(e.rhs)) & set(top)) for e in parsed
    )
    lead = {e.lhs.body.id: e for e in parsed} if explicit else {}

    def env_at(t: float, s: np.ndarray) -> Dict[str, Any]:
        env = dict(base)
        env[indep] = np.float64(t)
        for name, value in zip(state_names, s):
            env[name] = np.float64(value)
        return env

    def residual_vector(env: Dict[str, Any], u: Sequence[float]) -> np.ndarray:
        for name, value in zip(top, u):
            env[name] = np.float64(value)
        return np.array([float(_residual(e, env)) for e in parsed])

    def solve_top(t: float, s: np.ndarray) -> np.ndarray:
        env = env_at(t, s)
        if explicit:
            return np.array([float(_evaluate(lead[name].rhs, env)) for name in top])
        b0 = residual_vector(env, np.zeros(len(top)))
        M = np.empty((len(top), len(top)))
        for j in range(len(top)):
            unit = np.zeros(len(top))
            unit[j] = 1.0
            M[:, j] = residual_vector(env, unit) - b0
        try:
            return np.linalg.solve(M, -b0)
        except np.linalg.LinAlgError:
            raise ValueError("The equations cannot be solved for the highest derivatives (singular coefficient matrix).") from None

    def rhs(t: float, s: np.ndarray) -> np.ndarray:
        u = solve_top(t, s)
        out = np.empty_like(s)
        idx = 0
        for i, v in enumerate(dep):
            for k in range(orders[v] - 1):
                out[idx + k] = s[idx + k + 1]
            out[idx + orders[v] - 1] = u[i]
            idx += orders[v]
        return out

    if not explicit:  # one-off check that the system is linear in its highest derivatives
        env = env_at(lo, s0)
        b0 = residual_vector(env, np.zeros(len(top)))
        M = np.array([residual_vector(env, np.eye(len(top))[j]) - b0 for j in range(len(top))]).T
        probe = residual_vector(env, 2.0 * np.ones(len(top)))
        if not np.allclose(probe, b0 + M @ (2.0 * np.ones(len(top))), rtol=1e-6, atol=1e-9):
            raise ValueError("Equations must be linear in their highest derivatives (an implicit nonlinear ODE is not supported).")
    first = rhs(lo, s0)
    if not np.all(np.isfinite(first)):
        raise ValueError("The right-hand side is not finite at the initial state.")

    ts = np.linspace(lo, hi, int(n or 1000))
    sol = solve_ivp(rhs, (lo, hi), s0, t_eval=ts, method=method, rtol=1e-8, atol=1e-10)
    if not sol.success:
        raise RuntimeError(f"ODE integration failed: {sol.message}")
    data: Dict[str, Any] = {indep: sol.t}
    for name, series in zip(state_names, sol.y):
        data[_pretty_state(name)] = series
    return SimulationResult("ode", "; ".join(e.source for e in parsed), data, tuple(dep),
                            meta={"indep": indep, "unknowns": dep, "orders": dict(orders),
                                  "states": [_pretty_state(s) for s in state_names],
                                  "is3d": False})


def _pretty_state(name: str) -> str:
    m = _DERIV_NAME_RE.match(name)
    return f"{m.group('v')}{chr(39) * int(m.group('k'))}" if m else name


# ---------------------------------------------------------------------------
# Iterated maps and recurrences
# ---------------------------------------------------------------------------

def _simulate_map(parsed: List[_Eq], params: Dict[str, float], initial: Optional[Mapping[str, Any]], n: Optional[int]) -> SimulationResult:
    if any(e.lhs is None for e in parsed):
        raise ValueError("Every equation of a map needs an '=' sign, e.g. x_{n+1} = ...")
    base = dict(_CONSTANTS)
    base.update(params)
    lead: Dict[str, int] = {}
    rhs_of: Dict[str, ast.Expression] = {}
    lowest: Dict[str, int] = {}
    for e in parsed:
        off = _map_offset(e.lhs.body.id) if isinstance(e.lhs.body, ast.Name) else None
        if off is None or off[1] <= 0:
            raise ValueError(f"The left side must be a later term such as x_{{n+1}}; got {e.source!r}.")
        var, a = off
        if var in lead:
            raise ValueError(f"{var!r} is defined by more than one equation.")
        lead[var], rhs_of[var] = a, e.rhs
        lowest[var] = a - 1
    for var, tree in rhs_of.items():
        for name in _ordered_names(tree):
            off = _map_offset(name)
            if off is None:
                if name not in base:
                    raise ValueError(f"Unknown symbol {name!r}: give it a value with params={{{name!r}: ...}}, or write x_n for a sequence term.")
                continue
            v, k = off
            if v not in lead:
                raise ValueError(f"{v!r} appears on a right-hand side but has no equation {v}_{{n+1}} = ...")
            if k >= lead[var]:
                raise ValueError(f"{name} refers to a term that is not yet known when computing {var}_{{n+{lead[var]}}}.")
            lowest[v] = min(lowest[v], k)
    vars_ = list(lead)
    if len({lead[v] for v in vars_}) != 1:
        raise ValueError("All variables of a map system must advance by the same step (all x_{n+1}).")
    a = lead[vars_[0]]
    need = {v: a - lowest[v] for v in vars_}
    if len(set(need.values())) != 1:
        raise ValueError("All variables of a map system need the same number of initial terms; "
                         "reference the same lags or add the missing ones.")
    count = need[vars_[0]]
    seq: Dict[str, List[float]] = {}
    for v in vars_:
        value = (initial or {}).get(v)
        if value is None:
            example = "[" + ", ".join(f"{v}0" if i == 0 else f"{v}{i}" for i in range(count)) + "]" if count > 1 else f"{v}0"
            raise ValueError(f"Missing initial value for {v!r}: provide initial={{{v!r}: {example}}} ({count} term(s)).")
        vals = [float(x) for x in np.atleast_1d(np.asarray(value, dtype=float))]
        if len(vals) != count:
            raise ValueError(f"initial[{v!r}] needs {count} term(s) (oldest first); got {len(vals)}.")
        seq[v] = vals
    extra = set((initial or {})) - set(vars_)
    if extra:
        raise ValueError(f"initial has unknown variable(s) {sorted(extra)}.")
    total = int(n or 100)
    if total < count:
        raise ValueError(f"n must be at least {count} (the number of initial terms).")
    # seq[v][i] is the term at absolute index i; term i + a - ... computed in lockstep.
    with np.errstate(all="ignore"):
        for _ in range(total - count):
            m = len(seq[vars_[0]]) - a  # base index n so the new term is x_{n+a}
            env = dict(base)
            for v in vars_:
                for k in range(lowest[v], a):
                    idx = m + k
                    env[f"{v}__{'c' if k == 0 else ('p%d' % k if k > 0 else 'm%d' % -k)}"] = np.float64(seq[v][idx])
            new = {v: float(_evaluate(rhs_of[v], env)) for v in vars_}
            for v in vars_:
                seq[v].append(new[v])
    data: Dict[str, Any] = {"n": np.arange(total)}
    for v in vars_:
        data[v] = np.array(seq[v])
    one_step = len(vars_) == 1 and a == 1 and lowest[vars_[0]] == 0
    return SimulationResult("map", "; ".join(e.source for e in parsed), data, tuple(vars_),
                            meta={"unknowns": vars_, "cobweb": one_step, "rhs": rhs_of, "base": base})


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

_OVERLAY_KINDS = ("function", "parametric", "polar", "implicit", "roots")
_EQUAL_ASPECT = ("parametric", "polar", "implicit")


def _plt() -> Any:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Plotting needs matplotlib: pip install matplotlib") from exc
    return plt


def _short(text: str, limit: int = 70) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _clip_range(y: np.ndarray) -> Optional[Tuple[float, float]]:
    """A y-range that hides asymptote blow-ups, or None when the data is tame."""
    finite = y[np.isfinite(y)]
    if finite.size < 10:
        return None
    lo, hi = np.percentile(finite, [1, 99])
    span = float(hi - lo)
    if span <= 0:
        return None
    if float(finite.max() - finite.min()) > 20.0 * span:
        return float(lo - 0.5 * span), float(hi + 0.5 * span)
    return None


def _secondary_view(res: SimulationResult) -> Optional[str]:
    if res.kind == "ode":
        orders = res.meta["orders"]
        dep = res.meta["unknowns"]
        if len(dep) == 1 and orders[dep[0]] == 2:
            return "phase2d"
        if len(dep) == 2 and all(orders[v] == 1 for v in dep):
            return "phase2d"
        if len(dep) == 3 and all(orders[v] == 1 for v in dep):
            return "phase3d"
    if res.kind == "map":
        if res.meta["cobweb"]:
            return "cobweb"
        if len(res.variables) == 2:
            return "phase2d"
    return None


def _draw_primary(res: SimulationResult, ax: Any, *, label: Optional[str] = None, title: Optional[str] = None,
                  overlay: bool = False) -> None:
    label = label if label is not None else res.label
    kind, d = res.kind, res.data
    if kind == "function":
        xv, yv = res.meta["x"], res.meta["y"]
        ax.plot(d[xv], d[yv], label=label)
        clip = _clip_range(d[yv])
        if clip and not overlay:
            ax.set_ylim(*clip)
        ax.set_xlabel(xv)
        ax.set_ylabel(yv)
    elif kind == "parametric":
        if res.meta["is3d"]:
            ax.plot(d["x"], d["y"], d["z"], label=label)
            ax.set_zlabel("z")
        else:
            ax.plot(d["x"], d["y"], label=label)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    elif kind == "polar":
        ax.plot(d["x"], d["y"], label=label)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    elif kind == "implicit":
        for i, seg in enumerate(d["lines"]):
            ax.plot(seg[:, 0], seg[:, 1], color=f"C{_color_index(ax)}", label=label if i == 0 else None)
        ax.set_xlabel(res.meta["x"])
        ax.set_ylabel(res.meta["y"])
    elif kind == "roots":
        xv = res.meta["x"]
        ax.plot(d[xv], d["F"], label=label)
        ax.axhline(0.0, color="0.5", lw=0.8)
        if len(d["roots"]):
            ax.plot(d["roots"], np.zeros_like(d["roots"]), "o", color="C3", zorder=5,
                    label="roots" if not overlay else None)
            if not overlay:
                for r in d["roots"][:8]:
                    ax.annotate(f"{r:.5g}", (r, 0.0), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
        clip = _clip_range(d["F"])
        if clip and not overlay:
            ax.set_ylim(*clip)
        ax.set_xlabel(xv)
        ax.set_ylabel("lhs − rhs")
    elif kind == "surface":
        vx, vy, vz = res.meta["x"], res.meta["y"], res.meta["z"]
        X, Y = np.meshgrid(d[vx], d[vy])
        if res.meta["view"] == "surface":
            ax.plot_surface(X, Y, d[vz], cmap="viridis", linewidth=0, antialiased=True)
            ax.set_zlabel(vz)
        else:
            mesh = ax.pcolormesh(X, Y, d[vz], shading="auto", cmap="viridis")
            ax.figure.colorbar(mesh, ax=ax, label=vz)
        ax.set_xlabel(vx)
        ax.set_ylabel(vy)
    elif kind == "ode":
        indep = res.meta["indep"]
        for v in res.meta["unknowns"]:
            ax.plot(d[indep], d[v], label=v)
        ax.set_xlabel(indep)
        if len(res.meta["unknowns"]) > 1:
            ax.legend()
    elif kind == "map":
        for v in res.variables:
            ax.plot(d["n"], d[v], "o-", ms=3, lw=0.8, label=v)
        ax.set_xlabel("n")
        if len(res.variables) > 1:
            ax.legend()
    if kind in _EQUAL_ASPECT and not res.meta.get("is3d"):
        ax.set_aspect("equal", adjustable="datalim")
    if not overlay and not res.meta.get("is3d") and kind != "surface":
        ax.grid(True, alpha=0.3)
    if title is not None or not overlay:
        ax.set_title(_short(title if title is not None else (res.label or res.equation)), fontsize=10)


def _color_index(ax: Any) -> int:
    return len(ax.lines) % 10


def _draw_secondary(res: SimulationResult, ax: Any, view: str) -> None:
    d = res.data
    if view == "phase2d":
        if res.kind == "ode":
            dep = res.meta["unknowns"]
            if len(dep) == 1:
                a, b = dep[0], dep[0] + "'"
            else:
                a, b = dep
            ax.plot(d[a], d[b], lw=1.0)
            ax.plot(d[a][0], d[b][0], "o", color="C2", label="start")
            ax.legend()
        else:
            a, b = res.variables
            ax.plot(d[a], d[b], ".", ms=3)
        ax.set_xlabel(a)
        ax.set_ylabel(b)
        ax.set_title("phase portrait", fontsize=10)
        ax.grid(True, alpha=0.3)
    elif view == "phase3d":
        a, b, c = res.meta["unknowns"]
        ax.plot(d[a], d[b], d[c], lw=0.7)
        ax.set_xlabel(a)
        ax.set_ylabel(b)
        ax.set_zlabel(c)
        ax.set_title("phase space", fontsize=10)
    elif view == "cobweb":
        v = res.variables[0]
        seq = d[v]
        tree = res.meta["rhs"][v]
        finite = seq[np.isfinite(seq)]
        lo, hi = (float(finite.min()), float(finite.max())) if finite.size else (0.0, 1.0)
        pad = 0.1 * ((hi - lo) or 1.0)
        grid = np.linspace(lo - pad, hi + pad, 400)
        env = dict(res.meta["base"])
        env[f"{v}__c"] = grid
        ax.plot(grid, _evaluate(tree, env) * np.ones_like(grid), label=f"{v}ₙ₊₁ = f({v}ₙ)")
        ax.plot(grid, grid, "--", color="0.5", label=f"{v}ₙ₊₁ = {v}ₙ")
        pts = seq[: min(len(seq), 60)]
        xs, ys = [pts[0]], [0.0]
        for a, b in zip(pts[:-1], pts[1:]):
            xs += [a, b]
            ys += [b, b]
        ax.plot(xs, ys, color="C3", lw=0.8)
        ax.set_xlabel(f"{v}ₙ")
        ax.set_ylabel(f"{v}ₙ₊₁")
        ax.set_title("cobweb", fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)


def _plot_result(res: SimulationResult, ax: Any, title: Optional[str]) -> Tuple[Any, Any]:
    plt = _plt()
    if ax is not None:
        _draw_primary(res, ax, title=title)
        return ax.figure, ax
    view = _secondary_view(res)
    if view is None:
        fig = plt.figure(figsize=(6.6, 4.6))
        ax = fig.add_subplot(111, projection="3d" if res.meta.get("is3d") else None)
        _draw_primary(res, ax, title=title)
        fig.tight_layout()
        return fig, ax
    fig = plt.figure(figsize=(11.0, 4.4))
    ax1 = fig.add_subplot(1, 2, 1)
    ax2 = fig.add_subplot(1, 2, 2, projection="3d" if view == "phase3d" else None)
    _draw_primary(res, ax1, title=title)
    _draw_secondary(res, ax2, view)
    fig.tight_layout()
    return fig, np.array([ax1, ax2], dtype=object)


# ---------------------------------------------------------------------------
# Several equations at once, and parameter sweeps / animation
# ---------------------------------------------------------------------------

class Simulator:
    """Collect several equations and plot them together.

    >>> sim = Simulator(params={"k": 1.0})
    >>> sim.add(r"y = \\sin(kx)").add("y = x^2/20").plot()          # overlaid curves
    >>> Simulator().sweep(r"y = \\sin(kx)", "k", [1, 2, 3]).plot()   # parameter sweep

    Curve-like equations (function, parametric, polar, implicit, roots) share
    one axes; anything else (ODE, map, surface) gets its own panel.
    """

    def __init__(self, *, params: Optional[Mapping[str, Number]] = None, domain: Domain = None):
        self.params = dict(params or {})
        self.domain = domain
        self._items: List[Tuple[Union[str, Sequence[str]], Dict[str, Any]]] = []

    def add(self, equation: Union[str, Sequence[str]], *, label: Optional[str] = None, **options: Any) -> "Simulator":
        """Add an equation. ``options`` are those of :func:`simulate`."""
        opts = dict(options)
        opts["params"] = {**self.params, **dict(opts.get("params") or {})}
        if opts.get("domain") is None and self.domain is not None:
            opts["domain"] = self.domain
        if label is not None:
            opts["label"] = label
        self._items.append((equation, opts))
        return self

    def sweep(self, equation: Union[str, Sequence[str]], param: str, values: Sequence[Number], **options: Any) -> "Simulator":
        """Add the same equation once per value of ``param``."""
        for value in values:
            opts = dict(options)
            opts["params"] = {**dict(opts.get("params") or {}), param: value}
            self.add(equation, label=f"{param} = {value:g}", **opts)
        return self

    def run(self) -> List[SimulationResult]:
        if not self._items:
            raise ValueError("Nothing to simulate: call add() first.")
        return [simulate(eq, **opts) for eq, opts in self._items]

    def plot(self, *, title: Optional[str] = None) -> Tuple[Any, Any]:
        """Run everything and draw it. Returns ``(fig, ax)`` or ``(fig, axes)``."""
        plt = _plt()
        results = self.run()
        if all(r.kind in _OVERLAY_KINDS and not r.meta.get("is3d") for r in results):
            fig, ax = plt.subplots(figsize=(6.8, 4.8))
            for r in results:
                _draw_primary(r, ax, overlay=True)
            if len(results) > 1:
                ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)
            if any(r.kind in _EQUAL_ASPECT for r in results):
                ax.set_aspect("equal", adjustable="datalim")
            if title or len(results) == 1:
                ax.set_title(_short(title or results[0].label or ""), fontsize=10)
            fig.tight_layout()
            return fig, ax
        cols = min(len(results), 2)
        rows = math.ceil(len(results) / cols)
        fig = plt.figure(figsize=(6.2 * cols, 4.2 * rows))
        axes = []
        for i, r in enumerate(results):
            a = fig.add_subplot(rows, cols, i + 1, projection="3d" if r.meta.get("is3d") else None)
            _draw_primary(r, a)
            axes.append(a)
        if title:
            fig.suptitle(title)
        fig.tight_layout()
        return fig, np.array(axes, dtype=object)


def animate_parameter(
    equation: Union[str, Sequence[str]],
    param: str,
    values: Sequence[Number],
    *,
    path: Optional[str] = None,
    fps: int = 10,
    **options: Any,
) -> Any:
    """Animate how an equation's plot changes as ``param`` sweeps ``values``.

    Axis limits are fixed across frames. Saves to ``path`` when given (``.gif``
    uses Pillow; other extensions need ffmpeg). Returns the ``FuncAnimation``.
    Animation supports 2-D views (not 3-D parametric curves or surfaces).
    """
    from matplotlib.animation import FuncAnimation, PillowWriter

    plt = _plt()
    values = list(values)
    if not values:
        raise ValueError("values must not be empty.")
    base_params = dict(options.pop("params", None) or {})
    results = [simulate(equation, params={**base_params, param: v}, **options) for v in values]
    if any(r.meta.get("is3d") for r in results):
        raise ValueError("animate_parameter supports 2-D views only.")
    scratch_fig, scratch = plt.subplots()
    for r in results:
        _draw_primary(r, scratch, overlay=True)
    xlim, ylim = scratch.get_xlim(), scratch.get_ylim()
    plt.close(scratch_fig)
    fig, ax = plt.subplots(figsize=(6.4, 4.6))

    def update(i: int) -> None:
        ax.clear()
        _draw_primary(results[i], ax, title=f"{param} = {values[i]:.4g}")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)

    anim = FuncAnimation(fig, update, frames=len(values), interval=1000.0 / fps)
    if path:
        anim.save(path, writer=PillowWriter(fps=fps) if str(path).lower().endswith(".gif") else None, fps=fps)
    return anim