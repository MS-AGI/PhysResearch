"""
physresearch/simulator.py

Built-in simulator: evaluate, solve and plot *any* equation, not only
differential ones. Write an equation as LaTeX or plain text; PhysResearch works out
what kind it is and simulates it.

    from physresearch import simulate, Simulator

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

Parsing reuses the LaTeX front end of ``physresearch.core.latex_pde`` (macro
translation and the safe-AST check). Expressions are interpreted with numpy
over that validated AST; user text is never passed to ``eval``.

Scalar functions include the trigonometric and hyperbolic families, Airy
functions, hypergeometric functions, classical orthogonal polynomials, gamma
and error functions, elliptic integrals, and cylindrical/spherical Bessel
functions from ``scipy.special``. Multi-argument functions use ordinary
function-call notation, for example ``hyp2f1(a, b, c, x)`` or
``jacobi(n, alpha, beta, x)``. Use ``real(...)``, ``imag(...)``, or
``abs(...)`` to select a real plot from a complex-valued function.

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
from scipy import special as scipy_special

from physresearch.core.latex_pde import _latex_to_python, _read_group, _validate_ast

__all__ = ["Simulator", "SimulationResult", "simulate", "animate_parameter",
           "inspect_equation", "parse_assignments", "rotate_nd", "morph", "animate_morph"]

Number = Union[int, float]
Domain = Union[Tuple[Number, Number], Mapping[str, Tuple[Number, Number]], None]

# ---------------------------------------------------------------------------
# Notation: constants, functions, and the pre-pass for what latex_pde omits
# ---------------------------------------------------------------------------

_FUNCS = {
    "sin": np.sin, "cos": np.cos, "tan": np.tan,
    "cot": lambda x: np.cos(x) / np.sin(x),
    "sec": lambda x: 1.0 / np.cos(x), "csc": lambda x: 1.0 / np.sin(x),
    "asin": np.arcsin, "acos": np.arccos, "atan": np.arctan,
    "arcsin": np.arcsin, "arccos": np.arccos, "arctan": np.arctan,
    "acot": lambda x: np.arctan2(np.ones_like(x), x),
    "arccot": lambda x: np.arctan2(np.ones_like(x), x),
    "asec": lambda x: np.arccos(1.0 / x), "arcsec": lambda x: np.arccos(1.0 / x),
    "acsc": lambda x: np.arcsin(1.0 / x), "arccsc": lambda x: np.arcsin(1.0 / x),
    "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh,
    "coth": lambda x: np.cosh(x) / np.sinh(x),
    "sech": lambda x: 1.0 / np.cosh(x), "csch": lambda x: 1.0 / np.sinh(x),
    "asinh": np.arcsinh, "acosh": np.arccosh, "atanh": np.arctanh,
    "arcsinh": np.arcsinh, "arccosh": np.arccosh, "arctanh": np.arctanh,
    "acoth": lambda x: np.arctanh(1.0 / x), "arccoth": lambda x: np.arctanh(1.0 / x),
    "asech": lambda x: np.arccosh(1.0 / x), "arcsech": lambda x: np.arccosh(1.0 / x),
    "acsch": lambda x: np.arcsinh(1.0 / x), "arccsch": lambda x: np.arcsinh(1.0 / x),
    "exp": np.exp, "log": np.log, "sqrt": np.sqrt, "abs": np.abs,
    "real": np.real, "imag": np.imag, "sign": np.sign,
    "floor": np.floor, "ceil": np.ceil,
    "gamma": scipy_special.gamma, "gammaln": scipy_special.gammaln,
    "digamma": scipy_special.digamma, "polygamma": scipy_special.polygamma,
    "zeta": scipy_special.zeta, "poch": scipy_special.poch,
    "beta": scipy_special.beta, "erf": scipy_special.erf, "erfc": scipy_special.erfc,
    "erfi": scipy_special.erfi, "erfcx": scipy_special.erfcx,
    "erfinv": scipy_special.erfinv, "erfcinv": scipy_special.erfcinv,
    "ndtr": scipy_special.ndtr, "ndtri": scipy_special.ndtri,
    "expit": scipy_special.expit, "logit": scipy_special.logit,
    "hyp0f1": scipy_special.hyp0f1, "hyp1f1": scipy_special.hyp1f1,
    "hyp2f1": scipy_special.hyp2f1, "hyperu": scipy_special.hyperu,
    "confluent_hypergeometric": scipy_special.hyp1f1,
    "confluent_hypergeometric_u": scipy_special.hyperu,
    "jacobi": scipy_special.eval_jacobi, "eval_jacobi": scipy_special.eval_jacobi,
    "gegenbauer": scipy_special.eval_gegenbauer, "eval_gegenbauer": scipy_special.eval_gegenbauer,
    "chebyt": scipy_special.eval_chebyt, "eval_chebyt": scipy_special.eval_chebyt,
    "chebyu": scipy_special.eval_chebyu, "eval_chebyu": scipy_special.eval_chebyu,
    "legendre": scipy_special.eval_legendre, "eval_legendre": scipy_special.eval_legendre,
    "shifted_legendre": scipy_special.eval_sh_legendre, "eval_sh_legendre": scipy_special.eval_sh_legendre,
    "assoc_legendre": scipy_special.lpmv, "lpmv": scipy_special.lpmv,
    "laguerre": scipy_special.eval_laguerre, "eval_laguerre": scipy_special.eval_laguerre,
    "genlaguerre": scipy_special.eval_genlaguerre, "eval_genlaguerre": scipy_special.eval_genlaguerre,
    "hermite": lambda n, x: scipy_special.eval_hermite(_integer_order(n, "Hermite degree"), x),
    "eval_hermite": lambda n, x: scipy_special.eval_hermite(_integer_order(n, "Hermite degree"), x),
    "hermitenorm": lambda n, x: scipy_special.eval_hermitenorm(_integer_order(n, "Hermite degree"), x),
    "eval_hermitenorm": lambda n, x: scipy_special.eval_hermitenorm(_integer_order(n, "Hermite degree"), x),
    "airyai": lambda x: scipy_special.airy(x)[0],
    "airybi": lambda x: scipy_special.airy(x)[2],
    "airyaiprime": lambda x: scipy_special.airy(x)[1],
    "airybiprime": lambda x: scipy_special.airy(x)[3],
    "Ai": lambda x: scipy_special.airy(x)[0],
    "Bi": lambda x: scipy_special.airy(x)[2],
    "AiPrime": lambda x: scipy_special.airy(x)[1],
    "BiPrime": lambda x: scipy_special.airy(x)[3],
    "besselj": scipy_special.jv, "bessely": scipy_special.yv,
    "besseli": scipy_special.iv, "besselk": scipy_special.kv,
    "jv": scipy_special.jv, "yv": scipy_special.yv,
    "iv": scipy_special.iv, "kv": scipy_special.kv,
    "j0": scipy_special.j0, "j1": scipy_special.j1,
    "y0": scipy_special.y0, "y1": scipy_special.y1,
    "i0": scipy_special.i0, "i1": scipy_special.i1,
    "k0": scipy_special.k0, "k1": scipy_special.k1,
    "J0": scipy_special.j0, "J1": scipy_special.j1,
    "Y0": scipy_special.y0, "Y1": scipy_special.y1,
    "hankel1": scipy_special.hankel1, "hankel2": scipy_special.hankel2,
    "spherical_jn": scipy_special.spherical_jn,
    "spherical_yn": scipy_special.spherical_yn,
    "spherical_in": scipy_special.spherical_in,
    "spherical_kn": scipy_special.spherical_kn,
    "ellipk": scipy_special.ellipk, "ellipe": scipy_special.ellipe,
    "ellipkm1": scipy_special.ellipkm1,
    "ellipkinc": scipy_special.ellipkinc, "ellipeinc": scipy_special.ellipeinc,
    "jacobi_sn": lambda u, m: scipy_special.ellipj(u, m)[0],
    "jacobi_cn": lambda u, m: scipy_special.ellipj(u, m)[1],
    "jacobi_dn": lambda u, m: scipy_special.ellipj(u, m)[2],
    "lambertw": scipy_special.lambertw,
    "arg": np.angle, "conj": np.conj,
    "nroot": lambda x, n: _nroot(x, n),
    # d/dx operator; evaluated specially by _ev (numerical central differences).
    "diff": lambda *a: (_ for _ in ()).throw(ValueError("diff is evaluated by the interpreter")),
}
_FUNCTION_ARITIES = {name: (1,) for name in _FUNCS}
_FUNCTION_ARITIES.update({
    "beta": (2,), "poch": (2,), "zeta": (1, 2),
    "polygamma": (2,), "hyp0f1": (2,), "hyp1f1": (3,), "hyp2f1": (4,),
    "hyperu": (3,), "confluent_hypergeometric": (3,),
    "confluent_hypergeometric_u": (3,),
    "jacobi": (4,), "eval_jacobi": (4,),
    "gegenbauer": (3,), "eval_gegenbauer": (3,),
    "assoc_legendre": (3,), "lpmv": (3,),
    "laguerre": (2,), "eval_laguerre": (2,),
    "genlaguerre": (3,), "eval_genlaguerre": (3,),
    "hermite": (2,), "eval_hermite": (2,),
    "hermitenorm": (2,), "eval_hermitenorm": (2,),
    "chebyt": (2,), "eval_chebyt": (2,),
    "chebyu": (2,), "eval_chebyu": (2,),
    "legendre": (2,), "eval_legendre": (2,),
    "shifted_legendre": (2,), "eval_sh_legendre": (2,),
    "besselj": (2,), "bessely": (2,), "besseli": (2,), "besselk": (2,),
    "jv": (2,), "yv": (2,), "iv": (2,), "kv": (2,),
    "spherical_jn": (2,), "spherical_yn": (2,),
    "spherical_in": (2,), "spherical_kn": (2,),
    "hankel1": (2,), "hankel2": (2,),
    "ellipkinc": (2,), "ellipeinc": (2,),
    "jacobi_sn": (2,), "jacobi_cn": (2,), "jacobi_dn": (2,),
    "lambertw": (1, 2), "nroot": (2,), "diff": (3,),
})
_SPECIAL_FUNCTIONS = frozenset(_FUNCS) - {
    "sin", "cos", "tan", "cot", "sec", "csc", "asin", "acos", "atan",
    "arcsin", "arccos", "arctan", "acot", "arccot", "asec", "arcsec",
    "acsc", "arccsc", "sinh", "cosh", "tanh", "coth", "sech", "csch",
    "asinh", "acosh", "atanh", "arcsinh", "arccosh", "arctanh", "acoth",
    "arccoth", "asech", "arcsech", "acsch", "arccsch", "exp", "log",
    "sqrt", "abs", "real", "imag", "sign", "floor", "ceil",
}
# The PDE parser's safe-AST checker receives these simulator-only functions as
# custom names; simulator expressions still dispatch through the table above.
_EXTRA_FUNCS = tuple(sorted(
    (_SPECIAL_FUNCTIONS | {"sinh", "cosh", "asin", "acos", "atan",
                           "arcsin", "arccos", "arctan", "asinh", "acosh",
                           "atanh", "arcsinh", "arccosh", "arctanh",
                           "sign", "floor", "ceil",
                           "cot", "sec", "csc", "coth", "sech", "csch",
                           "acot", "arccot", "asec", "arcsec", "acsc", "arccsc",
                           "acoth", "arccoth", "asech", "arcsech", "acsch", "arccsch",
                           "real", "imag"})
))
_CONSTANTS = {"pi": math.pi, "e": math.e}


def _nroot(x: Any, n: Any) -> Any:
    """Real n-th root: odd integer n keeps the sign of x (cbrt(-8) = -2)."""
    x = np.asarray(x)
    if np.iscomplexobj(x):
        return np.power(x, 1.0 / n)
    n = np.asarray(n, dtype=float)
    odd = np.isfinite(n) & (np.mod(n, 2) == 1)
    with np.errstate(all="ignore"):
        return np.where(odd, np.sign(x) * np.abs(x) ** (1.0 / n), np.power(x.astype(float), 1.0 / n))


def _integer_order(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite integer.")
    try:
        numeric_value = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must be a finite integer.") from None
    if not math.isfinite(numeric_value) or not numeric_value.is_integer():
        raise ValueError(f"{name} must be a finite integer.")
    return int(numeric_value)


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
_FUNC_MACROS = tuple(sorted(set(_FUNCS) | {"ln"}, key=len, reverse=True))
_FUNC_MACRO_RE = re.compile(r"\\(" + "|".join(map(re.escape, _FUNC_MACROS)) + r")(?![A-Za-z])")
_FUNC_NAMES = "|".join(sorted(map(re.escape, set(_FUNCS) | {"ln"}), key=len, reverse=True))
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
_FUNCTION_POWER_RE = re.compile(
    r"(?P<function>\\?[A-Za-z][A-Za-z0-9_]*)\s*\^\s*"
    r"(?P<power>\{[^{}]+\}|[-+]?\d+(?:\.\d+)?|[A-Za-z][A-Za-z0-9_]*)\s*"
    r"(?P<argument>\([^()]*\)|\{[^{}]*\}|\\[A-Za-z]+|[A-Za-z][A-Za-z0-9_]*|\d+(?:\.\d+)?)"
)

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


def _rewrite_function_powers(text: str) -> str:
    def replace(match: "re.Match[str]") -> str:
        function = match.group("function").lstrip("\\")
        if function not in _FUNCS:
            return match.group(0)
        power = match.group("power").strip("{}")
        argument = match.group("argument").strip()
        if argument.startswith("{") and argument.endswith("}"):
            argument = argument[1:-1]
        elif argument.startswith("(") and argument.endswith(")"):
            argument = argument[1:-1]
        return f"({function}({argument}))**({power})"

    return _FUNCTION_POWER_RE.sub(replace, text)


def _match_close(text: str, start: int, open_ch: str, close_ch: str) -> int:
    """Index just past the bracket that closes the one at ``start``."""
    depth = 0
    for i in range(start, len(text)):
        if text[i] == open_ch:
            depth += 1
        elif text[i] == close_ch:
            depth -= 1
            if depth == 0:
                return i + 1
    raise ValueError(f"Unbalanced {open_ch!r} in equation.")


_ATOM_OPERAND_RE = re.compile(
    r"\s*((?:\\?[A-Za-z][A-Za-z0-9_]*\s*\([^()]*\)|[A-Za-z][A-Za-z0-9_]*|\d+\.?\d*)"
    r"(?:\s*\^\s*(?:\{[^{}]*\}|\d+|[A-Za-z]))?)"
)


def _read_operand(text: str, pos: int) -> Tuple[str, int]:
    """The expression a derivative operator acts on: (...), {...} or one factor."""
    while pos < len(text) and text[pos].isspace():
        pos += 1
    if pos < len(text) and text[pos] == "(":
        end = _match_close(text, pos, "(", ")")
        return text[pos + 1:end - 1], end
    if pos < len(text) and text[pos] == "{":
        end = _match_close(text, pos, "{", "}")
        return text[pos + 1:end - 1], end
    m = _ATOM_OPERAND_RE.match(text, pos)
    if not m:
        raise ValueError("A derivative operator needs an expression after it, e.g. \\frac{d}{dx}(x^3).")
    return m.group(1), m.end()


def _diff_chain(operand: str, variables: Sequence[Tuple[str, int]]) -> str:
    out = f"({operand})"
    for var, order in variables:
        out = f"diff({out}, {var}, {order})"
    return out


_OP_NUM_RE = re.compile(r"\s*(d|\\partial)\s*(?:\^\s*\{?\s*(\d+)\s*\}?)?\s*")
_OP_DEN_TOKEN_RE = re.compile(r"(d|\\partial)\s*([A-Za-z][A-Za-z0-9]*)\s*(?:\^\s*\{?\s*(\d+)\s*\}?)?\s*")


def _rewrite_operators(text: str) -> str:
    """\\frac{d}{dx}(...), \\frac{\\partial^2}{\\partial x\\partial y}(...), d/dx(...),
    and \\sqrt[n]{...}  ->  diff(...) / nroot(...) calls."""
    # n-th roots
    while True:
        m = re.search(r"\\sqrt\s*\[", text)
        if not m:
            break
        close = _match_close(text, m.end() - 1, "[", "]")
        index = text[m.end():close - 1]
        radicand, end = _read_group(text, close)
        text = text[:m.start()] + f" nroot(({radicand}), ({index})) " + text[end:]
    while True:
        m = re.search(r"\\sqrt\s*\{", text)
        if not m:
            break
        start = text.find("{", m.start())
        end = _match_close(text, start, "{", "}")
        radicand = text[start + 1:end - 1]
        text = text[:m.start()] + f" sqrt({radicand}) " + text[end:]
    # \frac{d}{dx} operator forms
    pos = 0
    while True:
        m = re.compile(r"\\[dt]?frac(?![A-Za-z])").search(text, pos)
        if not m:
            break
        try:
            num, after_num = _read_group(text, m.end())
            den, after_den = _read_group(text, after_num)
        except ValueError:
            break
        nm = _OP_NUM_RE.fullmatch(num)
        if nm:
            kind, total = nm.group(1), int(nm.group(2) or 1)
            variables: List[Tuple[str, int]] = []
            rest, ok = den.strip(), True
            while rest:
                tm = _OP_DEN_TOKEN_RE.match(rest)
                if not tm or tm.group(1) != kind:
                    ok = False
                    break
                variables.append((tm.group(2), int(tm.group(3) or 1)))
                rest = rest[tm.end():].strip()
            if ok and variables and sum(k for _, k in variables) == total:
                operand, end = _read_operand(text, after_den)
                new = " " + _diff_chain(operand, variables) + " "
                text = text[:m.start()] + new + text[end:]
                pos = m.start() + len(new)
                continue
        pos = m.end()
    # plain d/dx(expr), d^2/dx^2(expr)
    pat = re.compile(r"\bd(?:\^(\d))?/d([A-Za-z])(?:\^(\d))?\s*\(")
    while True:
        m = pat.search(text)
        if not m:
            break
        k = int(m.group(1) or 1)
        if int(m.group(3) or 1) != k:
            raise ValueError(f"Mismatched derivative order in {m.group(0)!r}.")
        end = _match_close(text, m.end() - 1, "(", ")")
        inner = text[m.end():end - 1]
        text = text[:m.start()] + " " + _diff_chain(inner, [(m.group(2), k)]) + " " + text[end:]
    return text


def _prepare(source: str) -> Tuple[str, Optional[str]]:
    """Rewrite simulator-specific notation; return (text, independent variable
    named by a d/dt fraction, if any)."""
    text = source.strip()
    text = re.sub(r"^\$+|\$+$", "", text).strip()
    text = re.sub(r"\\begin\{(?:equation\*?|aligned|split)\}|\\end\{(?:equation\*?|aligned|split)\}", "", text)
    text = text.replace(r"\[", "").replace(r"\]", "")
    text = text.replace(r"\left", "").replace(r"\right", "")
    text = re.sub(r"\\operatorname\s*\{\s*([A-Za-z][A-Za-z0-9_]*)\s*\}", r" \1 ", text)
    for spacing in (r"\,", r"\;", r"\:", r"\!", r"\quad", r"\qquad", r"\ "):
        text = text.replace(spacing, " ")
    text = _rewrite_operators(text)
    text = _rewrite_function_powers(text)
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
    if "\\partial" in text:
        raise ValueError(
            "Partial derivatives are supported as operators acting on an expression, e.g. "
            "\\frac{\\partial}{\\partial x}(x^2 y). \\frac{\\partial u}{\\partial x} of an unknown function is not."
        )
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
    protected_functions: Dict[str, str] = {}
    for index, name in enumerate(sorted((name for name in _FUNCS if re.search(r"\d", name)), key=len, reverse=True)):
        token = f"specialfunctiontoken{chr(ord('a') + index)}"
        protected_functions[token] = name
        side = re.sub(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?=\s*\()", token, side)
    py = _latex_to_python(side, (), ())
    for token, name in protected_functions.items():
        py = py.replace(token, name)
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
        if isinstance(node, ast.Call) and node.func.id not in _FUNCS:
            raise ValueError(f"Unsupported function {node.func.id!r} in {source!r}.")
        if isinstance(node, ast.Call) and len(node.args) not in _FUNCTION_ARITIES[node.func.id]:
            expected = ", ".join(str(n) for n in _FUNCTION_ARITIES[node.func.id])
            raise ValueError(
                f"Function {node.func.id} takes {expected} argument(s) in {source!r}."
            )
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
        if node.func.id == "diff":
            return _ev_diff(node, env)
        return _FUNCS[node.func.id](*(_ev(arg, env) for arg in node.args))
    if isinstance(node, ast.Tuple):
        return tuple(_ev(e, env) for e in node.elts)
    raise ValueError(f"Unsupported syntax: {type(node).__name__}.")


def _ev_diff(node: ast.Call, env: Mapping[str, Any]) -> Any:
    """diff(expr, var, order): central finite differences of ``expr`` in ``var``."""
    expr, var_node, order_node = node.args
    if not isinstance(var_node, ast.Name) or not isinstance(order_node, ast.Constant):
        raise ValueError("Malformed derivative operator.")
    var, order = var_node.id, int(order_node.value)
    if var not in env:
        raise ValueError(f"Unknown symbol {var!r} in a derivative.")

    def f(shift: Any) -> Any:
        e = dict(env)
        e[var] = np.asarray(env[var]) + shift
        return _ev(expr, e)

    x0 = np.asarray(env[var], dtype=float)
    scale = np.maximum(1.0, np.abs(x0))

    def nth(k: int) -> Any:
        if k == 1:
            h = 6e-6 * scale
            return (f(h) - f(-h)) / (2 * h)
        h = 1.2e-4 * scale
        return (f(h) - 2 * f(0.0) + f(-h)) / h ** 2
    if order <= 2:
        return nth(order)
    # Higher orders: differentiate the second-order stencil repeatedly (coarser).
    h = 1e-2 * scale
    def g(k: int, shift: Any) -> Any:
        if k == 0:
            return f(shift)
        return (g(k - 1, shift + h) - g(k - 1, shift - h)) / (2 * h)
    return g(order, 0.0)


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


_PDE_NAME_RE = re.compile(r"^(?P<v>[A-Za-z][A-Za-z0-9]*)__(?:D(?P<ax>[txyz]+)|(?P<lap>Lap))$")


def _is_pseudo(name: str) -> bool:
    return bool(_DERIV_NAME_RE.match(name) or _MAP_NAME_RE.match(name) or _PDE_NAME_RE.match(name))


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


def _as_real(value: Any, source: str) -> np.ndarray:
    result = np.asarray(value)
    if np.iscomplexobj(result):
        scale = np.maximum(1.0, np.abs(result.real))
        if np.any(np.abs(result.imag) > 1e-12 * scale):
            raise ValueError(
                f"{source!r} evaluates to complex values; wrap the expression in real(...), "
                "imag(...), or abs(...) to choose a real quantity to plot."
            )
        result = result.real
    return np.asarray(result, dtype=float)


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class SimulationResult:
    """Output of :func:`simulate`.

    ``kind`` is one of ``function, surface, parametric, parametric_surface,
    polar, implicit, implicit3d, vector_field, complex, roots, ode, map, pde``. ``data`` holds the numerical arrays (see below), and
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

    def animate(self, path: Optional[str] = None, *, fps: int = 15) -> Any:
        """Play back a time-dependent PDE result (saves a .gif when ``path`` is given)."""
        if self.kind != "pde":
            raise ValueError("animate() applies to PDE results; use animate_parameter / animate_morph otherwise.")
        return _animate_pde(self, path, fps)


# ---------------------------------------------------------------------------
# simulate(): classify and dispatch
# ---------------------------------------------------------------------------

_CANONICAL_INDEP = frozenset({"x", "y", "z", "t", "u", "v", "s", "tau", "theta", "phi", "r", "rho", "w"})
_PROTECTED_WORDS = frozenset(_GREEK_LOWER + _GREEK_UPPER + list(_GREEK_ALIAS.values()) + ["lam"])


def parse_assignments(text: Union[str, Mapping[str, Any], None]) -> Dict[str, Any]:
    """Parse ``"k=0.5, y=[1, 0]"`` (or ``y(0)=1, y'(0)=0``) into a dict.

    Values are floats or lists of floats. A mapping is returned as a copy, so a
    UI text field can be passed straight to ``simulate(params=...)``.
    """
    if text is None:
        return {}
    if not isinstance(text, str):
        return dict(text)
    out: Dict[str, Any] = {}
    pos, n = 0, len(text)
    item = re.compile(r"\s*([A-Za-z\\][A-Za-z0-9_\\]*'*)\s*(?:\(\s*0\s*\))?\s*=\s*")
    while pos < n:
        while pos < n and text[pos] in " ,;\n":
            pos += 1
        if pos >= n:
            break
        m = item.match(text, pos)
        if not m:
            raise ValueError(f"Cannot read {text[pos:pos + 20]!r}; use name=value pairs such as k=0.5, y=[1, 0].")
        key, pos = m.group(1).lstrip("\\"), m.end()
        if pos < n and text[pos] in "[(":
            close = _match_close(text, pos, text[pos], "]" if text[pos] == "[" else ")")
            body = text[pos + 1:close - 1]
            pos = close
            raw: Any = [_num(v) for v in body.split(",") if v.strip()]
        else:
            m2 = re.compile(r"[^,;\n]+").match(text, pos)
            raw, pos = _num(m2.group(0)), m2.end()
        out[key] = raw
    return out


def _num(token: str) -> float:
    token = token.strip()
    try:
        return float(token)
    except ValueError:
        pass
    tree = _to_tree(_prepare(token)[0], token)
    value = _evaluate(tree, dict(_CONSTANTS))
    return float(_as_real(value, token))


def rotate_nd(points: Sequence[np.ndarray], angles: Optional[Mapping[str, float]] = None) -> List[np.ndarray]:
    """Rotate 4-D coordinates ``[x, y, z, w]`` in the planes named by ``angles``
    (``{"xw": 0.3, "zw": 0.1}``, radians). Planes: xy xz yz xw yw zw."""
    pts = [np.asarray(c, dtype=float) for c in points]
    idx = {"x": 0, "y": 1, "z": 2, "w": 3}
    for plane in ("xy", "xz", "yz", "xw", "yw", "zw"):
        a = float((angles or {}).get(plane, 0.0))
        if a == 0.0:
            continue
        i, j = idx[plane[0]], idx[plane[1]]
        c, sn = math.cos(a), math.sin(a)
        pts[i], pts[j] = c * pts[i] - sn * pts[j], sn * pts[i] + c * pts[j]
    for key in (angles or {}):
        if key not in ("xy", "xz", "yz", "xw", "yw", "zw"):
            raise ValueError(f"Unknown rotation plane {key!r}; use xy, xz, yz, xw, yw or zw.")
    return pts


def _split_symbols(parsed: List[_Eq], protected: set) -> Dict[str, str]:
    """Implicit multiplication: an unknown all-letter name such as ``xy`` becomes x*y."""
    done: Dict[str, str] = {}

    class Splitter(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.AST:
            name = node.id
            if len(name) < 2 or not name.isalpha() or name in protected:
                return node
            done[name] = "*".join(name)
            out: ast.AST = ast.Name(id=name[0], ctx=ast.Load())
            for ch in name[1:]:
                out = ast.BinOp(left=out, op=ast.Mult(), right=ast.Name(id=ch, ctx=ast.Load()))
            return out

        def visit_Call(self, node: ast.Call) -> ast.AST:
            node.args = [self.visit(a) for a in node.args]
            return node

    for e in parsed:
        if e.lhs is not None and not isinstance(e.lhs.body, ast.Name):
            e.lhs = ast.Expression(Splitter().visit(e.lhs.body))
        e.rhs = ast.Expression(Splitter().visit(e.rhs.body))
    return done


def _suggest_range(name: str, value: float) -> Dict[str, float]:
    hi = max(5.0, 2.0 * abs(value))
    return {"name": name, "default": value, "min": -hi, "max": hi, "step": 0.1}


def simulate(
    equation: Union[str, Sequence[str]],
    *,
    params: Union[Mapping[str, Any], str, None] = None,
    domain: Domain = None,
    initial: Union[Mapping[str, Any], str, None] = None,
    n: Optional[int] = None,
    method: str = "RK45",
    view: Optional[str] = None,
    label: Optional[str] = None,
    zlim: Any = "auto",
    component: str = "abs",
    rotate: Optional[Mapping[str, float]] = None,
    projection: str = "perspective",
    auto_params: bool = False,
    slice: Optional[Mapping[str, Any]] = None,
    seeds: Any = None,
    phase: Optional[Sequence[str]] = None,
    color: Optional[str] = None,
    u0: Any = None,
    ut0: Any = None,
    bc: str = "periodic",
    frames: int = 60,
) -> SimulationResult:
    """Simulate one equation, or one ODE / map system given as a list.

    Parameters
    ----------
    equation : LaTeX or plain-text equation, or a list for an ODE or map system.
    params   : values for every symbol that is not an independent variable,
               e.g. ``{"k": 0.5}`` or the text ``"k=0.5, y=[1, 0]"``. For ODEs
               and maps, entries naming an unknown (``y=[1, 0]``, ``y'=0``) are
               treated as initial values. (Write ``\\lambda`` as ``lam``.)
    domain   : ``(low, high)``, or ``{"x": (-1, 1), "t": (0, 5)}`` per variable.
    initial  : ODE initial values ``{"y": [y0, y0']}`` (a scalar for first
               order; ``"y'": value`` is also accepted), or the first terms of
               a map ``{"x": 0.2}``. Text such as ``"y=[1,0]"`` also works.
    n        : grid points (curves 1000, implicit 400 per axis, surface 150 per
               axis, parametric/complex surfaces 100/200 per axis, ODE 1000
               output times) or number of map terms (100).
    method   : scipy ``solve_ivp`` method for ODEs (``RK45``, ``DOP853``,
               ``LSODA``, ``Radau``, ``BDF``).
    view     : ``"heatmap"`` (default) or ``"surface"`` for ``z = f(x, y)``;
               ``"surface"`` (default) or ``"heatmap"`` (domain colouring) for
               complex ``w = f(z)``.
    zlim     : ``"auto"`` (default) hides pole/branch-cut spikes by masking
               values far outside the bulk of a surface; ``(lo, hi)`` sets the
               range; ``None`` disables clipping. Data arrays are never altered.
    component: height of a complex surface: ``abs`` (default), ``real``,
               ``imag`` or ``arg``. Colour is always the complex phase.
    rotate   : 4-D rotation angles for 4-component parametric equations,
               ``{"xw": 0.3, "zw": 0.1}`` (planes xy xz yz xw yw zw).
    projection: ``"perspective"`` (default), ``"orthographic"`` or
               ``"stereographic"`` (unit 3-sphere) for 4-D -> 3-D.
    auto_params: give every unbound non-coordinate symbol (``p``, ``k``...) the
               default value 1 instead of raising; the suggested slider ranges
               are in ``result.meta["auto_params"]``.
    slice    : values for the extra variables of F(x, y, z, w, t) = 0. A scalar
               fixes the variable (hyper-slice); a list draws one isosurface per
               value, coloured by that variable (at most one list).
    seeds    : start points (m, dim) for vector-field streamlines.
    phase, color : for ODE/map systems, pick 2-3 state names for the axes and one
               for the trajectory colour, e.g. ``phase=("x", "y", "z"), color="w"``.
               Systems with 4+ states do this automatically.
    u0, ut0, bc, frames : time-dependent PDE ``u_t = ...`` / ``u_{tt} = ...``
               (1-D or 2-D): initial profile (text in x, y, callable or array),
               initial velocity, boundary condition (``periodic``, ``neumann``,
               ``dirichlet``) and number of stored time frames.
    """
    sources = [equation] if isinstance(equation, str) else list(equation)
    if not sources:
        raise ValueError("equation must not be empty.")
    shown_sources = list(sources)
    if len(sources) == 1 and isinstance(sources[0], str):
        pde_fields = _pde_fields(sources[0])
        if pde_fields:
            sources = [_pde_rewrite(sources[0], pde_fields)]
    parsed = [_parse_equation(s) for s in sources]
    raw_params, raw_initial = parse_assignments(params), parse_assignments(initial)
    names0 = {name for e in parsed for tree in (e.lhs, e.rhs) if tree is not None for name in _ordered_names(tree)}
    has_ode = any(_DERIV_NAME_RE.match(x) for x in names0)
    has_map = any(_MAP_NAME_RE.match(x) for x in names0)
    has_pde = any(_PDE_NAME_RE.match(x) for x in names0)
    # Initial values supplied through ``params`` (e.g. the dashboard's Parameters box).
    if has_ode or has_map:
        unknown_vars = {m.group("v") for x in names0 for m in [(_DERIV_NAME_RE.match(x) or _MAP_NAME_RE.match(x))] if m}
        for key in list(raw_params):
            if re.sub(r"'+$", "", key) in unknown_vars:
                raw_initial.setdefault(key, raw_params.pop(key))
    p = _clean_params(raw_params)
    slice_list: Optional[Tuple[str, List[float]]] = None
    for key_, val_ in (slice or {}).items():
        if isinstance(val_, (list, tuple, np.ndarray)):
            if slice_list is not None:
                raise ValueError("Only one slice variable can be a list of values.")
            vals_ = [float(v) for v in val_]
            if not vals_:
                raise ValueError("A slice list must not be empty.")
            slice_list = (key_, vals_)
            p[key_] = vals_[0]
        else:
            p[key_] = float(val_)
    initial = raw_initial or None
    protected = set(p) | set(_CONSTANTS) | _PROTECTED_WORDS | set(_FUNCS)
    for x in names0:
        m = _DERIV_NAME_RE.match(x) or _MAP_NAME_RE.match(x) or _PDE_NAME_RE.match(x)
        if m:
            protected.add(m.group("v"))
    for e in parsed:  # a plain "name = ..." keeps its name
        if e.lhs is not None and isinstance(e.lhs.body, ast.Name):
            protected.add(e.lhs.body.id)
    split = _split_symbols(parsed, protected)
    names = {name for e in parsed for tree in (e.lhs, e.rhs) if tree is not None for name in _ordered_names(tree)}
    auto: List[Dict[str, float]] = []
    if auto_params:
        bound = set(p) | set(_CONSTANTS) | {"i"}
        for e in parsed:
            for name in _free_vars(e.lhs, e.rhs, skip=set()):
                if (name in bound or _is_pseudo(name) or name in _CANONICAL_INDEP or name in protected - set(_FUNCS)
                        or any(name == (e2.lhs.body.id if e2.lhs is not None and isinstance(e2.lhs.body, ast.Name) else None) for e2 in parsed)):
                    continue
                if name == "n" and has_map:
                    continue
                p[name] = 1.0
                bound.add(name)
                auto.append(_suggest_range(name, 1.0))
    if has_ode and has_map:
        raise ValueError("An equation system cannot mix derivatives (y') with sequence indices (x_n).")
    if has_pde and (has_ode or has_map):
        raise ValueError("A PDE cannot be mixed with ODE derivatives or sequence indices.")
    opts = {"zlim": zlim, "component": component, "rotate": rotate, "projection": projection,
            "slice_list": slice_list, "seeds": seeds}
    if has_pde:
        if len(parsed) != 1:
            raise ValueError("Give one PDE at a time.")
        res = _simulate_pde(parsed[0], p, domain, n, method, u0, ut0, bc, frames)
    elif has_ode:
        res = _simulate_ode(parsed, p, domain, initial, n, method)
    elif has_map:
        res = _simulate_map(parsed, p, initial, n)
    else:
        if len(parsed) != 1:
            raise ValueError(
                "Several independent equations: simulate them one by one, or overlay them with "
                "Simulator().add(...).add(...).plot()."
            )
        res = _simulate_single(parsed[0], p, domain, n, view, opts)
    _apply_phase(res, phase, color)
    res.params = p
    res.meta["auto_params"] = auto
    res.meta["split_symbols"] = split
    res.label = label or (shown_sources[0] if len(shown_sources) == 1 else "; ".join(shown_sources))
    return res


def inspect_equation(equation: Union[str, Sequence[str]], *, params: Union[Mapping[str, Any], str, None] = None) -> Dict[str, Any]:
    """Describe what an equation needs, for building input forms / sliders.

    Returns ``kind`` (or ``None`` with ``error``), ``parameters`` (unbound
    symbols with default/min/max/step), ``initial`` (unknown -> labels of the
    initial values it needs, plus ``suggested``), ``supports_view`` (whether a
    heat-map/surface switch applies), ``sample_points`` (what ``n`` means) and
    ``split_symbols`` (implicit-multiplication rewrites such as ``xy`` -> x*y).
    """
    info: Dict[str, Any] = {"kind": None, "parameters": [], "initial": {}, "supports_view": False,
                            "sample_points": None, "split_symbols": {}, "error": None}
    sources = [equation] if isinstance(equation, str) else list(equation)
    try:
        parsed = [_parse_equation(s) for s in sources]
    except ValueError as exc:
        info["error"] = str(exc)
        return info
    names = {nm for e in parsed for tree in (e.lhs, e.rhs) if tree is not None for nm in _ordered_names(tree)}
    initial: Dict[str, Any] = {}
    if any(_DERIV_NAME_RE.match(x) for x in names):
        orders: Dict[str, int] = {}
        for x in names:
            m = _DERIV_NAME_RE.match(x)
            if m:
                orders[m.group("v")] = max(orders.get(m.group("v"), 0), int(m.group("k")))
        for v, k in orders.items():
            initial[v] = {"labels": [v + "'" * j for j in range(k)], "suggested": [1.0] + [0.0] * (k - 1)}
    elif any(_MAP_NAME_RE.match(x) for x in names):
        lags: Dict[str, int] = {}
        for x in names:
            off = _map_offset(x)
            if off:
                lags[off[0]] = max(lags.get(off[0], 1), 1 - min(off[1], 0))
        for v, k in lags.items():
            initial[v] = {"labels": [f"{v}_{j}" for j in range(k)], "suggested": [0.5] + [0.0] * (k - 1)}
    info["initial"] = initial
    seed = {v: d["suggested"] if len(d["suggested"]) > 1 else d["suggested"][0] for v, d in initial.items()}
    try:
        res = simulate(equation, params=params, initial=seed or None, n=24, auto_params=True)
    except Exception as exc:  # noqa: BLE001 - reported to the caller
        info["error"] = str(exc)
        return info
    info["kind"] = res.kind
    info["parameters"] = res.meta.get("auto_params", [])
    info["supports_view"] = res.kind in ("surface", "complex")
    info["time_dependent"] = res.kind == "pde"
    info["split_symbols"] = res.meta.get("split_symbols", {})
    info["sample_points"] = {
        "surface": "per axis", "implicit": "per axis", "complex": "per axis", "parametric_surface": "per axis",
        "ode": "output times", "map": "terms",
    }.get(res.kind, "along the curve")
    return info


def _free_vars(*trees: Optional[ast.AST], skip: set) -> List[str]:
    out: List[str] = []
    for tree in trees:
        if tree is None:
            continue
        for name in _ordered_names(tree):
            if name not in skip and name not in out:
                out.append(name)
    return out


def _simulate_single(eq: _Eq, params: Dict[str, float], domain: Domain, n: Optional[int], view: Optional[str],
                     opts: Optional[Dict[str, Any]] = None) -> SimulationResult:
    opts = opts or {}
    base = dict(_CONSTANTS)
    base.update(params)
    skip = set(base)
    rhs_vars = _free_vars(eq.rhs, skip=skip)
    lhs_name = eq.lhs.body.id if eq.lhs is not None and isinstance(eq.lhs.body, ast.Name) else None
    if lhs_name is not None and (lhs_name in skip or lhs_name in rhs_vars):
        lhs_name = None  # not a plain "dependent = expression" form
    if lhs_name == "x" and not rhs_vars:
        lhs_name = None  # "x = 3": locate the root rather than plot x against itself
    if view == "implicit":
        lhs_name = None  # force the implicit-curve reading of "y = f(x)"

    if view == "complex" or (lhs_name == "w" and rhs_vars == ["z"]) or \
            (lhs_name == "w" and set(rhs_vars) <= {"z", "i"} and "z" in rhs_vars):
        return _complex(eq, lhs_name or "w", base, skip, domain, n, view, opts)
    if isinstance(eq.rhs.body, ast.Tuple) and (eq.lhs is None or lhs_name is not None):
        nc, nv = len(eq.rhs.body.elts), len(rhs_vars)
        named_3d_field = (
            lhs_name == "F" and nc == 3 and nv == 2 and set(rhs_vars) <= {"x", "y", "z"}
        )
        if view == "field" or (view != "curve" and nc == nv and nc in (2, 3)) or named_3d_field:
            field_vars = rhs_vars
            if named_3d_field:
                missing_axis = ({"x", "y", "z"} - set(rhs_vars)).pop()
                field_vars = [*rhs_vars, missing_axis]
            return _vector_field(eq, field_vars, base, domain, n, opts)
        return _parametric(eq, base, skip, domain, n, opts)
    if eq.lhs is None and len(rhs_vars) == 3 and not isinstance(eq.rhs.body, ast.Tuple):
        return _implicit3d(eq, rhs_vars, base, domain, n, opts)
    if lhs_name in ("r", "rho") and len(rhs_vars) <= 1:
        return _polar(eq, lhs_name, rhs_vars[0] if rhs_vars else "theta", base, domain, n)
    if eq.lhs is None or lhs_name is not None:
        dep = lhs_name or "f"
        if len(rhs_vars) <= 1:
            return _function(eq, dep, rhs_vars[0] if rhs_vars else "x", base, domain, n)
        if len(rhs_vars) == 2:
            return _surface(eq, dep, rhs_vars, base, domain, n, view, opts)
        raise ValueError(
            f"{eq.source!r} has {len(rhs_vars)} free variables {rhs_vars}; fix all but two of them with params=."
        )
    variables = _free_vars(eq.lhs, eq.rhs, skip=skip)
    if len(variables) == 1:
        return _roots(eq, variables[0], base, domain, n)
    if len(variables) == 2:
        if variables == ["y", "x"]:
            variables = ["x", "y"]
        return _implicit(eq, variables, base, domain, n)
    if len(variables) == 3:
        return _implicit3d(eq, variables, base, domain, n, opts)
    if not variables:
        raise ValueError(f"{eq.source!r} contains no variable to solve or plot.")
    hint = ""
    if any(len(k) > 1 for k in (opts.get("_split") or {})):
        hint = " (adjacent letters are read as products)"
    raise ValueError(
        f"{eq.source!r} has {len(variables)} free variables {variables}{hint}; fix the extra ones with "
        "slice={'w': 0.3} (or a list of values to colour isosurfaces by that variable) or params=."
    )


def _residual(eq: _Eq, env: Mapping[str, Any]) -> Any:
    if eq.lhs is None:
        return _evaluate(eq.rhs, env)
    return _evaluate(eq.lhs, env) - _evaluate(eq.rhs, env)


def _function(eq: _Eq, dep: str, var: str, base: Dict[str, float], domain: Domain, n: Optional[int]) -> SimulationResult:
    lo, hi = _range(var, domain, _default_range(var))
    x = np.linspace(lo, hi, int(n or 1000))
    env = dict(base)
    env[var] = x
    y = _as_real(_evaluate(eq.rhs, env), eq.source) * np.ones_like(x)
    y = _break_discontinuities(y)
    return SimulationResult("function", eq.source, {var: x, dep: y}, (var,), meta={"x": var, "y": dep})


def _surface(eq: _Eq, dep: str, vars_: List[str], base: Dict[str, float], domain: Domain, n: Optional[int], view: Optional[str],
             opts: Optional[Dict[str, Any]] = None) -> SimulationResult:
    if view not in (None, "heatmap", "surface"):
        raise ValueError("view must be 'heatmap' or 'surface'.")
    vx, vy = vars_
    n_axis = int(n or 150)
    xs = np.linspace(*_range(vx, domain, _default_range(vx, 2)), n_axis)
    ys = np.linspace(*_range(vy, domain, _default_range(vy, 2)), n_axis)
    X, Y = np.meshgrid(xs, ys)
    env = dict(base)
    env[vx], env[vy] = X, Y
    Z = _as_real(_evaluate(eq.rhs, env), eq.source) * np.ones_like(X)
    Z = np.where(np.isfinite(Z), Z, np.nan)
    return SimulationResult("surface", eq.source, {vx: xs, vy: ys, dep: Z}, (vx, vy),
                            meta={"x": vx, "y": vy, "z": dep, "view": view or "heatmap", "is3d": view == "surface",
                                  "zlim": (opts or {}).get("zlim", "auto")})


def _parametric(eq: _Eq, base: Dict[str, float], skip: set, domain: Domain, n: Optional[int],
                opts: Optional[Dict[str, Any]] = None) -> SimulationResult:
    opts = opts or {}
    comps = eq.rhs.body.elts
    if len(comps) not in (2, 3, 4):
        raise ValueError("A parametric equation needs 2, 3 or 4 components, e.g. (cos t, sin t).")
    variables = _free_vars(eq.rhs, skip=skip)
    if len(variables) == 2 and len(comps) in (3, 4):
        return _parametric_surface(eq, comps, variables, base, domain, n, opts)
    if len(variables) != 1:
        raise ValueError(f"A parametric curve needs exactly one parameter variable (two for a surface); found {variables}.")
    var = variables[0]
    lo, hi = _range(var, domain, (0.0, 2.0 * math.pi))
    t = np.linspace(lo, hi, int(n or 1000))
    env = dict(base)
    env[var] = t
    cols = [_as_real(_evaluate(ast.Expression(c), env), eq.source) * np.ones_like(t) for c in comps]
    cols = [np.where(np.isfinite(c), c, np.nan) for c in cols]
    data: Dict[str, Any] = {var: t, "x": cols[0], "y": cols[1]}
    meta: Dict[str, Any] = {"param": var, "is3d": len(cols) >= 3}
    if len(cols) >= 3:
        data["z"] = cols[2]
    if len(cols) == 4:
        data["w"] = cols[3]
        data.update(_project4(cols, opts))
        meta["nd"] = 4
    return SimulationResult("parametric", eq.source, data, (var,), meta=meta)


def _project4(cols: Sequence[np.ndarray], opts: Mapping[str, Any]) -> Dict[str, np.ndarray]:
    """Rotate in 4-D then project to 3-D: returns px, py, pz and pw (colour)."""
    projection = opts.get("projection", "perspective")
    if projection not in ("perspective", "orthographic", "stereographic"):
        raise ValueError("projection must be 'perspective', 'orthographic' or 'stereographic'.")
    x, y, z, w = rotate_nd(cols, opts.get("rotate"))
    with np.errstate(all="ignore"):
        if projection == "orthographic":
            s = np.ones_like(w)
        elif projection == "stereographic":
            denom = 1.0 - w
            s = np.where(np.abs(denom) > 1e-6, 1.0 / denom, np.nan)
        else:
            radius = float(np.nanmax(np.sqrt(x ** 2 + y ** 2 + z ** 2 + w ** 2))) or 1.0
            s = 2.5 * radius / (2.5 * radius - w)
    return {"px": x * s, "py": y * s, "pz": z * s, "pw": w}


def _parametric_surface(eq: _Eq, comps: Sequence[ast.AST], variables: List[str], base: Dict[str, float],
                        domain: Domain, n: Optional[int], opts: Mapping[str, Any]) -> SimulationResult:
    vu, vv = variables
    k = int(n or 100)
    us = np.linspace(*_range(vu, domain, (0.0, 2.0 * math.pi)), k)
    vs = np.linspace(*_range(vv, domain, (0.0, 2.0 * math.pi)), k)
    U, V = np.meshgrid(us, vs)
    env = dict(base)
    env[vu], env[vv] = U, V
    cols = [_as_real(_evaluate(ast.Expression(c), env), eq.source) * np.ones_like(U) for c in comps]
    cols = [np.where(np.isfinite(c), c, np.nan) for c in cols]
    data: Dict[str, Any] = {vu: us, vv: vs, "x": cols[0], "y": cols[1], "z": cols[2]}
    meta: Dict[str, Any] = {"params": (vu, vv), "is3d": True}
    if len(cols) == 4:
        data["w"] = cols[3]
        data.update(_project4(cols, opts))
        meta["nd"] = 4
    return SimulationResult("parametric_surface", eq.source, data, (vu, vv), meta=meta)


def _complex(eq: _Eq, dep: str, base: Dict[str, float], skip: set, domain: Domain, n: Optional[int],
             view: Optional[str], opts: Mapping[str, Any]) -> SimulationResult:
    """w = f(z) on the complex plane: keeps modulus AND phase (no real()/imag() needed)."""
    if view not in (None, "surface", "heatmap", "complex"):
        raise ValueError("view must be 'surface' or 'heatmap' for a complex function.")
    component = opts.get("component", "abs")
    if component not in ("abs", "real", "imag", "arg"):
        raise ValueError("component must be 'abs', 'real', 'imag' or 'arg'.")
    k = int(n or 200)
    xs = np.linspace(*_range("x", domain, (-2.0, 2.0)), k)
    ys = np.linspace(*_range("y", domain, (-2.0, 2.0)), k)
    X, Y = np.meshgrid(xs, ys)
    env = dict(base)
    env["z"] = X + 1j * Y
    env.setdefault("i", 1j)
    W = np.asarray(_evaluate(eq.rhs, env)) * np.ones_like(X, dtype=complex)
    W = np.where(np.isfinite(W), W, np.nan + 0j)
    shown = "surface" if view in (None, "complex") else view
    return SimulationResult("complex", eq.source,
                            {"x": xs, "y": ys, dep: W, "abs": np.abs(W), "arg": np.angle(W)}, ("z",),
                            meta={"dep": dep, "component": component, "view": shown, "is3d": shown == "surface",
                                  "zlim": opts.get("zlim", "auto")})


def _polar(eq: _Eq, dep: str, var: str, base: Dict[str, float], domain: Domain, n: Optional[int]) -> SimulationResult:
    lo, hi = _range(var, domain, (0.0, 2.0 * math.pi))
    th = np.linspace(lo, hi, int(n or 1000))
    env = dict(base)
    env[var] = th
    r = _as_real(_evaluate(eq.rhs, env), eq.source) * np.ones_like(th)
    r = np.where(np.isfinite(r), r, np.nan)
    return SimulationResult("polar", eq.source, {var: th, "r": r, "x": r * np.cos(th), "y": r * np.sin(th)}, (var,),
                            meta={"theta": var, "aspect": "equal"})


def _roots(eq: _Eq, var: str, base: Dict[str, float], domain: Domain, n: Optional[int]) -> SimulationResult:
    from scipy.optimize import brentq

    lo, hi = _range(var, domain, (-10.0, 10.0))
    x = np.linspace(lo, hi, max(int(n or 4001), 2001))
    env = dict(base)
    env[var] = x
    F = _as_real(_residual(eq, env), eq.source) * np.ones_like(x)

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


def _contour_lines(xs: np.ndarray, ys: np.ndarray, F: np.ndarray) -> List[np.ndarray]:
    from contourpy import contour_generator

    lines = contour_generator(x=xs, y=ys, z=np.ma.masked_invalid(F)).lines(0.0)
    return [np.asarray(seg) for seg in lines if len(seg) > 1]


def _implicit(eq: _Eq, vars_: List[str], base: Dict[str, float], domain: Domain, n: Optional[int]) -> SimulationResult:
    from contourpy import contour_generator

    vx, vy = vars_
    n_axis = int(n or 400)
    xs = np.linspace(*_range(vx, domain, _default_range(vx, 2)), n_axis)
    ys = np.linspace(*_range(vy, domain, _default_range(vy, 2)), n_axis)
    X, Y = np.meshgrid(xs, ys)
    env = dict(base)
    env[vx], env[vy] = X, Y
    F = _as_real(_residual(eq, env), eq.source) * np.ones_like(X)
    F = np.where(np.isfinite(F), F, np.nan)
    lines = _contour_lines(xs, ys, F)
    if not lines:
        warnings.warn(f"No solution curve of {eq.source!r} found in the domain; widen domain=.", stacklevel=3)
    return SimulationResult("implicit", eq.source, {vx: xs, vy: ys, "F": F, "lines": lines}, (vx, vy),
                            meta={"x": vx, "y": vy, "aspect": "equal",
                                  "xlim": (float(xs[0]), float(xs[-1])), "ylim": (float(ys[0]), float(ys[-1]))})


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
    if indeps:
        indep = next(iter(indeps))
    else:  # no d/dt fraction: use the conventional independent symbol that is actually present
        loose = {nm for e in parsed for nm in _free_vars(e.lhs, e.rhs, skip=set(base) | set(dep))
                 if not _is_pseudo(nm)}
        indep = next((c for c in ("t", "x", "s", "tau", "u", "z") if c in loose), "t")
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
# 3-D implicit isosurfaces (marching tetrahedra; numpy only)
# ---------------------------------------------------------------------------

_CUBE = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]])
_TETS = [(0, 5, 1, 6), (0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6)]


def _marching_tets(F: np.ndarray, axes: Sequence[np.ndarray], level: float = 0.0) -> np.ndarray:
    """Triangles (m, 3, 3) of the surface F = level, normals pointing to larger F."""
    nx, ny, nz = F.shape
    I, J, K = (a.ravel() for a in np.meshgrid(np.arange(nx - 1), np.arange(ny - 1), np.arange(nz - 1), indexing="ij"))
    V = np.array([F[I + c[0], J + c[1], K + c[2]] for c in _CUBE])
    P = np.array([np.stack([axes[0][I + c[0]], axes[1][J + c[1]], axes[2][K + c[2]]], axis=-1) for c in _CUBE])
    with np.errstate(invalid="ignore"):
        keep = np.all(np.isfinite(V), axis=0) & (V.max(0) > level) & (V.min(0) <= level)
    V, P = V[:, keep], P[:, keep]
    out: List[np.ndarray] = []

    def edge(pa, va, pb, vb):
        return pa + ((level - va) / (vb - va))[:, None] * (pb - pa)

    for tet in _TETS:
        v, p = V[list(tet)], P[list(tet)]
        ins = v > level
        w = ins.astype(float)
        ref = (w[..., None] * p).sum(0) / np.maximum(w.sum(0), 1.0)[:, None]
        found: List[Tuple[np.ndarray, np.ndarray]] = []
        for k in range(4):
            o = [m for m in range(4) if m != k]
            mask = (ins[k] != ins[o[0]]) & (ins[o[0]] == ins[o[1]]) & (ins[o[0]] == ins[o[2]])
            if mask.any():
                found.append((np.stack([edge(p[k][mask], v[k][mask], p[m][mask], v[m][mask]) for m in o], axis=1), mask))
        for i, j in ((0, 1), (0, 2), (0, 3)):
            a, b = [m for m in range(4) if m not in (i, j)]
            mask = (ins[i] == ins[j]) & (ins[a] == ins[b]) & (ins[i] != ins[a])
            if mask.any():
                def e(q, r):
                    return edge(p[q][mask], v[q][mask], p[r][mask], v[r][mask])
                ia, ib, jb, ja = e(i, a), e(i, b), e(j, b), e(j, a)
                found.append((np.stack([ia, ib, jb], axis=1), mask))
                found.append((np.stack([ia, jb, ja], axis=1), mask))
        for tri, mask in found:
            nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            flip = np.einsum("ij,ij->i", nrm, ref[mask] - tri.mean(1)) < 0
            tri = tri.copy()
            tri[flip] = tri[flip][:, [0, 2, 1]]
            out.append(tri)
    return np.concatenate(out) if out else np.zeros((0, 3, 3))


def _implicit3d(eq: _Eq, variables: List[str], base: Dict[str, float], domain: Domain, n: Optional[int],
                opts: Mapping[str, Any]) -> SimulationResult:
    order = sorted(variables, key=lambda v: "xyz".index(v) if v in "xyz" else 9)
    k = int(n or 40)
    if k < 3:
        raise ValueError("n must be at least 3 per axis for an isosurface.")
    axes = [np.linspace(*_range(v, domain, (-3.0, 3.0)), k) for v in order]
    grids = np.meshgrid(*axes, indexing="ij")
    slice_list = opts.get("slice_list")
    values = slice_list[1] if slice_list else [None]
    surfaces = []
    for value in values:
        env = dict(base)
        if value is not None:
            env[slice_list[0]] = value
        env.update(dict(zip(order, grids)))
        F = _as_real(_residual(eq, env), eq.source) * np.ones_like(grids[0])
        surfaces.append((value, _marching_tets(F, axes)))
    if not any(len(t) for _, t in surfaces):
        warnings.warn(f"No surface of {eq.source!r} found in the domain; widen domain=.", stacklevel=3)
    data: Dict[str, Any] = dict(zip(order, axes))
    data["triangles"] = np.concatenate([t for _, t in surfaces]) if surfaces else np.zeros((0, 3, 3))
    data["surfaces"] = surfaces
    return SimulationResult("implicit3d", eq.source, data, tuple(order),
                            meta={"axes": order, "is3d": True, "slice": slice_list,
                                  "limits": [(float(a[0]), float(a[-1])) for a in axes]})


# ---------------------------------------------------------------------------
# Vector fields with streamlines
# ---------------------------------------------------------------------------

def _vector_field(eq: _Eq, variables: List[str], base: Dict[str, float], domain: Domain, n: Optional[int],
                  opts: Mapping[str, Any]) -> SimulationResult:
    comps = eq.rhs.body.elts
    order = sorted(variables, key=lambda v: "xyz".index(v) if v in "xyz" else 9)
    dim = len(order)
    if len(comps) != dim or dim not in (2, 3):
        raise ValueError("A vector field needs as many components as variables (2 or 3), e.g. (-y, x).")
    ranges = [_range(v, domain, (-2.0, 2.0)) for v in order]
    k = int(n or (15 if dim == 2 else 7))

    def field(Pts: np.ndarray) -> np.ndarray:
        env = dict(base)
        env.update({v: Pts[:, i] for i, v in enumerate(order)})
        cols = [_as_real(_evaluate(ast.Expression(c), env), eq.source) * np.ones(len(Pts)) for c in comps]
        return np.stack(cols, axis=-1)

    axes = [np.linspace(a, b, k) for a, b in ranges]
    pts = np.stack([g.ravel() for g in np.meshgrid(*axes, indexing="ij")], axis=-1)
    vec = field(pts)
    speed = np.linalg.norm(vec, axis=1)
    lo = np.array([r[0] for r in ranges])
    hi = np.array([r[1] for r in ranges])
    seeds = opts.get("seeds")
    if seeds is None:
        m = 6 if dim == 2 else 3
        inner = [np.linspace(a + 0.15 * (b - a), b - 0.15 * (b - a), m) for a, b in ranges]
        seeds = np.stack([g.ravel() for g in np.meshgrid(*inner, indexing="ij")], axis=-1)
    seeds = np.atleast_2d(np.asarray(seeds, dtype=float))
    if seeds.shape[1] != dim:
        raise ValueError(f"seeds must have shape (m, {dim}).")

    h = 0.02 * float(np.min(hi - lo))

    def unit(Q: np.ndarray) -> np.ndarray:
        with np.errstate(all="ignore"):
            V = field(Q)
            s = np.linalg.norm(V, axis=1, keepdims=True)
            return np.where(s > 1e-12, V / s, 0.0)

    def trace(sign: float) -> np.ndarray:
        path = [seeds.copy()]
        cur = seeds.copy()
        alive = np.ones(len(seeds), dtype=bool)
        for _ in range(250):
            step = sign * h
            k1 = unit(cur); k2 = unit(cur + step / 2 * k1); k3 = unit(cur + step / 2 * k2); k4 = unit(cur + step * k3)
            cur = cur + step / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            alive &= np.all(np.isfinite(cur), axis=1) & np.all((cur >= lo) & (cur <= hi), axis=1)
            nxt = cur.copy()
            nxt[~alive] = np.nan
            path.append(nxt)
        return np.stack(path, axis=1)  # (m, steps+1, dim)

    fwd, bwd = trace(1.0), trace(-1.0)
    lines = []
    for i in range(len(seeds)):
        line = np.concatenate([bwd[i][::-1], fwd[i][1:]])
        line = line[np.all(np.isfinite(line), axis=1)]
        if len(line) > 1:
            lines.append(line)
    data: Dict[str, Any] = dict(zip(order, axes))
    data.update({"P": pts, "F": vec, "speed": speed, "lines": lines})
    return SimulationResult("vector_field", eq.source, data, tuple(order),
                            meta={"axes": order, "is3d": dim == 3, "limits": [tuple(map(float, r)) for r in ranges]})


# ---------------------------------------------------------------------------
# N-D phase-space shadows
# ---------------------------------------------------------------------------

def _apply_phase(res: SimulationResult, phase: Optional[Sequence[str]], color: Optional[str]) -> None:
    if res.kind not in ("ode", "map"):
        if phase or color:
            raise ValueError("phase= and color= apply to ODE and map systems only.")
        return
    keys = list(res.meta["states"]) if res.kind == "ode" else list(res.variables)
    if phase:
        axes = [str(a) for a in phase]
        if len(axes) not in (2, 3):
            raise ValueError("phase needs 2 or 3 state names.")
        for a in axes + ([color] if color else []):
            if a not in res.data:
                raise ValueError(f"{a!r} is not a state of this system; choose from {keys}.")
        res.meta["phase_axes"], res.meta["phase_color"] = axes, color
    elif len(keys) >= 4:
        if color and color not in res.data:
            raise ValueError(f"{color!r} is not a state of this system; choose from {keys}.")
        res.meta["phase_axes"], res.meta["phase_color"] = keys[:3], color or keys[3]
    elif color:
        raise ValueError("color= needs phase= (or a system with at least 4 states).")


# ---------------------------------------------------------------------------
# Time-dependent PDEs (method of lines, finite differences)
# ---------------------------------------------------------------------------

_PDE_N = r"[A-Za-z][A-Za-z0-9]*"


def _pde_fields(text: str) -> set:
    """Names that have a time derivative written in PDE notation."""
    out = set()
    for pat in (
        r"\\[dt]?frac\s*\{\s*\\partial(?:\s*\^\s*\{?\d+\}?)?\s*(" + _PDE_N + r")\s*\}\s*\{\s*\\partial\s*t\b",
        r"\\partial\s*_\s*\{?\s*t+\s*\}?(?:\s*\^\s*\{?\d+\}?)?\s*(" + _PDE_N + r")",
        r"\b(" + _PDE_N + r")_\{?\s*t+\s*\}?(?![A-Za-z0-9])",
    ):
        out.update(m.group(1) for m in re.finditer(pat, text))
    return out


def _pde_rewrite(text: str, fields: set) -> str:
    def axes_of(tokens: str) -> str:
        return "".join(m.group(1) * int(m.group(2) or 1)
                       for m in re.finditer(r"\\partial\s*([a-z])(?:\s*\^\s*\{?(\d+)\}?)?", tokens))

    def frac(m: "re.Match[str]") -> str:
        if m.group(2) not in fields:
            return m.group(0)
        return f" {m.group(2)}__D{axes_of(m.group(3))} "

    text = re.sub(r"\\[dt]?frac\s*\{\s*\\partial(?:\s*\^\s*\{?\s*(\d+)\s*\}?)?\s*(" + _PDE_N + r")\s*\}\s*"
                  r"\{((?:\s*\\partial\s*[a-z](?:\s*\^\s*\{?\d+\}?)?)+)\s*\}", frac, text)

    def partial(m: "re.Match[str]") -> str:
        if m.group(3) not in fields:
            return m.group(0)
        ax = m.group(1) * int(m.group(2) or 1) if len(m.group(1)) == 1 else m.group(1)
        return f" {m.group(3)}__D{ax} "

    text = re.sub(r"\\partial\s*_\s*\{?\s*([a-z]+)\s*\}?(?:\s*\^\s*\{?\s*(\d+)\s*\}?)?\s*(" + _PDE_N + r")", partial, text)

    def sub(m: "re.Match[str]") -> str:
        return f" {m.group(1)}__D{m.group(2)} " if m.group(1) in fields else m.group(0)

    text = re.sub(r"\b(" + _PDE_N + r")_\{?\s*([txyz]+)\s*\}?(?![A-Za-z0-9])", sub, text)

    def lap(m: "re.Match[str]") -> str:
        return f" {m.group(1)}__Lap " if m.group(1) in fields else m.group(0)

    text = re.sub(r"\\nabla\s*\^\s*\{?\s*2\s*\}?\s*(" + _PDE_N + r")", lap, text)
    text = re.sub(r"\\Delta\s*(" + _PDE_N + r")", lap, text)
    return text


def _pad_for(u: np.ndarray, axis: int, bc: str) -> np.ndarray:
    widths = [(0, 0)] * u.ndim
    widths[axis] = (1, 1)
    mode = {"periodic": "wrap", "neumann": "edge"}.get(bc)
    return np.pad(u, widths, mode=mode) if mode else np.pad(u, widths, constant_values=0.0)


def _fd(u: np.ndarray, axis: int, h: float, order: int, bc: str) -> np.ndarray:
    def take(a: np.ndarray, lo: int, hi: Optional[int]) -> np.ndarray:
        idx = [slice(None)] * a.ndim
        idx[axis] = slice(lo, hi)
        return a[tuple(idx)]

    while order >= 2:
        p = _pad_for(u, axis, bc)
        u = (take(p, 2, None) - 2.0 * u + take(p, 0, -2)) / h ** 2
        order -= 2
    if order == 1:
        p = _pad_for(u, axis, bc)
        u = (take(p, 2, None) - take(p, 0, -2)) / (2.0 * h)
    return u


def _simulate_pde(eq: _Eq, params: Dict[str, float], domain: Domain, n: Optional[int], method: str,
                  u0: Any, ut0: Any, bc: str, frames: int) -> SimulationResult:
    from scipy.integrate import solve_ivp

    if bc not in ("periodic", "neumann", "dirichlet"):
        raise ValueError("bc must be 'periodic', 'neumann' or 'dirichlet'.")
    if eq.lhs is None:
        raise ValueError("A PDE needs an '=' sign, e.g. u_t = D u_{xx}.")
    base = dict(_CONSTANTS)
    base.update(params)
    pseudo: Dict[str, "re.Match[str]"] = {}
    for tree in (eq.lhs, eq.rhs):
        for name in _ordered_names(tree):
            m = _PDE_NAME_RE.match(name)
            if m:
                pseudo[name] = m
    fields = {m.group("v") for m in pseudo.values()}
    if len(fields) != 1:
        raise ValueError(f"A PDE must involve exactly one unknown field; found {sorted(fields)}.")
    field_name = next(iter(fields))
    t_order = 0
    spatial = set()
    for m in pseudo.values():
        ax = m.group("ax")
        if ax is None:
            continue
        if "t" in ax:
            if set(ax) != {"t"}:
                raise ValueError("Mixed space-time derivatives such as u_{xt} are not supported.")
            t_order = max(t_order, len(ax))
        else:
            spatial |= set(ax)
    if t_order not in (1, 2):
        raise ValueError("Write the time derivative as u_t or u_{tt} (first or second order in time).")
    has_lap = any(m.group("lap") for m in pseudo.values())
    dims = [d for d in "xyz" if d in spatial]
    if has_lap:
        wanted = ["x", "y"] if (isinstance(domain, Mapping) and "y" in domain and "x" in domain) else ["x"]
        dims = sorted(set(dims) | (set(wanted) if not dims else set(dims)), key="xyz".index)
    if not dims:
        dims = ["x"]
    if len(dims) > 2:
        raise ValueError("PDEs in one or two space dimensions are supported.")
    top = f"{field_name}__D{'t' * t_order}"
    k = int(n or (128 if len(dims) == 1 else 64))
    lo_hi = [_range(d, domain, (-5.0, 5.0)) for d in dims]
    coords = [np.linspace(a, b, k) for a, b in lo_hi]
    hs = [float(c[1] - c[0]) for c in coords]
    grids = np.meshgrid(*coords, indexing="ij")
    shape = grids[0].shape
    t0, t1 = _range("t", domain if isinstance(domain, Mapping) else None, (0.0, 2.0))
    known = set(base) | set(dims) | {"t", field_name} | set(pseudo)
    for tree in (eq.lhs, eq.rhs):
        for name in _ordered_names(tree):
            if name not in known:
                raise ValueError(f"Unknown symbol {name!r} in {eq.source!r}: give it a value with params={{{name!r}: ...}}.")

    def initial(spec: Any, default: Optional[float], what: str) -> np.ndarray:
        if spec is None:
            if default is None:
                raise ValueError(f"A PDE needs an initial profile: pass {what}='exp(-x^2)' (text in {', '.join(dims)}), "
                                 "a callable, or an array.")
            return np.full(shape, default)
        if isinstance(spec, str):
            tree = _to_tree(_prepare(spec)[0], spec)
            env = dict(base)
            env.update(dict(zip(dims, grids)))
            return _as_real(_evaluate(tree, env), spec) * np.ones(shape)
        if callable(spec):
            return np.asarray(spec(*grids), dtype=float) * np.ones(shape)
        arr = np.asarray(spec, dtype=float)
        return np.broadcast_to(arr, shape).copy()

    U0 = initial(u0, None, "u0")
    V0 = initial(ut0, 0.0, "ut0") if t_order == 2 else None
    need = {nm for nm in pseudo if nm != top}

    def derivative(u: np.ndarray, m: "re.Match[str]") -> np.ndarray:
        if m.group("lap"):
            return sum(_fd(u, i, hs[i], 2, bc) for i in range(len(dims)))
        out = u
        for d in set(m.group("ax")):
            if d not in dims:
                raise ValueError(f"Derivative along {d!r}, which is not a space variable of this problem.")
            out = _fd(out, dims.index(d), hs[dims.index(d)], m.group("ax").count(d), bc)
        return out

    explicit = isinstance(eq.lhs.body, ast.Name) and eq.lhs.body.id == top and top not in set(_ordered_names(eq.rhs))

    def accel(t: float, u: np.ndarray, v: Optional[np.ndarray]) -> np.ndarray:
        env = dict(base)
        env.update(dict(zip(dims, grids)))
        env["t"] = np.float64(t)
        env[field_name] = u
        for nm in need:
            m = pseudo[nm]
            env[nm] = v if (m.group("ax") == "t" and v is not None) else derivative(u, m)
        if explicit:
            return _evaluate(eq.rhs, env) * np.ones(shape)
        env[top] = np.zeros(shape)
        r0 = _residual(eq, env)
        env[top] = np.ones(shape)
        r1 = _residual(eq, env)
        return -r0 / (r1 - r0)

    def freeze(d: np.ndarray) -> np.ndarray:
        if bc == "dirichlet":
            d = d.copy()
            for ax in range(d.ndim):
                idx = [slice(None)] * d.ndim
                for edge in (0, -1):
                    idx[ax] = edge
                    d[tuple(idx)] = 0.0
        return d

    size = U0.size
    if t_order == 1:
        def rhs(t: float, y: np.ndarray) -> np.ndarray:
            return freeze(accel(t, y.reshape(shape), None)).ravel()
        y0 = U0.ravel()
    else:
        def rhs(t: float, y: np.ndarray) -> np.ndarray:
            u, v = y[:size].reshape(shape), y[size:].reshape(shape)
            return np.concatenate([freeze(v).ravel(), freeze(accel(t, u, v)).ravel()])
        y0 = np.concatenate([U0.ravel(), V0.ravel()])
    nt = max(int(frames), 2)
    ts = np.linspace(t0, t1, nt)
    with np.errstate(all="ignore"):
        sol = solve_ivp(rhs, (t0, t1), y0, t_eval=ts, method=method, rtol=1e-6, atol=1e-8)
    if not sol.success:
        raise RuntimeError(f"PDE integration failed: {sol.message}")
    U = sol.y[:size].T.reshape((nt,) + shape)
    data: Dict[str, Any] = {"t": sol.t}
    data.update(dict(zip(dims, coords)))
    data[field_name] = U
    return SimulationResult("pde", eq.source, data, tuple(dims),
                            meta={"field": field_name, "dims": dims, "bc": bc, "time_order": t_order, "is3d": False})


# ---------------------------------------------------------------------------
# morph(): continuously deform one equation into another
# ---------------------------------------------------------------------------

def morph(equation_a: str, equation_b: str, t: float = 0.5, **options: Any) -> SimulationResult:
    """The equation "(1 - t)*A + t*B": watch one equation turn into another.

    ``t = 0`` is A and ``t = 1`` is B. Works for functions, polar and
    parametric curves, implicit curves (the *fields* F_A and F_B are blended, so
    a circle slides through ellipses into a parabola), surfaces and complex
    functions. A function ``y = f(x)`` can be morphed into an implicit curve.
    ``options`` are those of :func:`simulate` (give both the same ``domain``).
    """
    t = float(t)
    if not 0.0 <= t <= 1.0:
        raise ValueError("t must be between 0 and 1.")
    ra, rb = _morph_pair(equation_a, equation_b, options)
    return _blend(ra, rb, t, f"{equation_a}  →  {equation_b}   (t = {t:.2f})")


def _morph_pair(a: str, b: str, options: Mapping[str, Any]) -> Tuple[SimulationResult, SimulationResult]:
    ra, rb = simulate(a, **options), simulate(b, **options)
    if ra.kind != rb.kind:
        pair = {ra.kind, rb.kind}
        if pair == {"function", "implicit"}:
            opts = dict(options)
            opts["view"] = "implicit"
            if ra.kind == "function":
                ra = simulate(a, **opts)
            else:
                rb = simulate(b, **opts)
        else:
            raise ValueError(f"Cannot morph a {ra.kind} into a {rb.kind}; use two equations of the same kind.")
    if ra.kind not in ("function", "polar", "parametric", "surface", "complex", "implicit"):
        raise ValueError(f"morph does not support {ra.kind} equations.")
    return ra, rb


def _blend(ra: SimulationResult, rb: SimulationResult, t: float, label: str) -> SimulationResult:
    kind, da, db = ra.kind, dict(ra.data), rb.data
    mix = lambda a, b: (1.0 - t) * np.asarray(a) + t * np.asarray(b)  # noqa: E731
    try:
        if kind == "function":
            da[ra.meta["y"]] = mix(da[ra.meta["y"]], db[rb.meta["y"]])
        elif kind == "polar":
            da["r"] = mix(da["r"], db["r"])
            th = da[ra.meta["theta"]]
            da["x"], da["y"] = da["r"] * np.cos(th), da["r"] * np.sin(th)
        elif kind == "parametric":
            for key in ("x", "y", "z"):
                if key in da:
                    da[key] = mix(da[key], db[key])
        elif kind == "surface":
            da[ra.meta["z"]] = mix(da[ra.meta["z"]], db[rb.meta["z"]])
        elif kind == "complex":
            da[ra.meta["dep"]] = mix(da[ra.meta["dep"]], db[rb.meta["dep"]])
            W = da[ra.meta["dep"]]
            da["abs"], da["arg"] = np.abs(W), np.angle(W)
        elif kind == "implicit":
            da["F"] = mix(da["F"], db["F"])
            xs, ys = da[ra.meta["x"]], da[ra.meta["y"]]
            da["lines"] = _contour_lines(xs, ys, da["F"])
    except (ValueError, KeyError) as exc:
        raise ValueError("Both equations need the same sampling (give the same domain= and n=).") from exc
    return SimulationResult(kind, ra.equation, da, ra.variables, params=dict(ra.params),
                            meta=dict(ra.meta), label=label)


def animate_morph(equation_a: str, equation_b: str, *, frames: int = 40, path: Optional[str] = None,
                  fps: int = 15, **options: Any) -> Any:
    """Animate :func:`morph` from A to B (axis limits fixed across frames)."""
    from matplotlib.animation import FuncAnimation, PillowWriter

    plt = _plt()
    ra, rb = _morph_pair(equation_a, equation_b, options)
    ts = np.linspace(0.0, 1.0, max(int(frames), 2))
    results = [_blend(ra, rb, float(x), f"t = {x:.2f}") for x in ts]
    is3d = bool(ra.meta.get("is3d"))
    if is3d:
        fig = plt.figure(figsize=(6.4, 4.8))
        ax = fig.add_subplot(111, projection="3d")
        limits = None
    else:
        scratch_fig, scratch = plt.subplots()
        for r in (results[0], results[-1]):
            _draw_primary(r, scratch, overlay=True)
        limits = (scratch.get_xlim(), scratch.get_ylim())
        plt.close(scratch_fig)
        fig, ax = plt.subplots(figsize=(6.4, 4.6))

    def update(i: int) -> None:
        ax.clear()
        _draw_primary(results[i], ax, title=f"{_short(equation_a, 24)} → {_short(equation_b, 24)}   t = {ts[i]:.2f}")
        if limits:
            ax.set_xlim(*limits[0])
            ax.set_ylim(*limits[1])

    anim = FuncAnimation(fig, update, frames=len(ts), interval=1000.0 / fps)
    if path:
        if str(path).lower().endswith(".gif"):
            anim.save(path, writer=PillowWriter(fps=fps))
        else:
            anim.save(path, fps=fps)
    return anim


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


def _zclip(Z: np.ndarray, spec: Any) -> Tuple[np.ndarray, Optional[Tuple[float, float]]]:
    """Mask values outside the requested/automatic range (never edits res.data)."""
    if spec is None or spec is False:
        return Z, None
    lim = _clip_range(np.asarray(Z, dtype=float).ravel()) if spec == "auto" else (float(spec[0]), float(spec[1]))
    if lim is None:
        return Z, None
    with np.errstate(invalid="ignore"):
        return np.where((Z >= lim[0]) & (Z <= lim[1]), Z, np.nan), lim


def _phase_colors(arg: np.ndarray) -> np.ndarray:
    from matplotlib import colors as mcolors
    hsv = np.stack([(np.nan_to_num(arg) + np.pi) / (2 * np.pi), np.full(arg.shape, 0.85), np.full(arg.shape, 0.95)], axis=-1)
    return mcolors.hsv_to_rgb(hsv)


def _secondary_view(res: SimulationResult) -> Optional[str]:
    if res.meta.get("phase_axes"):
        return f"phasend{len(res.meta['phase_axes'])}"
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
        if res.meta.get("nd") == 4:
            from mpl_toolkits.mplot3d.art3d import Line3DCollection
            pts = np.stack([d["px"], d["py"], d["pz"]], axis=-1)
            segs = np.stack([pts[:-1], pts[1:]], axis=1)
            lc = Line3DCollection(segs, cmap="viridis", linewidth=1.6)
            lc.set_array(0.5 * (d["pw"][:-1] + d["pw"][1:]))
            ax.add_collection3d(lc)
            for setter, key in ((ax.set_xlim, "px"), (ax.set_ylim, "py"), (ax.set_zlim, "pz")):
                lo, hi = np.nanmin(d[key]), np.nanmax(d[key])
                setter(lo - 0.05 * ((hi - lo) or 1.0), hi + 0.05 * ((hi - lo) or 1.0))
            ax.figure.colorbar(lc, ax=ax, label="w", shrink=0.7)
            ax.set_zlabel("z")
        elif res.meta["is3d"]:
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
        Zc, lim = _zclip(d[vz], res.meta.get("zlim", "auto"))
        if res.meta["view"] == "surface":
            ax.plot_surface(X, Y, Zc, cmap="viridis", linewidth=0, antialiased=True)
            if lim:
                ax.set_zlim(*lim)
            ax.set_zlabel(vz)
        else:
            mesh = ax.pcolormesh(X, Y, Zc, shading="auto", cmap="viridis",
                                 vmin=lim[0] if lim else None, vmax=lim[1] if lim else None)
            ax.figure.colorbar(mesh, ax=ax, label=vz)
        ax.set_xlabel(vx)
        ax.set_ylabel(vy)
    elif kind == "parametric_surface":
        if res.meta.get("nd") == 4:
            X, Y, Z, C = d["px"], d["py"], d["pz"], d["pw"]
        else:
            X, Y, Z, C = d["x"], d["y"], d["z"], d["z"]
        lo, hi = np.nanmin(C), np.nanmax(C)
        from matplotlib import cm
        face = cm.viridis((C - lo) / ((hi - lo) or 1.0))
        ax.plot_surface(X, Y, Z, facecolors=face, linewidth=0, antialiased=True, shade=False)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")
        if res.meta.get("nd") == 4:
            ax.set_title(_short(title if title is not None else res.label or res.equation) + "  (4-D shadow, colour = w)", fontsize=10)
            return
    elif kind == "complex":
        W, dep = d[res.meta["dep"]], res.meta["dep"]
        arg = d["arg"]
        if res.meta["view"] == "surface":
            comp = {"abs": d["abs"], "real": W.real, "imag": W.imag, "arg": arg}[res.meta["component"]]
            Zc, lim = _zclip(comp, res.meta.get("zlim", "auto"))
            X, Y = np.meshgrid(d["x"], d["y"])
            ax.plot_surface(X, Y, Zc, facecolors=_phase_colors(arg), linewidth=0, antialiased=True, shade=False)
            if lim:
                ax.set_zlim(*lim)
            ax.set_zlabel(f"{res.meta['component']}({dep})")
        else:  # domain colouring: hue = phase, brightness cycles with log|w|
            from matplotlib import colors as mcolors
            hsv = np.stack([(np.nan_to_num(arg) + np.pi) / (2 * np.pi), np.full(arg.shape, 0.9),
                            0.55 + 0.45 * ((np.log2(np.nan_to_num(d["abs"], nan=1.0) + 1e-300)) % 1.0)], axis=-1)
            ax.imshow(mcolors.hsv_to_rgb(hsv), origin="lower", extent=(d["x"][0], d["x"][-1], d["y"][0], d["y"][-1]),
                      aspect="equal")
        ax.set_xlabel("Re z")
        ax.set_ylabel("Im z")
    elif kind == "implicit3d":
        _draw_implicit3d(res, ax)
        if not overlay:
            ax.set_title(_short(title if title is not None else (res.label or res.equation)), fontsize=10)
        return
    elif kind == "vector_field":
        _draw_field(res, ax)
        if not overlay:
            ax.set_title(_short(title if title is not None else (res.label or res.equation)), fontsize=10)
        return
    elif kind == "pde":
        _draw_pde(res, ax)
        ax.set_title(_short(title if title is not None else (res.label or res.equation)), fontsize=10)
        return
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
        if kind == "implicit" and not overlay and "xlim" in res.meta:
            ax.set_xlim(*res.meta["xlim"])
            ax.set_ylim(*res.meta["ylim"])
        ax.set_aspect("equal", adjustable="box")
    if not overlay and not res.meta.get("is3d") and kind != "surface":
        ax.grid(True, alpha=0.3)
    if title is not None or not overlay:
        ax.set_title(_short(title if title is not None else (res.label or res.equation)), fontsize=10)


def _draw_implicit3d(res: SimulationResult, ax: Any) -> None:
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from matplotlib import cm

    light = np.array([0.4, 0.3, 0.85])
    light /= np.linalg.norm(light)
    sl = res.meta.get("slice")
    vals = [v for v, _ in res.data["surfaces"]]
    for value, tri in res.data["surfaces"]:
        if not len(tri):
            continue
        if sl and len(vals) > 1:
            span = (max(vals) - min(vals)) or 1.0
            base_rgb = np.array(cm.viridis((value - min(vals)) / span)[:3])
        else:
            base_rgb = np.array([0.12, 0.47, 0.71])
        nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-300)
        shade = 0.35 + 0.65 * np.abs(nrm @ light)
        rgba = np.concatenate([np.clip(shade[:, None] * base_rgb[None, :], 0, 1), np.full((len(tri), 1), 0.9)], axis=1)
        ax.add_collection3d(Poly3DCollection(tri, facecolors=rgba, edgecolors="none"))
    for setter, lim in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), res.meta["limits"]):
        setter(*lim)
    for setter, name in zip((ax.set_xlabel, ax.set_ylabel, ax.set_zlabel), res.meta["axes"]):
        setter(name)
    try:
        ax.set_box_aspect((1, 1, 1))
    except AttributeError:  # pragma: no cover - very old matplotlib
        pass
    if sl and len(vals) > 1:
        sm = cm.ScalarMappable(cmap="viridis")
        sm.set_array(np.array(vals))
        ax.figure.colorbar(sm, ax=ax, label=sl[0], shrink=0.7)


def _draw_field(res: SimulationResult, ax: Any) -> None:
    d = res.data
    P, F, sp = d["P"], d["F"], d["speed"]
    names = res.meta["axes"]
    if len(names) == 2:
        q = ax.quiver(P[:, 0], P[:, 1], F[:, 0], F[:, 1], sp, cmap="viridis", angles="xy")
        ax.figure.colorbar(q, ax=ax, label="|F|", shrink=0.8)
        for line in d["lines"]:
            ax.plot(line[:, 0], line[:, 1], color="0.25", lw=0.8)
        ax.set_xlim(*res.meta["limits"][0])
        ax.set_ylim(*res.meta["limits"][1])
        ax.set_xlabel(names[0])
        ax.set_ylabel(names[1])
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.3)
    else:
        step = min((hi - lo) / 7 for lo, hi in res.meta["limits"])
        ax.quiver(P[:, 0], P[:, 1], P[:, 2], F[:, 0], F[:, 1], F[:, 2], length=0.7 * step, normalize=True,
                  color="0.55", linewidth=0.6)
        from mpl_toolkits.mplot3d.art3d import Line3DCollection
        for line in d["lines"]:
            ax.plot(line[:, 0], line[:, 1], line[:, 2], color="C3", lw=1.0)
        for setter, lim in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), res.meta["limits"]):
            setter(*lim)
        for setter, name in zip((ax.set_xlabel, ax.set_ylabel, ax.set_zlabel), names):
            setter(name)


def _draw_pde(res: SimulationResult, ax: Any, frame: Optional[int] = None) -> None:
    d, dims, fld = res.data, res.meta["dims"], res.meta["field"]
    U, ts = d[fld], d["t"]
    if len(dims) == 1:
        from matplotlib import cm
        picks = np.unique(np.linspace(0, len(ts) - 1, 6).astype(int)) if frame is None else [frame]
        for j, i in enumerate(picks):
            ax.plot(d[dims[0]], U[i], color=cm.viridis(j / max(len(picks) - 1, 1)), label=f"t = {ts[i]:.3g}")
        ax.set_xlabel(dims[0])
        ax.set_ylabel(fld)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
    else:
        i = len(ts) - 1 if frame is None else frame
        mesh = ax.pcolormesh(d[dims[0]], d[dims[1]], U[i].T, shading="auto", cmap="viridis",
                             vmin=float(np.nanmin(U)), vmax=float(np.nanmax(U)))
        ax.figure.colorbar(mesh, ax=ax, label=f"{fld}  (t = {ts[i]:.3g})")
        ax.set_xlabel(dims[0])
        ax.set_ylabel(dims[1])
        ax.set_aspect("equal", adjustable="box")


def _animate_pde(res: SimulationResult, path: Optional[str], fps: int) -> Any:
    from matplotlib.animation import FuncAnimation, PillowWriter

    plt = _plt()
    d, dims, fld = res.data, res.meta["dims"], res.meta["field"]
    U, ts = d[fld], d["t"]
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    lo, hi = float(np.nanmin(U)), float(np.nanmax(U))
    pad = 0.05 * ((hi - lo) or 1.0)
    if len(dims) == 1:
        (line,) = ax.plot(d[dims[0]], U[0])
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xlabel(dims[0])
        ax.set_ylabel(fld)
        ax.grid(True, alpha=0.3)

        def update(i: int) -> None:
            line.set_ydata(U[i])
            ax.set_title(f"{_short(res.label or res.equation, 50)}   t = {ts[i]:.3g}", fontsize=10)
    else:
        mesh = ax.pcolormesh(d[dims[0]], d[dims[1]], U[0].T, shading="auto", cmap="viridis", vmin=lo, vmax=hi)
        fig.colorbar(mesh, ax=ax, label=fld)
        ax.set_aspect("equal", adjustable="box")

        def update(i: int) -> None:
            mesh.set_array(U[i].T.ravel())
            ax.set_title(f"{_short(res.label or res.equation, 50)}   t = {ts[i]:.3g}", fontsize=10)

    anim = FuncAnimation(fig, update, frames=len(ts), interval=1000.0 / fps)
    if path:
        if str(path).lower().endswith(".gif"):
            anim.save(path, writer=PillowWriter(fps=fps))
        else:
            anim.save(path, fps=fps)
    return anim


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
    elif view in ("phasend2", "phasend3"):
        axes, col = res.meta["phase_axes"], res.meta["phase_color"]
        arrs = [d[a] for a in axes]
        cname = col or ("n" if res.kind == "map" else res.meta["indep"])
        cvals = d[cname]
        if res.kind == "ode":
            pts = np.stack(arrs, axis=-1)
            segs = np.stack([pts[:-1], pts[1:]], axis=1)
            if len(axes) == 3:
                from mpl_toolkits.mplot3d.art3d import Line3DCollection
                lc = Line3DCollection(segs, cmap="viridis", linewidth=1.0)
                ax.add_collection3d(lc)
                for setter, arr in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), arrs):
                    lo, hi = np.nanmin(arr), np.nanmax(arr)
                    setter(lo - 0.05 * ((hi - lo) or 1.0), hi + 0.05 * ((hi - lo) or 1.0))
            else:
                from matplotlib.collections import LineCollection
                lc = LineCollection(segs, cmap="viridis", linewidth=1.2)
                ax.add_collection(lc)
                ax.autoscale()
            lc.set_array(0.5 * (np.asarray(cvals)[:-1] + np.asarray(cvals)[1:]))
            mappable = lc
        else:
            mappable = ax.scatter(*arrs, c=cvals, s=6, cmap="viridis")
        ax.figure.colorbar(mappable, ax=ax, label=cname, shrink=0.8)
        ax.set_xlabel(axes[0])
        ax.set_ylabel(axes[1])
        if len(axes) == 3:
            ax.set_zlabel(axes[2])
        ax.set_title(f"{len(axes)}-D shadow, colour = {cname}", fontsize=10)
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
    ax2 = fig.add_subplot(1, 2, 2, projection="3d" if view in ("phase3d", "phasend3") else None)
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
                ax.set_aspect("equal", adjustable="datalim")  # overlays: keep every curve visible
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
        if str(path).lower().endswith(".gif"):
            anim.save(path, writer=PillowWriter(fps=fps))
        else:
            anim.save(path, fps=fps)
    return anim
