"""
tests/test_equations_vs_reference.py

Checks every built-in PDE residual against an INDEPENDENT reference
implementation of the equation it claims to be.

Why this exists
---------------
The older tiers in test_pde_residual.py feed the residuals either the zero
field, a constant equilibrium, or one hand-picked exact solution, with
float32 and atol=1e-2.  A residual passes those if it is right *for that
one solution*: a wrong coefficient on a term that happens to vanish for the
chosen solution, a swapped axis, a missing term, or a wrong power all slip
through.

Method
------
For each equation:

1. Pick GENERIC smooth fields (sums of sines/cosines with random wave
   vectors and phases, shifted positive where the equation needs it), so no
   term of the equation is zero or degenerate, and NON-DEFAULT parameters,
   so a ignored/mis-wired parameter shows up.
2. Write the equation down once, symbolically, with sympy, straight from
   the physics (see the ``ref`` function of each case).  sympy's exact
   differentiation shares no code with the library's autodiff.
3. Evaluate the library residual (float64, real backend autodiff) and the
   reference at random points and compare.

Comparison rule
---------------
A residual is "LHS - RHS" and the same equation can be written with either
sign (``-Δu - f`` vs ``Δu + f``), or, for complex equations, times a unit
phase (the library's Dirac residual is ``-i * (iħψ_t - Hψ)``).  So each
residual component is compared to the reference after fitting ONE scalar
``s`` per component, and ``s`` must be +-1 (+-i for complex equations):
a convention is accepted, a wrong or missing term or a wrong factor is not.

The tolerance is 1e-8 relative in float64.

Meta-test
---------
``test_every_parameter_is_actually_tested`` perturbs each numeric parameter
of the reference by 10% and requires the comparison to FAIL, which proves
the check is sensitive to every parameter rather than vacuously passing.

Known issues
------------
Cases whose library implementation disagrees with the textbook equation are
marked ``xfail(strict=True)`` with the reason; ``strict`` means the suite
goes red the day the library is fixed so the marker gets removed.  Where the
library matches the form its own docstring states, a companion
``doc_ref`` check pins that down so the rest of the equation stays covered.

Backend
-------
Runs on JAX by default (float64), or torch with PHYSAI_REF_BACKEND=torch.
Only the JAX path has been executed by the author of this file.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pytest

sp = pytest.importorskip("sympy")

# ---------------------------------------------------------------------------
# Backend selection (float64 everywhere)
# ---------------------------------------------------------------------------


def _select_backend():
    wanted = os.environ.get("PHYSAI_REF_BACKEND")
    names = [wanted] if wanted else ["jax", "torch"]
    for name in names:
        try:
            if name == "jax":
                import jax

                jax.config.update("jax_enable_x64", True)
                from physai.backends import get_backend

                return "jax", get_backend("jax", enable_x64=True)
            if name == "torch":
                import torch

                torch.set_default_dtype(torch.float64)
                from physai.backends import get_backend

                return "torch", get_backend("torch", device="cpu")
        except Exception:  # pragma: no cover - environment dependent
            continue
    pytest.skip("needs jax or torch to run the residuals", allow_module_level=True)


BACKEND_NAME, B = _select_backend()


def to_tensor(arr: np.ndarray):
    """float64 tensor on the selected backend (B.tensor would default to float32)."""
    if BACKEND_NAME == "jax":
        import jax.numpy as jnp

        return jnp.asarray(arr, dtype=jnp.float64)
    import torch

    return torch.as_tensor(arr, dtype=torch.float64)


_LAMBDIFY_MODULE = {"jax": "jax", "torch": "torch"}[BACKEND_NAME]

from physai.core.auto_optimizer import get_pde_meta
from physai.core.pde_residual import PDE_REGISTRY, build_residual  # noqa: E402

TOL = 1e-8          # relative, float64
MIN_NORM = 1e-2     # a reference component this small would make a check vacuous
N_POINTS = 12

# ---------------------------------------------------------------------------
# Symbols, generic fields, small calculus helpers
# ---------------------------------------------------------------------------

x, y, z, t = sp.symbols("x y z t", real=True)
I = sp.I
_counter = [100]


def gen(coords: Sequence[Any], base: float = 0.0, amp: float = 1.0, kmax: float = 1.1):
    """Generic smooth field: base + three plane-wave-like terms (deterministic)."""
    _counter[0] += 1
    r = np.random.default_rng(_counter[0])
    e = sp.Float(base)
    for j in range(3):
        k = r.uniform(-kmax, kmax, len(coords))
        ph = r.uniform(0, 2 * np.pi)
        arg = sum(sp.Float(float(ki)) * c for ki, c in zip(k, coords)) + sp.Float(float(ph))
        term = sp.sin(arg) if j % 2 == 0 else sp.cos(arg)
        e = e + sp.Float(float(amp * r.uniform(0.4, 1.0))) * term
    return e


def pos(coords, lo=1.5):
    """Strictly positive generic field (>= lo)."""
    return gen(coords, base=lo + 1.5, amp=0.5)


def D(f, *v):
    return sp.diff(f, *v)


def lap(f, X):
    return sum(sp.diff(f, c, 2) for c in X)


def grad(f, X):
    return [sp.diff(f, c) for c in X]


def div(vec, X):
    return sum(sp.diff(vi, c) for vi, c in zip(vec, X))


# ---------------------------------------------------------------------------
# Case description
# ---------------------------------------------------------------------------


@dataclass
class Case:
    key: str                                   # registry name
    coords: Tuple[Any, ...]                    # point columns, in order
    fields: List[Any]                          # model outputs (sympy), library order
    params: Dict[str, Any]                     # constructor kwargs (numbers / lists)
    ref: Callable[[Dict[str, Any]], List[Any]]  # params -> reference residual list
    kind: str = "real"                         # "real" | "complex"
    # constructor callbacks: name -> (kind, sympy expr(s)); built per backend
    callbacks: Dict[str, Tuple[str, Any]] = field(default_factory=dict)
    lo: float = 0.2
    hi: float = 1.4
    tag: str = ""
    known_issue: Optional[str] = None          # xfail reason
    xfail_strict: bool = True
    doc_ref: Optional[Callable[[Dict[str, Any]], List[Any]]] = None
    rtol: float = TOL
    atol_abs: float = 0.0                      # extra absolute slack (documented regularisers)
    skip_meta: Tuple[str, ...] = ()            # params exempt from the sensitivity meta-test

    @property
    def id(self) -> str:
        return self.key + (f"[{self.tag}]" if self.tag else "")


CASES: List[Case] = []


def case(fn):
    CASES.append(fn())
    return fn


def _points(c: Case, n: int = N_POINTS, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform(c.lo, c.hi, size=(n, len(c.coords)))


# ---------------------------------------------------------------------------
# Building backend callables / model from sympy
# ---------------------------------------------------------------------------


def _lam(args, expr):
    return sp.lambdify(args, expr, modules=_LAMBDIFY_MODULE)


def make_model(coords, fields):
    fs = [_lam(coords, f) for f in fields]

    def model(X):
        cols = [X[..., i] for i in range(len(coords))]
        return B.stack([f(*cols) + 0.0 * cols[0] for f in fs], axis=-1)

    return model


def make_callback(kind: str, coords, expr):
    if kind == "scalar":            # f(points) -> (...,)
        f = _lam(coords, expr)
        return lambda P: f(*[P[..., i] for i in range(len(coords))]) + 0.0 * P[..., 0]
    if kind == "vector":            # f(points) -> (..., len(expr))
        fs = [_lam(coords, e) for e in expr]
        return lambda P: B.stack(
            [f(*[P[..., i] for i in range(len(coords))]) + 0.0 * P[..., 0] for f in fs], axis=-1
        )
    if kind == "of_u":              # f(u) -> same shape as u ; expr is (symbol, expression)
        s, e = expr
        f = _lam([s], e)
        return lambda u: f(u)
    raise ValueError(kind)


def library_residual(c: Case, params: Dict[str, Any], pts: np.ndarray) -> np.ndarray:
    kwargs = dict(params)
    for name, (kind, expr) in c.callbacks.items():
        kwargs[name] = make_callback(kind, c.coords, expr)
    res = build_residual(c.key, B, **kwargs)
    out = res(make_model(c.coords, c.fields), to_tensor(pts))
    return np.asarray(out.detach() if hasattr(out, "detach") else out)


def reference_residual(c: Case, params: Dict[str, Any], pts: np.ndarray) -> List[np.ndarray]:
    exprs = c.ref(params) if params is not None else c.ref(c.params)
    out = []
    for e in exprs:
        f = sp.lambdify(c.coords, e, modules="numpy")
        val = f(*[pts[:, i] for i in range(len(c.coords))])
        out.append(np.asarray(val, dtype=complex if c.kind == "complex" else float) + 0 * pts[:, 0])
    return out


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------

_REAL_UNITS = (1.0, -1.0)
_COMPLEX_UNITS = (1.0, -1.0, 1j, -1j)
SCALES: Dict[str, List[Any]] = {}   # case id -> fitted convention per component (for reporting)


def compare(lib: np.ndarray, ref: List[np.ndarray], kind: str, rtol: float, atol_abs: float = 0.0):
    """Return (ok, message, scales).  One scalar per component, restricted to units."""
    ncomp = len(ref)
    if kind == "complex":
        if lib.shape[-1] != 2 * ncomp:
            return False, f"library returned {lib.shape[-1]} components, expected {2 * ncomp}", []
        libc = [lib[:, 2 * j] + 1j * lib[:, 2 * j + 1] for j in range(ncomp)]
        units = _COMPLEX_UNITS
    else:
        if lib.ndim == 1:
            lib = lib[:, None]
        if lib.shape[-1] != ncomp:
            return False, f"library returned {lib.shape[-1]} components, expected {ncomp}", []
        libc = [lib[:, j] for j in range(ncomp)]
        units = _REAL_UNITS
    scales, msgs = [], []
    ok = True
    for j, (l, r) in enumerate(zip(libc, ref)):
        nr = np.linalg.norm(r)
        if nr / math.sqrt(len(r)) < MIN_NORM:
            return False, f"component {j}: reference is ~0 ({nr:.2e}); check would be vacuous", []
        s = np.vdot(r, l) / np.vdot(r, r)
        s_unit = min(units, key=lambda u: abs(s - u))
        err = np.linalg.norm(l - s_unit * r) / nr
        err_free = np.linalg.norm(l - s * r) / nr
        scales.append(s_unit if abs(s - s_unit) < 1e-6 else s)
        if abs(s - s_unit) > 1e-6 or err > rtol + atol_abs / nr:
            ok = False
            msgs.append(
                f"component {j}: fitted scale s={s:.6g}, rel err vs s*ref={err_free:.2e}, "
                f"vs unit-scale ref={err:.2e}"
            )
    return ok, "; ".join(msgs), scales


def run_case(c: Case, ref_fn=None, params=None, seed=7):
    params = c.params if params is None else params
    pts = _points(c, seed=seed)
    lib = library_residual(c, c.params, pts)
    saved = c.ref
    try:
        if ref_fn is not None:
            c.ref = ref_fn
        ref = reference_residual(c, params, pts)
    finally:
        c.ref = saved
    return compare(lib, ref, c.kind, c.rtol, c.atol_abs)


# ===========================================================================
# THE EQUATIONS
# Each reference is written from the textbook/physics form of the equation.
# ===========================================================================

# ----------------------------- Maxwell --------------------------------------

_MX = {"c": 1.3, "eps0": 0.8, "eps_r": 1.7, "mu_r": 1.2, "sigma": 0.6}


def _maxwell_case(key, slots, coords, params, rows, callbacks=()):
    """``rows(E, B, P, rho, J)`` returns the textbook residuals; absent fields are zero."""
    fields = [gen(coords) for _ in slots]
    rho = gen(coords)
    J = [gen(coords) for _ in range(3)]
    full = [sp.Integer(0)] * 6
    for slot, expr in zip(slots, fields):
        full[slot] = expr
    extra = {"rho_fn": ("scalar", rho), "J_fn": ("vector", J)}
    return Case(key, coords, fields, dict(params), lambda P: rows(full[:3], full[3:], P, rho, J),
                callbacks={name: extra[name] for name in callbacks})


def _maxwell_rows(E, B, P, rho, J):
    """All eight first-order equations in a linear medium."""
    X = (x, y, z)
    eps = P["eps0"] * P["eps_r"]
    v2 = P["c"] ** 2 / (P["eps_r"] * P["mu_r"])

    def rot(F):
        return [D(F[2], y) - D(F[1], z), D(F[0], z) - D(F[2], x), D(F[1], x) - D(F[0], y)]

    gauss = sum(D(E[i], X[i]) for i in range(3)) - rho / eps
    ampere = [D(E[i], t) - v2 * rot(B)[i] + (J[i] + P["sigma"] * E[i]) / eps for i in range(3)]
    divb = sum(D(B[i], X[i]) for i in range(3))
    faraday = [D(B[i], t) + rot(E)[i] for i in range(3)]
    return gauss, ampere, divb, faraday


@case
def _maxwell():
    def rows(*a):
        g, amp, db, far = _maxwell_rows(*a)
        return [g, *amp, db, *far]
    return _maxwell_case("maxwell", range(6), (x, y, z, t), _MX, rows, ("rho_fn", "J_fn"))


@case
def _maxwell_te():
    def rows(*a):
        g, amp, _, far = _maxwell_rows(*a)
        return [g, amp[0], amp[1], far[2]]
    return _maxwell_case("maxwell_te", (0, 1, 5), (x, y, t), _MX, rows, ("rho_fn", "J_fn"))


@case
def _maxwell_tm():
    def rows(*a):
        _, amp, db, far = _maxwell_rows(*a)
        return [amp[2], db, far[0], far[1]]
    return _maxwell_case("maxwell_tm", (2, 3, 4), (x, y, t), _MX, rows, ("J_fn",))


@case
def _maxwell_1d():
    def rows(*a):
        _, amp, _, far = _maxwell_rows(*a)
        return [amp[1], far[2]]
    return _maxwell_case("maxwell_1d", (1, 5), (x, t), _MX, rows, ("J_fn",))


@case
def _maxwell_electrostatic():
    def rows(E, B, P, rho, J):
        X = (x, y, z)
        gauss = sum(D(E[i], X[i]) for i in range(3)) - rho / (P["eps0"] * P["eps_r"])
        return [gauss, D(E[2], y) - D(E[1], z), D(E[0], z) - D(E[2], x), D(E[1], x) - D(E[0], y)]
    return _maxwell_case("maxwell_electrostatic", (0, 1, 2), (x, y, z),
                         {"eps0": 0.8, "eps_r": 1.7}, rows, ("rho_fn",))


@case
def _maxwell_magnetostatic():
    def rows(E, B, P, rho, J):
        X = (x, y, z)
        mu = P["mu_r"] / (P["eps0"] * P["c"] ** 2)
        rot = [D(B[2], y) - D(B[1], z), D(B[0], z) - D(B[2], x), D(B[1], x) - D(B[0], y)]
        return [sum(D(B[i], X[i]) for i in range(3)), *[rot[i] - mu * J[i] for i in range(3)]]
    return _maxwell_case("maxwell_magnetostatic", (3, 4, 5), (x, y, z),
                         {"c": 1.3, "eps0": 0.8, "mu_r": 1.2}, rows, ("J_fn",))


# ----------------------------- elliptic ------------------------------------


@case
def _poisson():
    X = (x, y, z)
    u, f = gen(X), gen(X)
    return Case("poisson", X, [u], {}, lambda P: [-lap(u, X) - f], callbacks={"source_fn": ("scalar", f)})


@case
def _helmholtz():
    X = (x, y, z)
    u, f = gen(X), gen(X)
    return Case("helmholtz", X, [u], {"k": 1.7}, lambda P: [lap(u, X) + P["k"] ** 2 * u - f],
                callbacks={"source_fn": ("scalar", f)})


@case
def _darcy():
    X = (x, y)
    u, K, f = gen(X), pos(X, 0.5), gen(X)
    return Case("darcy", X, [u], {},
                lambda P: [-div([K * g for g in grad(u, X)], X) - f],
                callbacks={"permeability_fn": ("scalar", K), "source_fn": ("scalar", f)})


@case
def _biharmonic():
    X = (x, y, z)
    u, f = gen(X), gen(X)
    return Case("biharmonic", X, [u], {}, lambda P: [lap(lap(u, X), X) - f],
                callbacks={"source_fn": ("scalar", f)})


@case
def _biharmonic_steady():
    X = (x, y)
    u, f = gen(X), gen(X)
    return Case("biharmonic_steady", X, [u], {},
                lambda P: [D(u, x, 4) + 2 * D(u, x, 2, y, 2) + D(u, y, 4) - f],
                callbacks={"source_fn": ("scalar", f)})


@case
def _eikonal():
    X = (x, y)
    u = 0.9 * x - 0.7 * y + 0.2 * gen(X)       # |grad u| stays well away from 0
    f = pos(X, 0.5)
    # the library smooths the norm: sqrt(|g|^2 + 1e-8), a documented-in-code regulariser
    return Case("eikonal", X, [u], {}, lambda P: [sp.sqrt(sum(g ** 2 for g in grad(u, X))) - f],
                callbacks={"speed_fn": ("scalar", f)}, atol_abs=2e-7)


@case
def _euler_tricomi():
    X = (x, y)
    u = gen(X)
    return Case("euler_tricomi", X, [u], {}, lambda P: [D(u, y, 2) - x * D(u, x, 2)], lo=-1.0, hi=1.0)


# ----------------------------- Stokes / Brinkman ----------------------------


@case
def _stokes():
    X = (x, y)
    u, v, p = gen(X), gen(X), gen(X)
    f1, f2 = gen(X), gen(X)
    return Case("stokes", X, [u, v, p], {"mu": 1.9},
                lambda P: [-P["mu"] * lap(u, X) + D(p, x) - f1,
                           -P["mu"] * lap(v, X) + D(p, y) - f2,
                           D(u, x) + D(v, y)],
                callbacks={"body_force": ("vector", [f1, f2])})


@case
def _brinkman():
    X = (x, y)
    u, v, p = gen(X), gen(X), gen(X)
    # -mu_eff lap(u) + (mu/K) u + grad p = 0, div u = 0   (darcy_coeff = mu/K)
    return Case("brinkman_darcy", X, [u, v, p], {"mu_eff": 0.37, "darcy_coeff": 4.3},
                lambda P: [-P["mu_eff"] * lap(u, X) + P["darcy_coeff"] * u + D(p, x),
                           -P["mu_eff"] * lap(v, X) + P["darcy_coeff"] * v + D(p, y),
                           D(u, x) + D(v, y)])


# ----------------------------- parabolic ------------------------------------


@case
def _heat():
    X = (x, y, t)
    u, f = gen(X), gen(X)
    return Case("heat", X, [u], {"alpha": 0.73},
                lambda P: [D(u, t) - P["alpha"] * lap(u, (x, y)) - f],
                callbacks={"source_fn": ("scalar", f)})


@case
def _reaction_diffusion_default():
    X = (x, y, t)
    u = gen(X, base=0.5, amp=0.3)
    return Case("reaction_diffusion", X, [u], {"D": 0.31},          # default R(u) = u(1-u)
                lambda P: [D(u, t) - P["D"] * lap(u, (x, y)) - u * (1 - u)], tag="default R")


@case
def _reaction_diffusion_custom():
    X = (x, y, t)
    u = gen(X)
    s = sp.Symbol("s")
    R = s ** 3 - 0.4 * s
    return Case("reaction_diffusion", X, [u], {"D": 0.31},
                lambda P: [D(u, t) - P["D"] * lap(u, (x, y)) - (u ** 3 - 0.4 * u)],
                callbacks={"reaction_fn": ("of_u", (s, R))}, tag="custom R")


@case
def _fisher_kpp():
    X = (x, y, t)
    u = gen(X, base=0.5, amp=0.3)
    return Case("fisher_kpp", X, [u], {"D": 0.27, "r": 1.3},
                lambda P: [D(u, t) - P["D"] * lap(u, (x, y)) - P["r"] * u * (1 - u)])


@case
def _allen_cahn():
    X = (x, t)
    u = gen(X)
    return Case("allen_cahn", X, [u], {"epsilon": 0.41},
                lambda P: [D(u, t) - P["epsilon"] ** 2 * D(u, x, 2) - u * (1 - u ** 2)])


@case
def _cahn_hilliard():
    X = (x, t)
    u, w = gen(X), gen(X)
    # mu = -eps^2 u_xx + u^3 - u ;  u_t = mu_xx
    return Case("cahn_hilliard", X, [u, w], {"epsilon": 0.41},
                lambda P: [D(u, t) - D(w, x, 2),
                           w - (-P["epsilon"] ** 2 * D(u, x, 2) + u ** 3 - u)])


@case
def _cahn_hilliard_2d():
    X = (x, y, t)
    c, mu = gen(X), gen(X)
    return Case("cahn_hilliard_2d", X, [c, mu], {"gamma": 0.23},
                lambda P: [D(c, t) - lap(mu, (x, y)),
                           mu - (c ** 3 - c - P["gamma"] * lap(c, (x, y)))])


@case
def _porous_medium():
    X = (x, y, t)
    u = pos(X)
    return Case("porous_medium", X, [u], {"m": 2.7},
                lambda P: [D(u, t) - lap(u ** P["m"], (x, y))])


@case
def _phase_field_crystal():
    X = (x, y, t)
    phi = gen(X)
    # Standard PFC (Elder-Grant): phi_t = lap[ (-eps + (1+lap)^2) phi + phi^3 ]
    def ref(P):
        L = lambda f: lap(f, (x, y))
        inner = -P["epsilon"] * phi + (phi + 2 * L(phi) + L(L(phi))) + phi ** 3
        return [D(phi, t) - L(inner)]

    return Case("phase_field_crystal", X, [phi], {"epsilon": 0.37}, ref)


@case
def _swift_hohenberg():
    X = (x, y, t)
    u = gen(X)
    # u_t = r u - (1+lap)^2 u - u^3
    def ref(P):
        L = lambda f: lap(f, (x, y))
        return [D(u, t) - (P["r"] * u - (u + 2 * L(u) + L(L(u))) - u ** 3)]
    return Case("swift_hohenberg", X, [u], {"r": 0.43}, ref)


@case
def _gray_scott():
    X = (x, y, t)
    u, v = gen(X, base=0.5, amp=0.3), gen(X, base=0.5, amp=0.3)
    return Case("gray_scott", X, [u, v], {"D_u": 0.16, "D_v": 0.08, "F": 0.041, "k": 0.067},
                lambda P: [D(u, t) - (P["D_u"] * lap(u, (x, y)) - u * v ** 2 + P["F"] * (1 - u)),
                           D(v, t) - (P["D_v"] * lap(v, (x, y)) + u * v ** 2 - (P["F"] + P["k"]) * v)])


@case
def _gierer_meinhardt():
    X = (x, y, t)
    a, i_ = pos(X, 0.8), pos(X, 0.8)
    # the library guards the division as a^2 / (i + 1e-6): <= 1e-6/min(i) ~ 7e-7 relative, so allow 2e-6
    return Case("gierer_meinhardt", X, [a, i_],
                {"D_a": 0.021, "D_i": 0.43, "mu_a": 0.031, "mu_i": 0.052, "rho_a": 0.0071},
                lambda P: [D(a, t) - (P["D_a"] * lap(a, (x, y)) + a ** 2 / i_ - P["mu_a"] * a + P["rho_a"]),
                           D(i_, t) - (P["D_i"] * lap(i_, (x, y)) + a ** 2 - P["mu_i"] * i_)], rtol=2e-6)


@case
def _fitzhugh_nagumo():
    X = (x, y, t)
    v, w = gen(X), gen(X)
    # documented (non-dimensional) form:  v_t = Dv lap v + v - v^3 - w + I ;  w_t = Dw lap w + a v - b w
    return Case("fitzhugh_nagumo", X, [v, w],
                {"D_v": 0.9, "D_w": 0.2, "a": 0.55, "b": 0.83, "I": 0.35},
                lambda P: [D(v, t) - (P["D_v"] * lap(v, (x, y)) + v - v ** 3 - w + P["I"]),
                           D(w, t) - (P["D_w"] * lap(w, (x, y)) + P["a"] * v - P["b"] * w)],
                tag="documented form")


@case
def _perona_malik():
    X = (x, y, t)
    u = gen(X)
    def ref(P):
        g = grad(u, (x, y))
        c = sp.exp(-sum(gi ** 2 for gi in g) / P["K"] ** 2)
        return [D(u, t) - div([c * gi for gi in g], (x, y))]
    return Case("perona_malik", X, [u], {"K": 0.9}, ref)


@case
def _dendritic():
    X = (x, y, z, t)
    phi, T = gen(X, base=0.5, amp=0.2), gen(X)
    # documented form (Kobayashi-type phase field, simplified closure m(T) = atan(K T))
    return Case("dendritic_solidification", X, [phi, T], {"epsilon": 0.37, "K": 1.3},
                lambda P: [D(phi, t) - P["epsilon"] ** 2 * lap(phi, (x, y, z))
                           - phi * (1 - phi) * (phi - sp.Rational(1, 2) + sp.atan(P["K"] * T)),
                           D(T, t) - lap(T, (x, y, z)) - P["K"] * D(phi, t)],
                tag="documented form")


# ----------------------------- wave-type ------------------------------------


@case
def _wave():
    X = (x, y, t)
    u, f = gen(X), gen(X)
    return Case("wave", X, [u], {"c": 1.37}, lambda P: [D(u, t, 2) - P["c"] ** 2 * lap(u, (x, y)) - f],
                callbacks={"source_fn": ("scalar", f)})


@case
def _viscous_wave():
    X = (x, y, t)
    u = gen(X)
    return Case("viscous_wave", X, [u], {"c": 1.37, "nu": 0.29},
                lambda P: [D(u, t, 2) - P["c"] ** 2 * lap(u, (x, y)) - P["nu"] * lap(D(u, t), (x, y))])


@case
def _klein_gordon():
    X = (x, y, t)
    u, f = gen(X), gen(X)
    return Case("klein_gordon", X, [u], {"c": 1.37, "m": 0.83},
                lambda P: [D(u, t, 2) - P["c"] ** 2 * lap(u, (x, y)) + P["m"] ** 2 * u - f],
                callbacks={"source_fn": ("scalar", f)})


@case
def _klein_gordon_nl():
    X = (x, y, t)
    u = gen(X)
    return Case("klein_gordon_nonlinear_2d", X, [u], {"m": 0.83, "gamma": 0.47},
                lambda P: [D(u, t, 2) - lap(u, (x, y)) + P["m"] ** 2 * u + P["gamma"] * u ** 3])


@case
def _sine_gordon():
    X = (x, y, t)
    u = gen(X)
    return Case("sine_gordon_2d", X, [u], {}, lambda P: [D(u, t, 2) - lap(u, (x, y)) + sp.sin(u)])


@case
def _phonon():
    X = (x, t)
    u = gen(X)
    # Taylor-expand the discrete chain  m u_tt = K (u(x+a) - 2u + u(x-a))  in a:
    #   (u(x+a)-2u+u(x-a)) = a^2 u_xx + a^4/12 u_xxxx + O(a^6)
    def ref(P):
        K_over_m = P["spring_constant"] / P["mass"]
        a = P["lattice_spacing"]
        return [D(u, t, 2) - K_over_m * (a ** 2 * D(u, x, 2) + a ** 4 / 12 * D(u, x, 4))]
    return Case("phonon", X, [u], {"mass": 1.3, "spring_constant": 2.1, "lattice_spacing": 0.6}, ref)


# ----------------------------- transport / dispersive -----------------------


@case
def _advection():
    X = (x, y, t)
    u = gen(X)
    # velocities exactly representable in float32 (see the precision case below for why)
    return Case("advection", X, [u], {"velocity": [0.75, -1.25]},
                lambda P: [D(u, t) + P["velocity"][0] * D(u, x) + P["velocity"][1] * D(u, y)])


@case
def _advection_precision():
    X = (x, y, t)
    u = gen(X)
    return Case("advection", X, [u], {"velocity": [0.8, -1.3]},
                lambda P: [D(u, t) + P["velocity"][0] * D(u, x) + P["velocity"][1] * D(u, y)],
                tag="float64 velocity")


@case
def _burgers():
    X = (x, t)
    u = gen(X)
    return Case("burgers", X, [u], {"nu": 0.19}, lambda P: [D(u, t) + u * D(u, x) - P["nu"] * D(u, x, 2)])


@case
def _burgers_2d():
    X = (x, y, t)
    u, v = gen(X), gen(X)
    return Case("burgers_2d", X, [u, v], {"nu": 0.19},
                lambda P: [D(u, t) + u * D(u, x) + v * D(u, y) - P["nu"] * lap(u, (x, y)),
                           D(v, t) + u * D(v, x) + v * D(v, y) - P["nu"] * lap(v, (x, y))])


@case
def _kdv():
    X = (x, t)
    u = gen(X)
    return Case("kdv", X, [u], {}, lambda P: [D(u, t) + 6 * u * D(u, x) + D(u, x, 3)])


@case
def _ks():
    X = (x, t)
    u = gen(X)
    return Case("kuramoto_sivashinsky", X, [u], {"alpha": 0.93, "beta": 1.21},
                lambda P: [D(u, t) + u * D(u, x) + P["alpha"] * D(u, x, 2) + P["beta"] * D(u, x, 4)])


@case
def _kp():
    X = (x, y, t)
    u = gen(X)
    return Case("kadomtsev_petviashvili", X, [u], {"lam": -0.7},
                lambda P: [D(D(u, t) + 6 * u * D(u, x) + D(u, x, 3), x) + P["lam"] * D(u, y, 2)])


@case
def _boussinesq_wave():
    X = (x, t)
    u = gen(X)
    # Boussinesq (Hirota) form: u_tt - u_xx - 3 (u^2)_xx - u_xxxx = 0
    return Case("boussinesq_wave", X, [u], {},
                lambda P: [D(u, t, 2) - D(u, x, 2) - 3 * D(u ** 2, x, 2) - D(u, x, 4)])


@case
def _rlw():
    X = (x, t)
    u = gen(X)
    return Case("regularised_long_wave", X, [u], {"mu": 0.37},
                lambda P: [D(u, t) + D(u, x) + u * D(u, x) - P["mu"] * D(u, x, 2, t)])


# ----------------------------- fluids ---------------------------------------


@case
def _navier_stokes():
    X = (x, y, t)
    u, v, p = gen(X), gen(X), gen(X)
    S = (x, y)
    return Case("navier_stokes", X, [u, v, p], {"rho": 1.3, "mu": 0.27},
                lambda P: [P["rho"] * (D(u, t) + u * D(u, x) + v * D(u, y)) + D(p, x) - P["mu"] * lap(u, S),
                           P["rho"] * (D(v, t) + u * D(v, x) + v * D(v, y)) + D(p, y) - P["mu"] * lap(v, S),
                           D(u, x) + D(v, y)])


@case
def _euler():
    X = (x, t)
    rho, u, E = pos(X, 0.8), gen(X, amp=0.4), pos(X, 3.0)
    def ref(P):
        g = P["gamma"]
        p = (g - 1) * (E - rho * u ** 2 / 2)
        return [D(rho, t) + D(rho * u, x),
                D(rho * u, t) + D(rho * u ** 2 + p, x),
                D(E, t) + D(u * (E + p), x)]
    return Case("euler", X, [rho, u, E], {"gamma": 1.67}, ref)


@case
def _shallow_water():
    X = (x, y, t)
    h, u, v = pos(X, 1.0), gen(X), gen(X)
    return Case("shallow_water_2d", X, [h, u, v], {"g": 7.3},
                lambda P: [D(h, t) + u * D(h, x) + v * D(h, y) + h * (D(u, x) + D(v, y)),
                           D(u, t) + u * D(u, x) + v * D(u, y) + P["g"] * D(h, x),
                           D(v, t) + u * D(v, x) + v * D(v, y) + P["g"] * D(h, y)])


@case
def _boussinesq_convection():
    X = (x, y, t)
    u, v, p, T = gen(X), gen(X), gen(X), gen(X)
    S = (x, y)
    # Rayleigh-Benard, scaled by d, d^2/kappa, kappa/d, Delta T:
    #   u_t + u.grad u = -grad p + Pr lap u + Ra Pr T e_y ;  div u = 0 ;  T_t + u.grad T = lap T
    return Case("boussinesq_convection", X, [u, v, p, T], {"Pr": 0.83, "Ra": 7.9},
                lambda P: [D(u, t) + u * D(u, x) + v * D(u, y) + D(p, x) - P["Pr"] * lap(u, S),
                           D(v, t) + u * D(v, x) + v * D(v, y) + D(p, y) - P["Pr"] * lap(v, S)
                           - P["Ra"] * P["Pr"] * T,
                           D(u, x) + D(v, y),
                           D(T, t) + u * D(T, x) + v * D(T, y) - lap(T, S)])


def _relativistic_fields(c_light):
    """h > 0 and a subluminal velocity.  The library takes u = c*tanh(model[1]) (not model[1]
    itself), so we hand it atanh(u/c) to make the physical velocity exactly u."""
    X = (x, t)
    h = pos(X, 1.0)
    u = c_light * sp.Rational(3, 5) * sp.sin(0.9 * x - 0.6 * t + 0.4)
    raw = sp.atanh(u / c_light)
    return X, h, u, raw


def _rel_energy_momentum(h, u, c, p):
    """Textbook relativistic perfect fluid, T^{mu nu} = h u^mu u^nu / c^2 - p g^{mu nu}  (h = e + p):
    energy density T^00 = gamma^2 h - p, energy flux gamma^2 h u, momentum density gamma^2 h u / c^2,
    momentum flux gamma^2 h u^2 / c^2 + p."""
    g2 = 1 / (1 - u ** 2 / c ** 2)
    return [D(g2 * h - p, t) + D(g2 * h * u, x),
            D(g2 * h * u / c ** 2, t) + D(g2 * h * u ** 2 / c ** 2 + p, x)]


@case
def _relativistic_fluid():
    X, h, u, raw = _relativistic_fields(1.0)
    # The equation of state is a closure the library states (p = 0.333 h); we take it as given and test the
    # conservation-law STRUCTURE, which is textbook.
    ref = lambda P: _rel_energy_momentum(h, u, P["speed_of_light"], sp.Float(0.333) * h)
    return Case("relativistic_fluid", X, [h, raw], {"speed_of_light": 1.0}, ref, tag="c=1")


@case
def _relativistic_fluid_c():
    X, h, u, raw = _relativistic_fields(3.0)
    ref = lambda P: _rel_energy_momentum(h, u, P["speed_of_light"], sp.Float(0.333) * h)
    return Case("relativistic_fluid", X, [h, raw], {"speed_of_light": 3.0}, ref, tag="c=3")


@case
def _quantum_relativistic_fluid():
    X, h, u, raw = _relativistic_fields(1.0)
    hbar, m = 0.9, 1.3
    # Bohm potential Q = -(hbar^2/2m) (sqrt h)_xx / sqrt h, entering the pressure: p_tot = h/3 + Q
    h_s = sp.sqrt(h ** 2 + sp.Float(1e-6))  # the library's smooth |h|
    def ref(P):
        Q = -(P["hbar"] ** 2 / (2 * P["mass"])) * D(sp.sqrt(h_s), x, 2) / sp.sqrt(h_s)
        return _rel_energy_momentum(h_s, u, P["speed_of_light"], sp.Float(0.333) * h_s + Q)
    return Case("quantum_relativistic_fluid", X, [h, raw],
                {"speed_of_light": 1.0, "mass": m, "hbar": hbar}, ref)


@case
def _fermi_gas_m1():
    X = (x, t)
    n, u = pos(X, 0.8), gen(X, amp=0.5)
    n_s = sp.sqrt(n ** 2 + sp.Float(1e-6))  # the library's smooth |n|
    def ref(P):
        K = (P["hbar"] ** 2 / (5 * P["mass"])) * (6 * sp.pi ** 2 / P["spin_degeneracy"]) ** sp.Rational(2, 3)
        pr = K * n_s ** sp.Rational(5, 3)          # P = (2/5) n E_F ; E_F = hbar^2/(2m) (6 pi^2 n/g_s)^(2/3)
        # n_t + (n u)_x = 0 ;  m n (u_t + u u_x) = -P_x  ->  (n u)_t + (n u^2 + P/m)_x = 0
        return [D(n_s, t) + D(n_s * u, x), D(n_s * u, t) + D(n_s * u ** 2 + pr / P["mass"], x)]
    return Case("fermi_gas", X, [n, u], {"mass": 1.0, "hbar": 0.8, "spin_degeneracy": 2.0}, ref, tag="m=1")


@case
def _fermi_gas_m():
    X = (x, t)
    n, u = pos(X, 0.8), gen(X, amp=0.5)
    n_s = sp.sqrt(n ** 2 + sp.Float(1e-6))  # the library's smooth |n|
    def ref(P):
        K = (P["hbar"] ** 2 / (5 * P["mass"])) * (6 * sp.pi ** 2 / P["spin_degeneracy"]) ** sp.Rational(2, 3)
        pr = K * n_s ** sp.Rational(5, 3)
        return [D(n_s, t) + D(n_s * u, x), D(n_s * u, t) + D(n_s * u ** 2 + pr / P["mass"], x)]
    return Case("fermi_gas", X, [n, u], {"mass": 1.7, "hbar": 0.8, "spin_degeneracy": 2.0}, ref, tag="m=1.7")


# ----------------------------- quantum / complex ----------------------------


def _psi(coords):
    U, V = gen(coords), gen(coords)
    return U, V, U + I * V


@case
def _schrodinger():
    X = (x, y, t)
    U, V, psi = _psi(X)
    Vp = gen((x, y), base=0.5)
    return Case("schrodinger", X, [U, V], {"hbar": 0.83, "mass": 1.41},
                lambda P: [I * P["hbar"] * D(psi, t) + P["hbar"] ** 2 / (2 * P["mass"]) * lap(psi, (x, y)) - Vp * psi],
                kind="complex", callbacks={"potential_fn": ("scalar", Vp)})


@case
def _nls():
    X = (x, y, t)
    U, V, psi = _psi(X)
    return Case("nls", X, [U, V], {"hbar": 0.83, "mass": 1.41, "g": 0.77},
                lambda P: [I * P["hbar"] * D(psi, t) + P["hbar"] ** 2 / (2 * P["mass"]) * lap(psi, (x, y))
                           - P["g"] * (U ** 2 + V ** 2) * psi], kind="complex")


@case
def _nlse_2d():
    X = (x, y, t)
    U, V, psi = _psi(X)
    return Case("nlse_2d", X, [U, V], {"beta": 0.77},
                lambda P: [I * D(psi, t) + lap(psi, (x, y)) + P["beta"] * (U ** 2 + V ** 2) * psi], kind="complex")


@case
def _cgle():
    X = (x, y, t)
    U, V, psi = _psi(X)
    return Case("complex_ginzburg_landau_2d", X, [U, V], {"c1": 0.53, "c3": -0.71},
                lambda P: [D(psi, t) - (psi + (1 + I * P["c1"]) * lap(psi, (x, y))
                                         - (1 + I * P["c3"]) * (U ** 2 + V ** 2) * psi)], kind="complex")


@case
def _rkl():
    X = (x, t)
    U, V, psi = _psi(X)
    # documented form: i psi_t + alpha psi_xx + beta |psi|^2 psi + i gamma psi_xxx = 0
    return Case("radhakrishnan_kundu_lakshmanan", X, [U, V], {"alpha": 0.53, "beta": 0.77, "gamma": 0.21},
                lambda P: [I * D(psi, t) + P["alpha"] * D(psi, x, 2) + P["beta"] * (U ** 2 + V ** 2) * psi
                           + I * P["gamma"] * D(psi, x, 3)], kind="complex", tag="documented form")


@case
def _gpe_default_trap():
    X = (x, y, t)
    U, V, psi = _psi(X)
    def ref(P):
        trap = P["mass"] * P["trap_omega"] ** 2 * (x ** 2 + y ** 2) / 2
        return [I * P["hbar"] * D(psi, t) + P["hbar"] ** 2 / (2 * P["mass"]) * lap(psi, (x, y))
                - trap * psi - P["interaction_g"] * (U ** 2 + V ** 2) * psi]
    return Case("bose_einstein", X, [U, V],
                {"mass": 1.3, "hbar": 0.83, "interaction_g": 0.77, "trap_omega": 1.9}, ref,
                kind="complex", tag="harmonic trap")


@case
def _gpe_custom_trap():
    X = (x, y, t)
    U, V, psi = _psi(X)
    Vt = gen((x, y), base=0.5)
    def ref(P):
        return [I * P["hbar"] * D(psi, t) + P["hbar"] ** 2 / (2 * P["mass"]) * lap(psi, (x, y))
                - Vt * psi - P["interaction_g"] * (U ** 2 + V ** 2) * psi]
    return Case("bose_einstein", X, [U, V], {"mass": 1.3, "hbar": 0.83, "interaction_g": 0.77}, ref,
                kind="complex", callbacks={"trap_fn": ("scalar", Vt)}, tag="custom trap")


# Dirac: the equation is i hbar psi_t = (-i hbar c alpha.grad + beta m c^2) psi.  alpha/beta are a choice of
# representation; we use the ones the library documents and assert they satisfy the Clifford algebra.
_sx = sp.Matrix([[0, 1], [1, 0]])
_sy = sp.Matrix([[0, -I], [I, 0]])
_sz = sp.Matrix([[1, 0], [0, -1]])


def _dirac_matrices(nsp):
    if nsp < 3:
        return [_sx, _sy][:nsp], _sz
    zero = sp.zeros(2)

    def blk(a, b, c, d):
        return sp.Matrix(sp.BlockMatrix([[a, b], [c, d]]))

    alphas = [blk(zero, s, s, zero) for s in (_sx, _sy, _sz)]
    beta = blk(sp.eye(2), zero, zero, -sp.eye(2))
    return alphas, beta


@pytest.mark.parametrize("nsp", [1, 2, 3])
def test_dirac_reference_matrices_are_a_valid_representation(nsp):
    alphas, beta = _dirac_matrices(nsp)
    n = beta.shape[0]
    for i, a in enumerate(alphas):
        assert a * beta + beta * a == sp.zeros(n)
        for j, a2 in enumerate(alphas):
            assert a * a2 + a2 * a == (2 * sp.eye(n) if i == j else sp.zeros(n))
    assert beta * beta == sp.eye(n)


def _dirac_case(nsp):
    S = (x, y, z)[:nsp]
    X = S + (t,)
    ncomp = 4 if nsp == 3 else 2
    comps = [(gen(X), gen(X)) for _ in range(ncomp)]
    fields = [f for pair in comps for f in pair]
    psi = sp.Matrix([a + I * b for a, b in comps])
    alphas, beta = _dirac_matrices(nsp)

    def ref(P):
        hb, c, m = P["hbar"], P["speed_of_light"], P["mass"]
        H = sp.zeros(ncomp, 1)
        for a, s in zip(alphas, S):
            H += -I * hb * c * a * psi.diff(s)
        H += beta * m * c ** 2 * psi
        lhs = I * hb * psi.diff(t)
        return list(lhs - H)

    return Case("dirac", X, fields, {"mass": 1.3, "speed_of_light": 1.7, "hbar": 0.83}, ref,
                kind="complex", tag=f"{nsp}+1D")


for _n in (1, 2, 3):
    CASES.append(_dirac_case(_n))


# ----------------------------- stochastic / finance / semiconductor ---------


@case
def _fokker_planck():
    X = (x, y, t)
    p = gen(X)
    A1, A2, Dd = gen((x, y)), gen((x, y)), pos((x, y), 0.5)
    S = (x, y)
    return Case("fokker_planck", X, [p], {},
                lambda P: [D(p, t) + div([A1 * p, A2 * p], S) - sp.Rational(1, 2) * lap(Dd * p, S)],
                callbacks={"drift_fn": ("vector", [A1, A2]), "diffusion_fn": ("scalar", Dd)})


@case
def _fokker_planck_2d():
    X = (x, y, t)
    p = gen(X)
    S = (x, y)
    return Case("fokker_planck_2d", X, [p], {"drift": [0.31, -0.47], "D": 0.23},
                lambda P: [D(p, t) + div([P["drift"][0] * p, P["drift"][1] * p], S) - P["D"] * lap(p, S)])


@case
def _drift_diffusion_poisson():
    X = (x, t)
    n, psi = pos(X, 0.5), gen(X)
    def ref(P):   # textbook, electrons, psi = electrostatic potential, p = C_d = 0
        return [D(n, t) - D(P["D_n"] * D(n, x) - P["mu_n"] * n * D(psi, x), x),
                -D(psi, x, 2) - P["scaling_factor"] * (0 - n + 0)]    # -lap psi = (q/eps)(p - n + C_d)
    return Case("drift_diffusion_poisson", X, [n, psi], {"D_n": 0.83, "mu_n": 1.31, "scaling_factor": 0.57},
                ref)


@case
def _black_scholes_2d():
    X = (x, y, t)
    V = pos(X)
    return Case("black_scholes_2d", X, [V], {"r": 0.043, "sigma1": 0.27, "sigma2": 0.33, "rho": -0.35},
                lambda P: [D(V, t) + P["r"] * (x * D(V, x) + y * D(V, y))
                           + sp.Rational(1, 2) * P["sigma1"] ** 2 * x ** 2 * D(V, x, 2)
                           + sp.Rational(1, 2) * P["sigma2"] ** 2 * y ** 2 * D(V, y, 2)
                           + P["rho"] * P["sigma1"] * P["sigma2"] * x * y * D(V, x, y) - P["r"] * V])


@case
def _heston():
    X = (x, y, t)           # (S, v, t)
    U = pos(X)
    return Case("heston_volatility", X, [U],
                {"r": 0.043, "kappa": 1.7, "theta": 0.057, "sigma": 0.41, "rho": -0.55},
                lambda P: [D(U, t) + P["r"] * x * D(U, x) + P["kappa"] * (P["theta"] - y) * D(U, y)
                           + sp.Rational(1, 2) * y * x ** 2 * D(U, x, 2)
                           + sp.Rational(1, 2) * P["sigma"] ** 2 * y * D(U, y, 2)
                           + P["rho"] * P["sigma"] * y * x * D(U, x, y) - P["r"] * U])


# ===========================================================================
# Einstein field equations: numeric reference built from the metric's first
# and second derivatives (textbook Riemann formula; shares no code with the
# library's nested-autodiff Christoffel route).
# ===========================================================================

_PAIRS = [(0, 0), (0, 1), (0, 2), (0, 3), (1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (3, 3)]


def einstein_tensor(g, dg, ddg):
    """g[n,4,4]; dg[n,c,a,b] = d_c g_ab ; ddg[n,c,d,a,b] = d_c d_d g_ab.  Returns G_ab[n,4,4].
    Convention: MTW, R_{bd} = g^{ac} R_{abcd}."""
    gi = np.linalg.inv(g)
    # Gamma_{a,bc} = 1/2 (d_b g_ac + d_c g_ab - d_a g_bc)
    G_low = 0.5 * (np.einsum("nbac->nabc", dg) + np.einsum("ncab->nabc", dg) - np.einsum("nabc->nabc", dg))
    Gam = np.einsum("nad,ndbc->nabc", gi, G_low)               # Gamma^a_{bc}
    # R_{abcd} = 1/2 (g_{ad,bc} + g_{bc,ad} - g_{ac,bd} - g_{bd,ac}) + g_{ef}(Gam^e_{bc} Gam^f_{ad} - Gam^e_{bd} Gam^f_{ac})
    R = 0.5 * (np.einsum("nbcad->nabcd", ddg) + np.einsum("nadbc->nabcd", ddg)
               - np.einsum("nbdac->nabcd", ddg) - np.einsum("nacbd->nabcd", ddg))
    R = R + np.einsum("nef,nebc,nfad->nabcd", g, Gam, Gam) - np.einsum("nef,nebd,nfac->nabcd", g, Gam, Gam)
    Ric = np.einsum("nac,nabcd->nbd", gi, R)
    Rs = np.einsum("nbd,nbd->n", gi, Ric)
    return Ric - 0.5 * g * Rs[:, None, None]


def metric_arrays(coords, gmat, pts):
    """Numerically evaluate g, dg, ddg of a sympy 4x4 metric at pts (n,4)."""
    n = len(pts)
    cols = [pts[:, i] for i in range(4)]
    ev = lambda e: np.asarray(sp.lambdify(coords, e, "numpy")(*cols), dtype=float) * np.ones(n)
    g = np.zeros((n, 4, 4)); dg = np.zeros((n, 4, 4, 4)); ddg = np.zeros((n, 4, 4, 4, 4))
    for a in range(4):
        for b in range(4):
            e = gmat[a, b]
            g[:, a, b] = ev(e)
            for c in range(4):
                de = sp.diff(e, coords[c])
                dg[:, c, a, b] = ev(de)
                for d in range(4):
                    ddg[:, c, d, a, b] = ev(sp.diff(de, coords[d]))
    return g, dg, ddg


_T4 = (t, x, y, z)


def test_einstein_reference_is_right_de_sitter():
    """Validate the reference itself: flat-sliced de Sitter, g = diag(-1, e^{2Ht}, e^{2Ht}, e^{2Ht}),
    solves G + Lambda g = 0 with Lambda = 3H^2 (and NOT with the opposite sign)."""
    H = sp.Float(0.7)
    a2 = sp.exp(2 * H * t)
    gm = sp.diag(-1, a2, a2, a2)
    pts = np.random.default_rng(1).uniform(0.1, 0.9, (5, 4))
    g, dg, ddg = metric_arrays(_T4, gm, pts)
    G = einstein_tensor(g, dg, ddg)
    lam = 3 * 0.7 ** 2
    assert np.abs(G + lam * g).max() < 1e-10
    assert np.abs(G - lam * g).max() > 1e-2


def test_einstein_reference_is_right_schwarzschild():
    """Isotropic Schwarzschild in Cartesian coordinates is a vacuum solution, with all 4 coordinates
    entering through r and a non-diagonal-looking Cartesian form."""
    M = sp.Float(0.3)
    r = sp.sqrt(x ** 2 + y ** 2 + z ** 2)
    psi = 1 + M / (2 * r)
    f = ((1 - M / (2 * r)) / psi) ** 2
    gm = sp.diag(-f, psi ** 4, psi ** 4, psi ** 4)
    pts = np.random.default_rng(2).uniform(1.2, 2.5, (4, 4))
    g, dg, ddg = metric_arrays(_T4, gm, pts)
    assert np.abs(einstein_tensor(g, dg, ddg)).max() < 1e-9
    # ...and a perturbed (non-vacuum) metric is NOT flat/vacuum, so the check can fail
    gm2 = sp.diag(-f, psi ** 4, psi ** 4, 1.1 * psi ** 4)
    g, dg, ddg = metric_arrays(_T4, gm2, pts)
    assert np.abs(einstein_tensor(g, dg, ddg)).max() > 1e-5     # vs < 1e-9 for the true vacuum solution


def _einstein_metric():
    eta = sp.diag(-1, 1, 1, 1)
    h = {p: gen(_T4, amp=1.0) for p in _PAIRS}
    eps = sp.Float(0.08)
    gm = sp.zeros(4)
    for (a, b) in _PAIRS:
        gm[a, b] = eta[a, b] + eps * h[(a, b)]
        gm[b, a] = gm[a, b]
    return gm


@pytest.mark.parametrize("with_matter", [False, True], ids=["vacuum+Lambda", "Lambda+T"])
def test_einstein_field_matches_reference(with_matter):
    gm = _einstein_metric()
    Lam = 0.37
    Tn = [gen(_T4) for _ in _PAIRS] if with_matter else None
    pts = np.random.default_rng(3).uniform(0.2, 1.2, (4, 4))
    model = make_model(_T4, [gm[a, b] for (a, b) in _PAIRS])
    # Forward mode: 4 passes (one per coordinate) instead of one per component.
    # Reverse mode took ~6 min per test on JAX and looked like a hang.
    kwargs = {"cosmological_constant": Lam, "diff_mode": "forward"}
    if with_matter:
        kwargs["stress_energy_fn"] = make_callback("vector", _T4, Tn)
    out = build_residual("einstein_field", B, **kwargs)(model, to_tensor(pts))
    lib = np.asarray(out.detach() if hasattr(out, "detach") else out)

    g, dg, ddg = metric_arrays(_T4, gm, pts)
    G = einstein_tensor(g, dg, ddg)
    ref_full = G + Lam * g
    ref = [ref_full[:, a, b] for (a, b) in _PAIRS]
    if with_matter:
        Tv = [np.asarray(sp.lambdify(_T4, e, "numpy")(*[pts[:, i] for i in range(4)])) * np.ones(len(pts)) for e in Tn]
        ref = [r - 8 * np.pi * tv for r, tv in zip(ref, Tv)]
    ok, msg, scales = compare(lib, ref, "real", TOL)
    assert ok, msg
    assert all(s == 1.0 for s in scales), f"sign convention differs from MTW G + Lambda g - 8 pi T: {scales}"


def test_einstein_efe_alias_is_the_same_class():
    assert PDE_REGISTRY["efe"] is PDE_REGISTRY["einstein_field"]


# ===========================================================================
# Tests
# ===========================================================================

_ids = [c.id for c in CASES]


def _param(c: Case, doc: bool = False):
    marks = []
    if c.known_issue and not doc:
        marks.append(pytest.mark.xfail(strict=c.xfail_strict, reason=c.known_issue))
    return pytest.param(c, id=c.id, marks=marks)


@pytest.mark.parametrize("c", [_param(c) for c in CASES])
def test_residual_matches_textbook_equation(c: Case):
    """Library residual == independent reference of the actual equation (up to +-1 / +-i)."""
    ok, msg, scales = run_case(c)
    SCALES[c.id] = scales
    assert ok, msg


@pytest.mark.parametrize("c", [_param(c, doc=True) for c in CASES if c.doc_ref is not None])
def test_residual_matches_its_own_documented_form(c: Case):
    """For cases with a known textbook mismatch: the library still does what its docstring says, so the
    rest of the equation (other terms/parameters) stays pinned down."""
    ok, msg, scales = run_case(c, ref_fn=c.doc_ref)
    assert ok, msg


def _numeric_params(c: Case):
    out = []
    for k, v in c.params.items():
        if k in c.skip_meta:
            continue
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            out.append(k)
        elif isinstance(v, (list, tuple)):
            out.append(k)
    return out


# Meta-test only where a PASSING reference exists to perturb: a case with a known textbook mismatch and no
# documented-form fallback would "fail the comparison" for the wrong reason.
_META = [pytest.param(c, k, id=f"{c.id}:{k}") for c in CASES
         if not (c.known_issue and c.doc_ref is None) for k in _numeric_params(c)]


@pytest.mark.parametrize("c,pname", _META)
def test_every_parameter_is_actually_tested(c: Case, pname: str):
    """Perturb one parameter by 10% in the REFERENCE only; the comparison must now fail.  If it still
    passes, the check cannot see that parameter (e.g. its term is ~0 for the chosen fields)."""
    ref_fn = c.doc_ref if c.known_issue and c.doc_ref else c.ref
    P = dict(c.params)
    v = P[pname]
    P[pname] = [e * 1.1 for e in v] if isinstance(v, (list, tuple)) else v * 1.1
    # compare the library (unperturbed params) with the perturbed reference
    pts = _points(c)
    lib = library_residual(c, c.params, pts)
    saved = c.ref
    try:
        c.ref = ref_fn
        ref = reference_residual(c, P, pts)
    finally:
        c.ref = saved
    ok, _, _ = compare(lib, ref, c.kind, c.rtol, c.atol_abs)
    assert not ok, f"changing '{pname}' by 10% did not change the comparison: parameter is not exercised"


# ----------------------- Maxwell: exact solutions and options ----------------


def _max_residual(name, coords, fields, **kwargs):
    pts = np.random.default_rng(3).uniform(-1.0, 1.0, size=(32, len(coords)))
    out = build_residual(name, B, **kwargs)(make_model(coords, fields), to_tensor(pts))
    return np.asarray(out.detach() if hasattr(out, "detach") else out)


_W = sp.cos(x - t)  # a wave travelling along x with c = 1
_Z = sp.Integer(0)


@pytest.mark.parametrize("name,coords,fields", [
    ("maxwell", (x, t), [_Z, _W, _Z, _Z, _Z, _W]),
    ("maxwell", (x, y, t), [_Z, _W, _Z, _Z, _Z, _W]),
    ("maxwell", (x, y, z, t), [_Z, _W, _Z, _Z, _Z, _W]),
    ("maxwell_te", (x, y, t), [_Z, _W, _W]),    # Ex, Ey, Bz
    ("maxwell_tm", (x, y, t), [_W, _Z, -_W]),   # Ez, Bx, By
    ("maxwell_1d", (x, t), [_W, _W]),           # Ey, Bz
], ids=["full-1d", "full-2d", "full-3d", "te", "tm", "1d"])
def test_maxwell_plane_wave_is_a_solution(name, coords, fields):
    assert np.abs(_max_residual(name, coords, fields)).max() < 1e-10


def test_maxwell_damped_wave_in_a_conducting_medium():
    eps_r, mu_r, sigma, k = 2.0, 1.5, 0.8, float(np.pi)
    gamma = sigma / (2 * eps_r)
    w = float(np.sqrt(k**2 / (eps_r * mu_r) - gamma**2))
    decay = sp.exp(-gamma * t)
    ey = decay * (sp.cos(w * t) - gamma / w * sp.sin(w * t)) * sp.sin(k * x)
    bz = -(k / w) * decay * sp.sin(w * t) * sp.cos(k * x)
    out = _max_residual("maxwell_1d", (x, t), [ey, bz], eps_r=eps_r, mu_r=mu_r, sigma=sigma)
    assert np.abs(out).max() < 1e-10


def test_maxwell_divergence_equations_can_be_dropped():
    out = _max_residual("maxwell", (x, y, z, t), [x, y, z, t, x, y], include_divergence=False)
    assert out.shape == (32, 6)


@pytest.mark.parametrize("name,n", [
    ("maxwell", 6), ("maxwell_te", 3), ("maxwell_tm", 3), ("maxwell_1d", 2),
    ("maxwell_electrostatic", 3), ("maxwell_magnetostatic", 3),
])
def test_maxwell_metadata_output_count(name, n):
    assert get_pde_meta(name).n_components == n


@pytest.mark.parametrize("kwargs", [
    {"mode": "nope"}, {"c": 0.0}, {"sigma": -1.0},
    {"mode": "tm", "rho_fn": lambda p: p},
    {"mode": "electrostatic", "include_divergence": False},
    {"mode": "magnetostatic", "sigma": 1.0},
])
def test_maxwell_bad_options_raise(kwargs):
    with pytest.raises(ValueError):
        build_residual("maxwell", B, **kwargs)


@pytest.mark.parametrize("name,coords,match", [
    ("maxwell", (x, t), "outputs"),
    ("maxwell_1d", (x, y, t), "spatial"),
])
def test_maxwell_wrong_shapes_raise(name, coords, match):
    with pytest.raises(ValueError, match=match):
        _max_residual(name, coords, [x, x])


def test_every_registry_name_is_covered():
    """New registry entries must come with a reference check (or be listed as out of scope)."""
    covered = {c.key for c in CASES} | {"einstein_field"}
    # aliases resolve to a class that is covered
    cls_covered = {PDE_REGISTRY[k] for k in covered}
    out_of_scope = {"integro_differential", "ide", "pide"}     # kernel-defined, tests/test_integro.py
    missing = [k for k, cls in PDE_REGISTRY.items() if cls not in cls_covered and k not in out_of_scope]
    assert not missing, f"registry names without a reference check: {missing}"
    assert len({PDE_REGISTRY[k] for k in covered}) >= 57


if __name__ == "__main__":  # python tests/test_equations_vs_reference.py -> convention table
    for cs in CASES:
        ok, msg, sc = run_case(cs)
        sgn = ", ".join("+1" if s == 1 else "-1" if s == -1 else "+i" if s == 1j else "-i" if s == -1j else f"{s:.4g}"
                        for s in sc)
        print(f"{cs.id:46s} {'OK  ' if ok else 'DIFF'} [{sgn}] {msg}")