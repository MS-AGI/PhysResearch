"""
physresearch/core/discovery.py

Data -> PDE: discover the governing equation from (noisy) measurements.

Given a field ``u`` sampled on a regular space-time grid, find the *sparse*
equation

    d^m u_i / dt^m  =  sum_k  c_k * term_k(u, u_x, u_xx, ...)

that the data satisfy, with the coefficients ``c_k`` estimated from the data.
The result is a :class:`DiscoveredPDE` that prints as an equation, exports to
LaTeX / JSON, and converts to a PhysResearch :class:`PDEResidual` so it can be used
directly by ``Trainer`` / ``autosolve`` (and refined with ``TrainableCoefficient``).

Why this is hard, and what is done about it
-------------------------------------------
Differentiating noisy data amplifies the noise: every derivative multiplies it
by roughly ``1/dx``.  A third derivative of 5 % noisy data is pure garbage.
The module therefore offers two regimes:

``method="weak"``  (default for noisy data)
    The *weak form* (WSINDy, Messenger & Bortz 2021).  The equation is
    multiplied by a compactly supported test function ``w`` and integrated over
    many small space-time boxes; all derivatives are moved onto ``w`` by
    integration by parts, so **the data are never differentiated**.  Integration
    also averages the noise out.  Library terms are of the conservative form
    ``d^a (u^p)`` (which covers diffusion, advection, Burgers, KdV, porous
    medium, reaction terms, ...); they are expanded into ordinary products
    (``u u_x``, ``u_xxx``, ``u u_xx + u_x^2``) in the reported equation.
    Squares/cubes of the noisy field are bias-corrected with Hermite polynomials
    (``E[y^2 - s^2] = x^2`` for ``y = x + N(0, s^2)``).

``method="strong"``  (for low noise, or non-conservative terms such as ``u_x^2``)
    Classic PDE-FIND: derivatives are estimated numerically, from the raw data,
    with a *denoising* differentiator -- Savitzky-Golay local polynomials whose
    window is chosen by generalised cross-validation, or an FFT differentiator
    with an automatic noise-floor low-pass for periodic axes.

``method="auto"``
    Weak form first; the strong form is also tried when the data are clean
    (estimated noise < 2 % of the signal) and the better held-out fit wins.

Sparse regression
-----------------
Sequentially-thresholded ridge regression on unit-norm columns (so a threshold
means "this term contributes at least that fraction of the target").  The
threshold is chosen by *blocked* cross-validation along time with the one-
standard-error rule (sparsest model within one SE of the best), and the final
support is the set of terms that survive in at least ``stability`` of the
bootstrap resamples (stability selection).  Coefficients are refit by least
squares on that support and reported with bootstrap standard deviations.

Scope / honest limits
---------------------
* Regular rectilinear grids, time on the **last** axis (same convention as the
  rest of PhysResearch: points are ``[x1, ..., xd, t]``).  Uniform spacing is assumed
  for noise estimation and is required for the spectral differentiator.
* The library is polynomial in the fields times derivatives.  An equation whose
  terms are outside the library (e.g. ``sin(u)``, ``1/u``) cannot be recovered;
  the fit will simply report a poor held-out error.
* Noise handling is for roughly zero-mean, independent measurement noise.
  There is no guarantee of recovery at arbitrary noise levels -- always check
  ``result.cv_error`` / ``result.warnings`` and validate on held-out data.
"""
from __future__ import annotations

import itertools
import json
import math
import warnings
from collections import Counter
from dataclasses import dataclass, field
from typing import (
    Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union,
)

import numpy as np

from .pde_residual import PDEResidual, register_pde

__all__ = [
    "DiscoveredTerm",
    "FieldEquation",
    "DiscoveredPDE",
    "DiscoveredPDEResidual",
    "discover_pde",
    "estimate_noise",
    "smooth_derivative",
]

_EPS = 1e-300

# A derivative factor d^alpha u_j is stored as (field_index, alpha) where alpha
# is a tuple of per-spatial-axis derivative orders.
DFactor = Tuple[int, Tuple[int, ...]]


# ===========================================================================
# 1. Terms and results
# ===========================================================================

@dataclass(frozen=True)
class DiscoveredTerm:
    """One product term ``prod_i u_i^{powers[i]} * prod d^alpha u_j``."""

    powers: Tuple[int, ...]
    dfactors: Tuple[DFactor, ...] = ()

    @property
    def derivative_order(self) -> int:
        return max((sum(a) for _, a in self.dfactors), default=0)

    @property
    def is_nonlinear(self) -> bool:
        return (sum(self.powers) + len(self.dfactors)) > 1

    def label(self, names: Sequence[str], axes: Sequence[str]) -> str:
        parts: List[str] = []
        for i, p in enumerate(self.powers):
            if p == 1:
                parts.append(names[i])
            elif p > 1:
                parts.append(f"{names[i]}^{p}")
        for (j, alpha), n in sorted(Counter(self.dfactors).items()):
            sub = "".join(axes[a] * c for a, c in enumerate(alpha))
            parts.append(f"{names[j]}_{sub}" + (f"^{n}" if n > 1 else ""))
        return " ".join(parts) if parts else "1"

    def latex(self, names: Sequence[str], axes: Sequence[str]) -> str:
        parts: List[str] = []
        for i, p in enumerate(self.powers):
            if p == 1:
                parts.append(names[i])
            elif p > 1:
                parts.append(f"{names[i]}^{{{p}}}")
        for (j, alpha), n in sorted(Counter(self.dfactors).items()):
            sub = "".join(axes[a] * c for a, c in enumerate(alpha))
            parts.append(f"{names[j]}_{{{sub}}}" + (f"^{{{n}}}" if n > 1 else ""))
        return " ".join(parts) if parts else "1"

    def to_json(self) -> Dict[str, Any]:
        return {"powers": list(self.powers),
                "dfactors": [[j, list(a)] for j, a in self.dfactors]}

    @staticmethod
    def from_json(d: Mapping[str, Any]) -> "DiscoveredTerm":
        return DiscoveredTerm(
            tuple(int(p) for p in d["powers"]),
            tuple((int(j), tuple(int(x) for x in a)) for j, a in d["dfactors"]),
        )


@dataclass
class FieldEquation:
    """Discovered evolution equation of a single field."""

    field: str
    time_order: int
    terms: List[DiscoveredTerm]
    coefficients: np.ndarray
    coef_std: np.ndarray
    rel_residual: float          # ||b - A c|| / ||b|| on the training system
    cv_error: float              # blocked cross-validated relative error
    threshold: float             # selected STLSQ threshold (relative contribution)
    inclusion: Dict[str, float]  # bootstrap inclusion probability per *library* term
    library_size: int

    def __post_init__(self) -> None:
        self.coefficients = np.asarray(self.coefficients, dtype=float)
        self.coef_std = np.asarray(self.coef_std, dtype=float)


@dataclass
class DiscoveredPDE:
    """Result of :func:`discover_pde`."""

    fields: List[str]
    axes: List[str]                    # spatial axis names followed by the time name
    equations: List[FieldEquation]
    method: str
    noise_level: List[float]           # estimated (or supplied) noise std per field
    warnings: List[str] = field(default_factory=list)

    # ------------------------------------------------------------------ text
    @property
    def spatial_axes(self) -> List[str]:
        return self.axes[:-1]

    @property
    def time_axis(self) -> str:
        return self.axes[-1]

    @property
    def cv_error(self) -> float:
        return float(np.mean([e.cv_error for e in self.equations]))

    @property
    def n_terms(self) -> int:
        return sum(len(e.terms) for e in self.equations)

    def _lhs(self, eq: FieldEquation, latex: bool = False) -> str:
        t = self.time_axis * eq.time_order
        return f"{eq.field}_{{{t}}}" if latex else f"{eq.field}_{t}"

    def _rhs(self, eq: FieldEquation, precision: int, latex: bool) -> str:
        if not eq.terms:
            return "0"
        order = sorted(
            range(len(eq.terms)),
            key=lambda i: (eq.terms[i].derivative_order,
                           eq.terms[i].label(self.fields, self.spatial_axes)),
        )
        out = ""
        for n, i in enumerate(order):
            c = float(eq.coefficients[i])
            mag = f"{abs(c):.{precision}g}"
            lab = (eq.terms[i].latex if latex else eq.terms[i].label)(
                self.fields, self.spatial_axes)
            body = mag if lab == "1" else f"{mag} {lab}"
            if n == 0:
                out += ("-" if c < 0 else "") + body
            else:
                out += (" - " if c < 0 else " + ") + body
        return out

    def equation(self, precision: int = 4) -> str:
        """Plain-text equation(s), one line per field."""
        return "\n".join(
            f"{self._lhs(e)} = {self._rhs(e, precision, False)}" for e in self.equations
        )

    def to_latex(self, precision: int = 4) -> str:
        return " \\\\\n".join(
            f"{self._lhs(e, True)} = {self._rhs(e, precision, True)}" for e in self.equations
        )

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.equation()

    def summary(self) -> str:
        lines = [f"Discovered PDE  (method={self.method})", self.equation(), ""]
        for e, s in zip(self.equations, self.noise_level):
            lines.append(
                f"[{e.field}] noise~{s:.3g}  terms={len(e.terms)}/{e.library_size}  "
                f"rel.residual={e.rel_residual:.3g}  cv.error={e.cv_error:.3g}"
            )
            for i, t in enumerate(e.terms):
                lab = t.label(self.fields, self.spatial_axes)
                lines.append(
                    f"    {lab:<18s} {e.coefficients[i]: .5g} +/- {e.coef_std[i]:.2g}"
                )
        for w in self.warnings:
            lines.append(f"WARNING: {w}")
        return "\n".join(lines)

    # ------------------------------------------------------------ accessors
    def coefficient_names(self) -> Dict[Tuple[str, str], str]:
        """``{(field, term label): attribute name}`` on the residual object.

        The attribute names are what you pass to
        ``physresearch.TrainableCoefficient`` to *refine* a discovered coefficient
        with a PINN against the same data.
        """
        out: Dict[Tuple[str, str], str] = {}
        for fi, e in enumerate(self.equations):
            for ti, t in enumerate(e.terms):
                out[(e.field, t.label(self.fields, self.spatial_axes))] = f"c_{fi}_{ti}"
        return out

    # ------------------------------------------------------- PhysResearch bridges
    def to_residual(self, backend: Any, *, diff_mode: str = "reverse") -> "DiscoveredPDEResidual":
        """Build a backend-differentiable PhysResearch residual for this equation."""
        return DiscoveredPDEResidual(backend, self, diff_mode=diff_mode)

    def register(
        self,
        name: str,
        *,
        overwrite: bool = False,
        aliases: Sequence[str] = (),
        meta: Optional[Mapping[str, Any]] = None,
    ) -> type:
        """Register as a named PDE (``build_residual(name, backend)``, ``autosolve(pde=name)``)."""
        spec = self

        class _RegisteredDiscoveredPDE(DiscoveredPDEResidual):
            def __init__(self, backend: Any, *, diff_mode: str = "reverse", **params: Any) -> None:
                super().__init__(backend, spec, diff_mode=diff_mode)

        _RegisteredDiscoveredPDE.__name__ = f"DiscoveredPDE_{name}"
        _RegisteredDiscoveredPDE.__qualname__ = _RegisteredDiscoveredPDE.__name__
        order = max([e.time_order for e in self.equations]
                    + [t.derivative_order for e in self.equations for t in e.terms] + [1])
        auto_meta = {
            "order": int(order),
            "nonlinear": any(t.is_nonlinear for e in self.equations for t in e.terms),
            "n_components": len(self.fields),
        }
        auto_meta.update(dict(meta or {}))
        return register_pde(name, _RegisteredDiscoveredPDE, meta=auto_meta,
                            aliases=aliases, overwrite=overwrite)

    # ------------------------------------------------------------ (de)serialise
    def to_dict(self) -> Dict[str, Any]:
        return {
            "fields": self.fields, "axes": self.axes, "method": self.method,
            "noise_level": self.noise_level, "warnings": self.warnings,
            "equations": [
                {
                    "field": e.field, "time_order": e.time_order,
                    "terms": [t.to_json() for t in e.terms],
                    "coefficients": e.coefficients.tolist(),
                    "coef_std": e.coef_std.tolist(),
                    "rel_residual": e.rel_residual, "cv_error": e.cv_error,
                    "threshold": e.threshold, "inclusion": e.inclusion,
                    "library_size": e.library_size,
                } for e in self.equations
            ],
        }

    def to_json(self, **kw: Any) -> str:
        return json.dumps(self.to_dict(), **kw)

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> "DiscoveredPDE":
        eqs = [
            FieldEquation(
                field=e["field"], time_order=int(e["time_order"]),
                terms=[DiscoveredTerm.from_json(t) for t in e["terms"]],
                coefficients=np.array(e["coefficients"], float),
                coef_std=np.array(e["coef_std"], float),
                rel_residual=float(e["rel_residual"]), cv_error=float(e["cv_error"]),
                threshold=float(e["threshold"]), inclusion=dict(e["inclusion"]),
                library_size=int(e["library_size"]),
            ) for e in d["equations"]
        ]
        return DiscoveredPDE(
            fields=list(d["fields"]), axes=list(d["axes"]), equations=eqs,
            method=str(d["method"]), noise_level=[float(x) for x in d["noise_level"]],
            warnings=list(d.get("warnings", [])),
        )

    @staticmethod
    def from_json(s: str) -> "DiscoveredPDE":
        return DiscoveredPDE.from_dict(json.loads(s))


# ===========================================================================
# 2. PhysResearch residual (backend-agnostic, differentiable)
# ===========================================================================

def _ipow(t: Any, p: int) -> Any:
    out = t
    for _ in range(p - 1):
        out = out * t
    return out


class DiscoveredPDEResidual(PDEResidual):
    """Residual ``d^m u_i/dt^m - sum_k c_k term_k`` for a :class:`DiscoveredPDE`.

    Coefficients live in plain attributes ``c_<field>_<term>`` that are read on
    every call, so ``physresearch.TrainableCoefficient("c_0_1", ...)`` can refine them
    jointly with a PINN (see ``DiscoveredPDE.coefficient_names``).

    ``points`` columns: ``[x1, ..., xd, t]``;  ``model_fn(points)`` returns the
    ``n_fields`` field values in discovery order (shape ``(N,)`` or ``(N, F)``).
    """

    def __init__(self, backend: Any, pde: DiscoveredPDE, *, diff_mode: str = "reverse") -> None:
        super().__init__(backend, diff_mode=diff_mode)
        self.pde = pde
        self.n_fields = len(pde.fields)
        self.n_spatial = len(pde.axes) - 1
        self._attr: List[List[str]] = []
        for fi, eq in enumerate(pde.equations):
            names = []
            for ti in range(len(eq.terms)):
                name = f"c_{fi}_{ti}"
                setattr(self, name, float(eq.coefficients[ti]))
                names.append(name)
            self._attr.append(names)

    # -- derivative helpers -------------------------------------------------
    def _d1(self, fn: Any, axis: int) -> Any:
        b, mode = self.backend, self.diff_mode

        def g(x: Any) -> Any:
            return b.grad(lambda z: b.sum(fn(z)), mode=mode)(x)[..., axis]
        return g

    def _field_fn(self, model_fn: Any, i: int) -> Any:
        def f(x: Any) -> Any:
            out = model_fn(x)
            return out[..., i] if len(out.shape) == len(x.shape) else out
        return f

    def _dfn(self, fn: Any, alpha: Sequence[int], t_order: int = 0) -> Any:
        for axis, count in enumerate(alpha):
            for _ in range(count):
                fn = self._d1(fn, axis)
        for _ in range(t_order):
            fn = self._d1(fn, -1)
        return fn

    def __call__(self, model_fn: Any, points: Any) -> Any:
        b = self.backend
        if int(points.shape[-1]) != self.n_spatial + 1:
            raise ValueError(
                f"Discovered PDE has {self.n_spatial} spatial axes; points need "
                f"{self.n_spatial + 1} columns [{', '.join(self.pde.axes)}], "
                f"got {int(points.shape[-1])}."
            )
        fields = [self._field_fn(model_fn, i) for i in range(self.n_fields)]
        u_vals = [f(points) for f in fields]
        cache: Dict[DFactor, Any] = {}

        def dval(j: int, alpha: Tuple[int, ...]) -> Any:
            key = (j, alpha)
            if key not in cache:
                cache[key] = self._dfn(fields[j], alpha)(points)
            return cache[key]

        residuals = []
        for fi, eq in enumerate(self.pde.equations):
            lhs = self._dfn(fields[fi], (0,) * self.n_spatial, eq.time_order)(points)
            rhs = None
            for ti, term in enumerate(eq.terms):
                val = None
                for i, p in enumerate(term.powers):
                    if p > 0:
                        fac = _ipow(u_vals[i], p)
                        val = fac if val is None else val * fac
                for j, alpha in term.dfactors:
                    fac = dval(j, alpha)
                    val = fac if val is None else val * fac
                if val is None:
                    val = b.zeros(points.shape[:-1]) + 1.0
                contrib = getattr(self, self._attr[fi][ti]) * val
                rhs = contrib if rhs is None else rhs + contrib
            residuals.append(lhs if rhs is None else lhs - rhs)
        return residuals[0] if len(residuals) == 1 else b.stack(residuals, axis=-1)


# ===========================================================================
# 3. Noise estimation and denoising differentiation
# ===========================================================================

def estimate_noise(u: np.ndarray) -> float:
    """Robust estimate of the std of additive white noise in ``u``.

    Uses third finite differences along every axis, whose noise variance is
    ``20 s^2`` while a smooth signal is annihilated to O(dx^3); the median
    absolute deviation makes it insensitive to sharp features.  The smallest
    per-axis estimate is returned (smooth-signal leakage can only inflate an
    estimate).  Assumes (roughly) uniform spacing.
    """
    u = np.asarray(u, dtype=float)
    best = np.inf
    for ax in range(u.ndim):
        if u.shape[ax] < 8:
            continue
        a = np.moveaxis(u, ax, -1)
        d = a[..., 3:] - 3.0 * a[..., 2:-1] + 3.0 * a[..., 1:-2] - a[..., :-3]
        sigma = 1.4826 * np.median(np.abs(d - np.median(d))) / math.sqrt(20.0)
        best = min(best, float(sigma))
    return 0.0 if not np.isfinite(best) else best


def _is_uniform(x: np.ndarray, rtol: float = 1e-6) -> bool:
    d = np.diff(x)
    return bool(np.all(np.abs(d - d.mean()) <= rtol * abs(d.mean())))


def _odd(n: int) -> int:
    n = int(n)
    return n if n % 2 == 1 else n + 1


def _gcv_window(u: np.ndarray, axis: int, degree: int, periodic: bool) -> int:
    """Savitzky-Golay window minimising the GCV score of the *smoother*."""
    from scipy.signal import savgol_coeffs, savgol_filter

    n = u.shape[axis]
    lo = _odd(degree + 2)
    hi = min(_odd(max(lo, n // 3)), n if n % 2 == 1 else n - 1, 151)
    if hi <= lo:
        return max(3, min(lo, n if n % 2 == 1 else n - 1))
    best_w, best_s = lo, np.inf
    mode = "wrap" if periodic else "interp"
    for w in range(lo, hi + 1, 2):
        sm = savgol_filter(u, w, degree, axis=axis, mode=mode)
        c0 = savgol_coeffs(w, degree)[w // 2]
        score = float(np.mean((u - sm) ** 2)) / max((1.0 - c0) ** 2, 1e-12)
        if score < best_s:
            best_w, best_s = w, score
    return best_w


def _local_poly_nonuniform(u: np.ndarray, x: np.ndarray, axis: int,
                           order: int, window: int, degree: int) -> np.ndarray:
    """Local polynomial regression derivative on a non-uniform grid."""
    a = np.moveaxis(u, axis, 0)
    n = a.shape[0]
    flat = a.reshape(n, -1)
    out = np.empty_like(flat)
    half = window // 2
    for i in range(n):
        lo = max(0, min(i - half, n - window))
        hi = lo + window
        xs = x[lo:hi] - x[i]
        V = np.vander(xs, degree + 1, increasing=True)
        coef = np.linalg.pinv(V) @ flat[lo:hi]
        out[i] = math.factorial(order) * coef[order]
    return np.moveaxis(out.reshape(a.shape), 0, axis)


def _spectral_derivative(u: np.ndarray, x: np.ndarray, axis: int, order: int) -> np.ndarray:
    """FFT derivative with an automatic noise-floor Butterworth low-pass."""
    n = u.shape[axis]
    dx = float(x[1] - x[0])
    k = 2.0 * np.pi * np.fft.fftfreq(n, d=dx)
    uh = np.fft.fft(u, axis=axis)
    other = tuple(i for i in range(u.ndim) if i != axis)
    power = np.mean(np.abs(uh) ** 2, axis=other) if other else np.abs(uh) ** 2
    half = n // 2
    p = power[: half + 1]
    floor = np.median(p[int(0.75 * half):]) if half >= 8 else p[-1]
    above = np.where(p > 8.0 * max(floor, _EPS))[0]
    kc_idx = int(above.max()) if above.size else 1
    kc = max(kc_idx, 2) * (2.0 * np.pi / (n * dx))
    filt = 1.0 / (1.0 + (np.abs(k) / kc) ** 8)
    shape = [1] * u.ndim
    shape[axis] = n
    mult = ((1j * k) ** order * filt).reshape(shape)
    return np.real(np.fft.ifft(uh * mult, axis=axis))


def smooth_derivative(
    u: np.ndarray,
    x: np.ndarray,
    axis: int = -1,
    order: int = 1,
    *,
    method: str = "savgol",
    window: Optional[int] = None,
    degree: Optional[int] = None,
    periodic: bool = False,
) -> np.ndarray:
    """Noise-robust ``order``-th derivative of ``u`` along ``axis``.

    method
        ``"savgol"``   local polynomial regression (any ``order``; window chosen
                       by generalised cross-validation when ``window`` is None and
                       enlarged for higher orders).  Non-uniform grids supported.
        ``"spectral"`` FFT derivative with an automatic noise-floor low-pass;
                       needs a uniform, **periodic** axis.
        ``"fd"``       plain iterated central differences (no denoising).
    ``order=0`` returns the denoised field itself.
    """
    u = np.asarray(u, dtype=float)
    x = np.asarray(x, dtype=float)
    axis = axis % u.ndim
    if order < 0:
        raise ValueError("order must be >= 0")
    if method == "fd":
        out = u
        for _ in range(order):
            out = np.gradient(out, x, axis=axis, edge_order=2)
        return out
    if method == "spectral":
        if not periodic:
            raise ValueError("method='spectral' requires periodic=True for that axis.")
        if not _is_uniform(x):
            raise ValueError("method='spectral' requires a uniform grid.")
        return _spectral_derivative(u, x, axis, order) if order else _spectral_derivative(u, x, axis, 0)
    if method != "savgol":
        raise ValueError(f"unknown derivative method {method!r}")

    from scipy.signal import savgol_filter

    n = u.shape[axis]
    deg = degree if degree is not None else (3 if order == 0 else order + 2)
    if window is None:
        window = _gcv_window(u, axis, 3, periodic)
        window = _odd(int(round(window * (1.0 + 0.5 * max(order - 1, 0)))))
    window = _odd(max(window, deg + 2))
    window = min(window, n if n % 2 == 1 else n - 1)
    if window <= deg:
        raise ValueError(f"axis of length {n} is too short for a degree-{deg} local fit.")
    if _is_uniform(x):
        return savgol_filter(u, window, deg, deriv=order, delta=float(x[1] - x[0]),
                             axis=axis, mode="wrap" if periodic else "interp")
    if periodic:
        raise ValueError("periodic axes must be uniformly spaced")
    return _local_poly_nonuniform(u, x, axis, order, window, deg)


# ===========================================================================
# 4. Library construction helpers
# ===========================================================================

def _monomials(n_fields: int, max_power: int) -> List[Tuple[int, ...]]:
    """All power tuples with total degree 0..max_power (graded order)."""
    out: List[Tuple[int, ...]] = [tuple([0] * n_fields)]
    for deg in range(1, max_power + 1):
        for combo in itertools.combinations_with_replacement(range(n_fields), deg):
            p = [0] * n_fields
            for i in combo:
                p[i] += 1
            out.append(tuple(p))
    return out


def _multi_indices(n_axes: int, max_order: int) -> List[Tuple[int, ...]]:
    """All derivative multi-indices with total order 0..max_order (graded order)."""
    out: List[Tuple[int, ...]] = []
    for total in range(0, max_order + 1):
        for combo in itertools.combinations_with_replacement(range(n_axes), total):
            a = [0] * n_axes
            for i in combo:
                a[i] += 1
            out.append(tuple(a))
    return out


def _sort_df(dfs: Sequence[DFactor]) -> Tuple[DFactor, ...]:
    return tuple(sorted(dfs))


def _diff_expr(expr: Dict[Tuple[Tuple[int, ...], Tuple[DFactor, ...]], float],
               axis: int, n_axes: int):
    """Product rule: d/dx_axis of a sum of product terms."""
    e = tuple(1 if i == axis else 0 for i in range(n_axes))
    out: Dict[Any, float] = {}
    for (powers, dfs), c in expr.items():
        for i, p in enumerate(powers):
            if p > 0:
                newp = list(powers)
                newp[i] -= 1
                key = (tuple(newp), _sort_df(dfs + ((i, e),)))
                out[key] = out.get(key, 0.0) + c * p
        for idx, (j, beta) in enumerate(dfs):
            nb = tuple(b + (1 if k == axis else 0) for k, b in enumerate(beta))
            new_dfs = _sort_df(dfs[:idx] + ((j, nb),) + dfs[idx + 1:])
            key = (powers, new_dfs)
            out[key] = out.get(key, 0.0) + c
    return out


def _expand_conservative(powers: Tuple[int, ...], alpha: Tuple[int, ...]):
    """Expand ``d^alpha (prod u_i^p_i)`` into ordinary product terms (Leibniz)."""
    expr = {(tuple(powers), ()): 1.0}
    for axis, count in enumerate(alpha):
        for _ in range(count):
            expr = _diff_expr(expr, axis, len(alpha))
    return expr


def _hermite_powers(y: np.ndarray, sigma: float, max_p: int) -> List[np.ndarray]:
    """Unbiased estimators of ``x^p`` from ``y = x + N(0, sigma^2)``, p = 0..max_p."""
    H = [np.ones_like(y), y.copy()]
    for p in range(1, max_p):
        H.append(y * H[p] - p * sigma ** 2 * H[p - 1])
    return H[: max_p + 1]


def _monomial_arrays(U: np.ndarray, powers_list: Sequence[Tuple[int, ...]],
                     sigmas: Sequence[float], debias: bool) -> np.ndarray:
    """Stack ``prod_i u_i^p_i`` (optionally Hermite bias-corrected) -> (n_mono, *grid)."""
    F = U.shape[0]
    max_p = max((max(p) for p in powers_list), default=0)
    per_field = []
    for i in range(F):
        if debias and sigmas[i] > 0:
            per_field.append(_hermite_powers(U[i], float(sigmas[i]), max_p))
        else:
            per_field.append([U[i] ** p for p in range(max_p + 1)])
    out = np.empty((len(powers_list),) + U.shape[1:])
    for m, pw in enumerate(powers_list):
        val = np.ones(U.shape[1:])
        for i, p in enumerate(pw):
            if p:
                val = val * per_field[i][p]
        out[m] = val
    return out


# ===========================================================================
# 5. Weak-form system
# ===========================================================================

class _AxisQuad:
    """1-D quadrature vectors ``wq * w^{(m)}`` of the test function (1 - xi^2)^p."""

    def __init__(self, x: np.ndarray, width: int, p: int):
        from numpy.polynomial import Polynomial

        self.x, self.width, self.p = x, int(width), int(p)
        self.uniform = _is_uniform(x)
        self._poly = Polynomial([1.0, 0.0, -1.0]) ** self.p
        self._derivs: Dict[int, Any] = {}
        self._cache: Dict[Tuple[int, int], np.ndarray] = {}
        if self.uniform:
            self.dx = float(x[1] - x[0])

    def _pd(self, m: int) -> Any:
        if m not in self._derivs:
            self._derivs[m] = self._poly.deriv(m) if m else self._poly
        return self._derivs[m]

    def vec(self, start: int, m: int) -> np.ndarray:
        key = (0 if self.uniform else start, m)
        if key in self._cache:
            return self._cache[key]
        xs = self.x[start:start + self.width]
        half = 0.5 * (xs[-1] - xs[0])
        xi = (xs - 0.5 * (xs[0] + xs[-1])) / half
        wq = np.empty_like(xs)
        d = np.diff(xs)
        wq[0], wq[-1] = d[0] / 2.0, d[-1] / 2.0
        wq[1:-1] = (d[:-1] + d[1:]) / 2.0
        v = wq * self._pd(m)(xi) / half ** m
        if len(self._cache) < 4096:
            self._cache[key] = v
        return v


def _contract(B: np.ndarray, vecs: Sequence[np.ndarray]) -> np.ndarray:
    for v in reversed(vecs):
        B = B @ v
    return B


def _weak_system(
    U: np.ndarray, coords: Sequence[np.ndarray], *, max_derivative: int, max_power: int,
    time_order: int, test_power: Optional[int], widths: Sequence[int], n_domains: Optional[int],
    sigmas: Sequence[float], debias: bool, rng: np.random.Generator,
    boost_domains: bool = False,
):
    F = U.shape[0]
    d = len(coords) - 1
    monos = _monomials(F, max_power)
    alphas = _multi_indices(d, max_derivative)
    cols: List[Tuple[Tuple[int, ...], Tuple[int, ...]]] = []
    by_alpha: Dict[Tuple[int, ...], Tuple[List[int], List[int]]] = {}
    for alpha in alphas:
        cidx, midx = [], []
        for mi, pw in enumerate(monos):
            if sum(alpha) > 0 and sum(pw) == 0:
                continue                      # d^alpha(1) = 0
            cidx.append(len(cols))
            midx.append(mi)
            cols.append((pw, alpha))
        by_alpha[alpha] = (cidx, midx)
    K = len(cols)
    p = test_power if test_power is not None else max(6, max(max_derivative, time_order) + 3)
    quads = [_AxisQuad(coords[a], widths[a], p) for a in range(d + 1)]
    M = _monomial_arrays(U, monos, sigmas, debias)
    nd = n_domains if n_domains is not None else int(min(4000, max(400, 25 * K)))
    if boost_domains:
        nd = int(min(6000, 3 * nd))
    starts = np.stack(
        [rng.integers(0, len(coords[a]) - widths[a] + 1, size=nd) for a in range(d + 1)], axis=1)
    Theta = np.zeros((nd, K))
    B = np.zeros((nd, F))
    groups = np.zeros(nd)
    sgn_t = (-1.0) ** time_order
    zeros_alpha = (0,) * d
    for q in range(nd):
        st = starts[q]
        sl = tuple(slice(int(s), int(s) + widths[a]) for a, s in enumerate(st))
        Mbox = M[(slice(None),) + sl]
        Ubox = U[(slice(None),) + sl]
        vb = [quads[a].vec(int(st[a]), 0) for a in range(d)] + [quads[d].vec(int(st[d]), time_order)]
        B[q] = sgn_t * _contract(Ubox, vb)
        for alpha, (cidx, midx) in by_alpha.items():
            vv = [quads[a].vec(int(st[a]), alpha[a]) for a in range(d)] + [quads[d].vec(int(st[d]), 0)]
            vals = _contract(Mbox, vv)
            Theta[q, cidx] = ((-1.0) ** sum(alpha)) * vals[midx]
        groups[q] = coords[d][int(st[d]) + widths[d] // 2]
    return Theta, B, groups, cols


# ===========================================================================
# 6. Strong-form system
# ===========================================================================

def _strong_system(
    U: np.ndarray, coords: Sequence[np.ndarray], periodic: Sequence[bool], *,
    max_derivative: int, max_power: int, derivative_factors: int, time_order: int,
    method: str, window: Optional[int], max_rows: int, rng: np.random.Generator,
):
    F = U.shape[0]
    d = len(coords) - 1
    alphas = [a for a in _multi_indices(d, max_derivative) if sum(a) > 0]
    per = list(periodic) + [False]               # time is never periodic
    # per-(field, axis) GCV windows from the raw data
    windows = [[window if window is not None else _gcv_window(U[i], a, 3, per[a])
                for a in range(d + 1)] for i in range(F)]
    trim = [0] * (d + 1)

    def apply(i: int, orders: Sequence[int]) -> np.ndarray:
        arr = U[i]
        for a in range(d + 1):
            o = orders[a]
            m = "spectral" if (method == "spectral" and per[a]) else ("fd" if method == "fd" else "savgol")
            arr = smooth_derivative(arr, coords[a], axis=a, order=o, method=m,
                                    window=windows[i][a], periodic=per[a])
            if not per[a]:
                w = windows[i][a] * (1.0 + 0.5 * max(o - 1, 0))
                trim[a] = max(trim[a], int(w // 2) + 1 if m == "savgol" else o + 1)
        return arr

    zero = (0,) * d
    smooth = [apply(i, list(zero) + [0]) for i in range(F)]
    dmap: Dict[DFactor, np.ndarray] = {}
    for i in range(F):
        for al in alphas:
            dmap[(i, al)] = apply(i, list(al) + [0])
    targets = [apply(i, list(zero) + [time_order]) for i in range(F)]

    sl = tuple(slice(t, -t) if t > 0 else slice(None) for t in trim)
    smooth = [s[sl] for s in smooth]
    dmap = {k: v[sl] for k, v in dmap.items()}
    targets = [t[sl] for t in targets]
    tgrid = coords[d][sl[d]]
    shape = smooth[0].shape
    n_rows = int(np.prod(shape))
    if min(shape) < 2:
        raise ValueError("data too short after trimming the smoothing boundary; use method='weak' or a smaller window")
    tcol = np.broadcast_to(tgrid.reshape([1] * d + [-1]), shape).ravel()
    pick = np.arange(n_rows)
    if n_rows > max_rows:
        pick = rng.choice(n_rows, size=max_rows, replace=False)

    monos = _monomials(F, max_power)
    dkeys = sorted(dmap.keys())
    terms: List[DiscoveredTerm] = []
    columns: List[np.ndarray] = []
    seen = set()
    flat_s = [s.ravel()[pick] for s in smooth]
    flat_d = {k: v.ravel()[pick] for k, v in dmap.items()}
    for r in range(0, derivative_factors + 1):
        for combo in itertools.combinations_with_replacement(dkeys, r):
            for pw in monos:
                key = (pw, _sort_df(combo))
                if key in seen:
                    continue
                seen.add(key)
                col = np.ones(len(pick))
                for i, pp in enumerate(pw):
                    if pp:
                        col = col * flat_s[i] ** pp
                for k in combo:
                    col = col * flat_d[k]
                terms.append(DiscoveredTerm(pw, key[1]))
                columns.append(col)
    A = np.stack(columns, axis=1)
    B = np.stack([t.ravel()[pick] for t in targets], axis=1)
    return A, B, tcol[pick], terms


# ===========================================================================
# 7. Sparse regression: STLSQ + blocked CV + stability selection
# ===========================================================================

def _ridge(A: np.ndarray, b: np.ndarray, lam: float) -> np.ndarray:
    n_cols = A.shape[1]
    Aa = np.vstack([A, math.sqrt(lam) * np.eye(n_cols)])
    ba = np.concatenate([b, np.zeros(n_cols)])
    return np.linalg.lstsq(Aa, ba, rcond=None)[0]


def _stlsq(A: np.ndarray, b: np.ndarray, tau: float, lam: float, max_iter: int = 30) -> np.ndarray:
    K = A.shape[1]
    xi = _ridge(A, b, lam)
    keep = np.abs(xi) >= tau
    for _ in range(max_iter):
        if not keep.any():
            return np.zeros(K)
        xi = np.zeros(K)
        xi[keep] = _ridge(A[:, keep], b, lam)
        new_keep = keep & (np.abs(xi) >= tau)
        if np.array_equal(new_keep, keep):
            return xi
        keep = new_keep
    if not keep.any():
        return np.zeros(K)
    xi = np.zeros(K)
    xi[keep] = _ridge(A[:, keep], b, lam)
    return xi


def _sparse_regress(
    A: np.ndarray, b: np.ndarray, groups: np.ndarray, *, threshold: Optional[float],
    n_thresholds: int, cv_folds: int, n_bootstrap: int, stability: float, ridge: float,
    rng: np.random.Generator,
):
    n, K = A.shape
    cn = np.linalg.norm(A, axis=0)
    ok = cn > 1e-12 * max(cn.max(), _EPS)
    bn_ = float(np.linalg.norm(b))
    if bn_ <= 1e-8 * max(float(cn.max()), _EPS):
        raise ValueError("the target (time derivative) is zero to numerical precision: the field is static.")
    An = np.zeros_like(A)
    An[:, ok] = A[:, ok] / cn[ok]
    bn = b / bn_

    edges = np.quantile(groups, np.linspace(0, 1, cv_folds + 1)[1:-1]) if cv_folds > 1 else np.array([])
    fold = np.searchsorted(edges, groups, side="right") if cv_folds > 1 else np.zeros(n, int)

    def cv_curve(tau: float) -> Tuple[float, float]:
        errs = []
        for f in range(cv_folds):
            te = fold == f
            tr = ~te
            if te.sum() < 3 or tr.sum() < K:
                continue
            xi = _stlsq(An[tr], bn[tr], tau, ridge)
            errs.append(np.linalg.norm(bn[te] - An[te] @ xi) / max(np.linalg.norm(bn[te]), _EPS))
        if not errs:
            return np.inf, 0.0
        return float(np.mean(errs)), float(np.std(errs) / math.sqrt(len(errs)))

    if threshold is not None:
        tau = float(threshold)
        cv_mean, _ = cv_curve(tau)
    else:
        taus = np.geomspace(1e-3, 0.8, n_thresholds)
        stats = []
        for t in taus:
            xi = _stlsq(An, bn, t, ridge)
            nnz = int(np.count_nonzero(xi))
            if nnz == 0:
                continue
            m, se = cv_curve(t)
            stats.append((t, nnz, m, se))
        if not stats:
            raise ValueError("no non-trivial model found; the library may not describe these data")
        best = min(s[2] for s in stats)
        se_best = [s[3] for s in stats if s[2] == best][0]
        allowed = [s for s in stats if s[2] <= best + se_best]
        t_sel, _, cv_mean, _ = sorted(allowed, key=lambda s: (s[1], s[2]))[0]
        tau = float(t_sel)

    # Block bootstrap: weak-form boxes (and strong-form points) overlap heavily,
    # so resampling individual rows would badly under-estimate the variance.
    # Whole time-blocks are resampled instead.
    n_blocks = int(min(12, max(4, n // 20)))
    bedges = np.quantile(groups, np.linspace(0, 1, n_blocks + 1)[1:-1])
    block_of = np.searchsorted(bedges, groups, side="right")
    block_rows = [np.where(block_of == k)[0] for k in range(n_blocks)]
    block_rows = [r_ for r_ in block_rows if r_.size]

    def draw() -> np.ndarray:
        pick = rng.integers(0, len(block_rows), len(block_rows))
        return np.concatenate([block_rows[k] for k in pick])

    xi_full = _stlsq(An, bn, tau, ridge)
    inc = np.zeros(K)
    if n_bootstrap > 0:
        for _ in range(n_bootstrap):
            idx = draw()
            inc += (_stlsq(An[idx], bn[idx], tau, ridge) != 0)
        inc /= n_bootstrap
        support = np.where(inc >= stability)[0]
        if support.size == 0:
            support = np.where(xi_full != 0)[0]
    else:
        inc = (xi_full != 0).astype(float)
        support = np.where(xi_full != 0)[0]

    coef_n = np.zeros(K)
    std_n = np.zeros(K)
    if support.size:
        coef_n[support] = _ridge(An[:, support], bn, ridge)
        if n_bootstrap > 0:
            boots = []
            for _ in range(n_bootstrap):
                idx = draw()
                boots.append(_ridge(An[idx][:, support], bn[idx], ridge))
            std_n[support] = np.std(np.array(boots), axis=0)
    coef = np.zeros(K)
    std = np.zeros(K)
    coef[ok] = coef_n[ok] * bn_ / cn[ok]
    std[ok] = std_n[ok] * bn_ / cn[ok]
    rel = float(np.linalg.norm(bn - An @ coef_n))
    return coef, std, inc, rel, float(cv_mean), tau


# ===========================================================================
# 8. Public driver
# ===========================================================================

def _prepare(data: Any, coords: Sequence[Any], fields: Optional[Sequence[str]]):
    cs = [np.asarray(c, dtype=float).ravel() for c in coords]
    if len(cs) < 2:
        raise ValueError("coords must contain at least one spatial axis and the time axis (last).")
    for i, c in enumerate(cs):
        if c.size < 5:
            raise ValueError(f"axis {i} has fewer than 5 samples.")
        if not np.all(np.diff(c) > 0):
            raise ValueError(f"axis {i} must be strictly increasing.")
    grid = tuple(c.size for c in cs)
    if isinstance(data, Mapping):
        names = list(data.keys())
        arrays = [np.asarray(data[k], dtype=float) for k in names]
    elif (isinstance(data, (list, tuple)) and len(data) > 0
          and all(isinstance(a, np.ndarray) and a.ndim == len(cs) for a in data)):
        arrays = [np.asarray(a, dtype=float) for a in data]
        names = list(fields) if fields else (["u"] if len(arrays) == 1 else [f"u{i}" for i in range(len(arrays))])
    else:
        arrays = [np.asarray(data, dtype=float)]
        names = list(fields) if fields else ["u"]
    if fields and isinstance(data, Mapping):
        names = list(fields)
        arrays = [np.asarray(data[k], dtype=float) for k in names]
    if len(names) != len(arrays):
        raise ValueError("number of field names does not match number of arrays.")
    for n_, a in zip(names, arrays):
        if a.shape != grid:
            raise ValueError(f"field {n_!r} has shape {a.shape}, expected {grid} from coords.")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"field {n_!r} contains NaN/inf; interpolate or mask them first.")
    return np.stack(arrays), cs, names


def discover_pde(
    data: Any,
    coords: Sequence[Any],
    *,
    fields: Optional[Sequence[str]] = None,
    axes: Optional[Sequence[str]] = None,
    method: str = "auto",
    max_derivative: int = 3,
    max_power: int = 3,
    derivative_factors: int = 1,
    time_order: int = 1,
    periodic: Union[bool, Sequence[bool]] = False,
    noise_std: Union[None, float, Sequence[float]] = None,
    debias_noise: bool = True,
    threshold: Optional[float] = None,
    n_thresholds: int = 25,
    cv_folds: int = 5,
    n_bootstrap: int = 50,
    stability: float = 0.6,
    ridge: float = 1e-6,
    n_domains: Optional[int] = None,
    domain_size: Union[None, float, Sequence[int]] = None,
    test_function_power: Optional[int] = None,
    derivative_method: str = "savgol",
    window: Optional[int] = None,
    max_rows: int = 40000,
    seed: Optional[int] = 0,
    verbose: bool = False,
) -> DiscoveredPDE:
    """Discover a sparse PDE from gridded (noisy) data.

    Parameters
    ----------
    data : ndarray of shape ``(n_x1, ..., n_xd, n_t)`` for one field, or a
        ``{name: ndarray}`` dict / list of arrays for several coupled fields.
    coords : sequence of 1-D coordinate arrays ``[x1, ..., xd, t]`` (time last).
    method : ``"weak"`` | ``"strong"`` | ``"auto"`` (see module docstring).
    max_derivative : highest spatial derivative order in the library.
    max_power : highest total polynomial degree in the fields.
    derivative_factors : strong form only -- max number of derivative factors in
        a term (``2`` admits ``u_x^2``, ``u_x u_xx``, ...).
    time_order : 1 for ``u_t = ...``; 2 for ``u_tt = ...`` (wave-type).
    periodic : bool or per-spatial-axis flags (enables wrap-around smoothing and
        the spectral differentiator for the strong form).
    noise_std : known noise standard deviation (per field); estimated when None.
    debias_noise : weak form -- Hermite-correct ``u^p`` terms for the noise.
    threshold : fix the STLSQ threshold (relative contribution, 0..1); when None it
        is selected by blocked cross-validation + the one-SE rule.
    n_bootstrap, stability : stability selection (keep terms present in at least
        ``stability`` of ``n_bootstrap`` resamples).
    domain_size : weak form -- integration-box width as a fraction of each axis
        (or explicit per-axis point counts).  Larger boxes average more noise.
        ``None`` (default) adapts to the estimated noise: 0.2 for clean data,
        growing to 0.4 at ~10 % noise, with correspondingly more boxes.
    derivative_method : strong form -- ``"savgol"``, ``"spectral"`` (periodic
        axes) or ``"fd"``.
    """
    if method not in ("auto", "weak", "strong"):
        raise ValueError("method must be 'auto', 'weak' or 'strong'")
    if max_derivative < 1 or max_power < 1 or time_order not in (1, 2):
        raise ValueError("need max_derivative >= 1, max_power >= 1 and time_order in {1, 2}")
    U, cs, names = _prepare(data, coords, fields)
    F, d = U.shape[0], len(cs) - 1
    if axes is None:
        default = {1: ["x"], 2: ["x", "y"], 3: ["x", "y", "z"]}
        axes = (default.get(d) or [f"x{i + 1}" for i in range(d)]) + ["t"]
    axes = list(axes)
    if len(axes) != d + 1:
        raise ValueError(f"axes must have {d + 1} names (spatial..., time)")
    per = [bool(periodic)] * d if isinstance(periodic, (bool, np.bool_)) else [bool(x) for x in periodic]
    if len(per) != d:
        raise ValueError("periodic must be a bool or have one flag per spatial axis")
    rng = np.random.default_rng(seed)

    if noise_std is None:
        sig = [estimate_noise(U[i]) for i in range(F)]
    elif np.isscalar(noise_std):
        sig = [float(noise_std)] * F
    else:
        sig = [float(s) for s in noise_std]
        if len(sig) != F:
            raise ValueError("noise_std needs one value per field")
    rel_noise = max(s / max(float(np.std(U[i])), _EPS) for i, s in enumerate(sig))
    if verbose:
        print(f"[discover_pde] fields={names} noise~{[round(s, 5) for s in sig]} "
              f"(relative {rel_noise:.2%})")

    auto_boxes = domain_size is None
    if auto_boxes:
        domain_size = float(np.clip(0.2 + 2.0 * rel_noise, 0.2, 0.4))
    if isinstance(domain_size, (int, float)) and not isinstance(domain_size, bool):
        widths = []
        for a in range(d + 1):
            n_a = cs[a].size
            w = _odd(int(round(float(domain_size) * n_a)))
            w = min(max(w, 11), 101)
            w = min(w, n_a if n_a % 2 == 1 else n_a - 1)
            widths.append(max(w, 5))
    else:
        widths = [min(_odd(int(w)), cs[a].size) for a, w in enumerate(domain_size)]
        if len(widths) != d + 1:
            raise ValueError("domain_size needs one entry per axis (spatial..., time)")
    # noisier data -> average over more boxes as well
    n_dom_eff = n_domains
    if n_dom_eff is None and auto_boxes and rel_noise > 0.05:
        n_dom_eff = -1          # resolved against the library size inside run()

    notes: List[str] = []

    def run(which: str, dfac: Optional[int] = None) -> List[FieldEquation]:
        if which == "weak":
            A, B, grp, cols = _weak_system(
                U, cs, max_derivative=max_derivative, max_power=max_power,
                time_order=time_order, test_power=test_function_power, widths=widths,
                n_domains=(None if n_dom_eff == -1 else n_dom_eff), sigmas=sig,
                debias=debias_noise, rng=rng, boost_domains=(n_dom_eff == -1))
        else:
            A, B, grp, terms_ = _strong_system(
                U, cs, per, max_derivative=max_derivative, max_power=max_power,
                derivative_factors=(derivative_factors if dfac is None else dfac), time_order=time_order,
                method=derivative_method, window=window, max_rows=max_rows, rng=rng)
        out: List[FieldEquation] = []
        for fi in range(F):
            coef, std, inc, rel, cv, tau = _sparse_regress(
                A, B[:, fi], grp, threshold=threshold, n_thresholds=n_thresholds,
                cv_folds=cv_folds, n_bootstrap=n_bootstrap, stability=stability,
                ridge=ridge, rng=rng)
            merged: Dict[Any, List[float]] = {}
            if which == "weak":
                for k in np.where(coef != 0)[0]:
                    pw, al = cols[k]
                    for key, mult in _expand_conservative(pw, al).items():
                        s = merged.setdefault(key, [0.0, 0.0])
                        s[0] += coef[k] * mult
                        s[1] += (std[k] * abs(mult)) ** 2
                lib_names = {}
                for k, (pw, al) in enumerate(cols):
                    lab = _weak_label(pw, al, names, axes[:-1])
                    lib_names[lab] = float(inc[k])
            else:
                for k in np.where(coef != 0)[0]:
                    s = merged.setdefault((terms_[k].powers, terms_[k].dfactors), [0.0, 0.0])
                    s[0] += coef[k]
                    s[1] += std[k] ** 2
                lib_names = {terms_[k].label(names, axes[:-1]): float(inc[k]) for k in range(len(terms_))}
            keys = [k for k, v in merged.items() if abs(v[0]) > 0]
            tlist = [DiscoveredTerm(k[0], k[1]) for k in keys]
            out.append(FieldEquation(
                field=names[fi], time_order=time_order, terms=tlist,
                coefficients=np.array([merged[k][0] for k in keys]),
                coef_std=np.array([math.sqrt(merged[k][1]) for k in keys]),
                rel_residual=rel, cv_error=cv, threshold=tau,
                inclusion=lib_names, library_size=A.shape[1]))
        return out

    chosen = method
    if method == "auto":
        eq_weak = run("weak")
        chosen, eqs = "weak", eq_weak
        if rel_noise < 0.02:
            try:
                eq_strong = run("strong", dfac=max(derivative_factors, 2))
                if np.mean([e.cv_error for e in eq_strong]) < 0.9 * np.mean([e.cv_error for e in eq_weak]):
                    chosen, eqs = "strong", eq_strong
            except ValueError as exc:      # strong form unusable on this grid
                notes.append(f"strong form skipped: {exc}")
    else:
        eqs = run(method)

    warn: List[str] = list(notes)
    for e in eqs:
        if not e.terms:
            warn.append(f"[{e.field}] no terms survived: the data may be static, or the library too small.")
        if e.cv_error > 0.5:
            warn.append(
                f"[{e.field}] held-out error is {e.cv_error:.2f}: the equation is probably not in "
                "the library (or the noise is too high). Try method='weak', a larger domain_size, "
                "larger max_derivative/max_power, or more data.")
    if rel_noise < 0.01:
        for e in eqs:
            if e.cv_error > 0.02:
                warn.append(
                    f"[{e.field}] the data are nearly noise-free but the held-out error is "
                    f"{e.cv_error:.3f} with {len(e.terms)} terms: the true equation is likely "
                    "outside the library (e.g. non-conservative terms need method='strong' with "
                    "derivative_factors=2, or a larger max_derivative/max_power).")
    if rel_noise > 0.3:
        warn.append(f"estimated noise is {rel_noise:.0%} of the signal; recovery is unreliable.")
    for w in warn:
        warnings.warn(w, UserWarning, stacklevel=2)
    return DiscoveredPDE(fields=names, axes=axes, equations=eqs, method=chosen,
                         noise_level=sig, warnings=warn)


def _weak_label(powers: Tuple[int, ...], alpha: Tuple[int, ...],
                names: Sequence[str], axes: Sequence[str]) -> str:
    mono = DiscoveredTerm(powers).label(names, axes)
    if sum(alpha) == 0:
        return mono
    dsym = "".join(axes[a] * c for a, c in enumerate(alpha))
    return f"d_{dsym}({mono})"