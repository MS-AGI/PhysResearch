"""
physresearch/core/discovery_ode.py

Data -> ODE: discover a sparse system of ordinary differential equations from
(noisy) time series, with the same sparse-regression machinery as
:func:`physresearch.core.discovery.discover_pde` (STLSQ, blocked cross-validation,
block-bootstrap stability selection), but for data that depend on time only.

    dx_i/dt = sum_k c_k * prod_j x_j^{p_kj}              (time_order=1)
    d2x_i/dt2 = sum_k c_k * prod_j v_j^{p_kj},  v = (x, dx/dt)   (time_order=2)

Example::

    from physresearch.core.discovery_ode import discover_ode

    result = discover_ode({"x": x, "y": y, "z": z}, t, max_power=2)
    print(result.summary())
    traj = result.simulate([1.0, 1.0, 1.0], t_eval)   # roll the model out

Only NumPy and SciPy are needed; no deep-learning backend is involved.

Limits worth knowing
--------------------
* One trajectory per call, on a strictly increasing time grid (uniform grids give
  the most accurate derivatives).
* The library is polynomial in the state (and in the velocity for
  ``time_order=2``). Non-polynomial terms such as ``sin(x)`` are not searched.
* Derivatives are estimated numerically, so strongly noisy data need a smoother
  window or more samples; the reported coefficient spreads are bootstrap
  estimates, not guarantees.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from physresearch.core.discovery import (
    DiscoveredTerm,
    FieldEquation,
    _gcv_window,
    _monomials,
    _sparse_regress,
    estimate_noise,
    smooth_derivative,
)

__all__ = ["DiscoveredODE", "discover_ode"]


@dataclass
class DiscoveredODE:
    """Result of :func:`discover_ode`."""

    fields: List[str]                  # state names, e.g. ["x", "y", "z"]
    variables: List[str]               # library variables (fields, plus velocities if time_order=2)
    time_name: str
    time_order: int
    equations: List[FieldEquation]
    noise_level: List[float]
    warnings: List[str] = field(default_factory=list)

    # ------------------------------------------------------------------ text
    @property
    def cv_error(self) -> float:
        return float(np.mean([e.cv_error for e in self.equations]))

    @property
    def n_terms(self) -> int:
        return sum(len(e.terms) for e in self.equations)

    def _lhs(self, eq: FieldEquation, latex: bool = False) -> str:
        sub = self.time_name * eq.time_order
        return f"{eq.field}_{{{sub}}}" if latex else f"{eq.field}_{sub}"

    def _label(self, term: DiscoveredTerm, latex: bool) -> str:
        return (term.latex if latex else term.label)(self.variables, [])

    def _rhs(self, eq: FieldEquation, precision: int, latex: bool) -> str:
        if not eq.terms:
            return "0"
        order = sorted(range(len(eq.terms)),
                       key=lambda i: (sum(eq.terms[i].powers), self._label(eq.terms[i], False)))
        out = ""
        for n, i in enumerate(order):
            c = float(eq.coefficients[i])
            mag = f"{abs(c):.{precision}g}"
            lab = self._label(eq.terms[i], latex)
            body = mag if lab == "1" else f"{mag} {lab}"
            out += (("-" if c < 0 else "") + body) if n == 0 else ((" - " if c < 0 else " + ") + body)
        return out

    def equation(self, precision: int = 4) -> str:
        """Plain-text system, one line per state."""
        return "\n".join(f"{self._lhs(e)} = {self._rhs(e, precision, False)}" for e in self.equations)

    def to_latex(self, precision: int = 4) -> str:
        return " \\\\\n".join(f"{self._lhs(e, True)} = {self._rhs(e, precision, True)}"
                             for e in self.equations)

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.equation()

    def summary(self) -> str:
        lines = [f"Discovered ODE  (time_order={self.time_order})", self.equation(), ""]
        for e, s in zip(self.equations, self.noise_level):
            lines.append(f"[{e.field}] noise~{s:.3g}  terms={len(e.terms)}/{e.library_size}  "
                         f"rel.residual={e.rel_residual:.3g}  cv.error={e.cv_error:.3g}")
            for i, t in enumerate(e.terms):
                lines.append(f"    {self._label(t, False):<14s} "
                             f"{e.coefficients[i]: .5g} +/- {e.coef_std[i]:.2g}")
        for w in self.warnings:
            lines.append(f"WARNING: {w}")
        return "\n".join(lines)

    # ------------------------------------------------------------- accessors
    def coefficients(self) -> Dict[str, Dict[str, float]]:
        """``{state: {term label: coefficient}}`` for the discovered terms."""
        return {e.field: {self._label(t, False): float(c) for t, c in zip(e.terms, e.coefficients)}
                for e in self.equations}

    # ------------------------------------------------------------- evaluation
    def rhs(self, state: Sequence[float]) -> np.ndarray:
        """Right-hand side at ``state`` (the fields, then the velocities if
        ``time_order=2``): derivative of each field (order 1) or second
        derivative of each field (order 2)."""
        s = np.asarray(state, dtype=float)
        if s.shape[-1] != len(self.variables):
            raise ValueError(f"state needs {len(self.variables)} entries {self.variables}, got {s.shape[-1]}")
        out = []
        for e in self.equations:
            total = np.zeros(s.shape[:-1])
            for t, c in zip(e.terms, e.coefficients):
                term = np.ones(s.shape[:-1])
                for j, p in enumerate(t.powers):
                    if p:
                        term = term * s[..., j] ** p
                total = total + c * term
            out.append(total)
        return np.stack(out, axis=-1)

    def simulate(self, initial: Sequence[float], t_eval: Sequence[float], *,
                 rtol: float = 1e-9, atol: float = 1e-11) -> np.ndarray:
        """Integrate the discovered system. Returns an array ``(len(t_eval), n_states)``.

        ``initial`` is the field values (order 1) or the fields followed by their
        velocities (order 2); the returned columns have the same layout.
        """
        from scipy.integrate import solve_ivp

        y0 = np.asarray(initial, dtype=float)
        n = len(self.variables)
        if y0.shape != (n,):
            raise ValueError(f"initial needs {n} entries {self.variables}")
        t_eval = np.asarray(t_eval, dtype=float)
        if self.time_order == 1:
            fun = lambda _t, y: self.rhs(y)
        else:
            F = len(self.fields)
            fun = lambda _t, y: np.concatenate([y[F:], self.rhs(y)])
        sol = solve_ivp(fun, (float(t_eval[0]), float(t_eval[-1])), y0, t_eval=t_eval,
                        method="DOP853", rtol=rtol, atol=atol)
        if not sol.success:
            raise RuntimeError(f"integration of the discovered ODE failed: {sol.message}")
        return sol.y.T


# ===========================================================================
def _prepare_series(data: Any, t: Any, fields: Optional[Sequence[str]]):
    t = np.asarray(t, dtype=float).ravel()
    if not np.all(np.isfinite(t)):
        raise ValueError("t contains non-finite values")
    if t.size < 20:
        raise ValueError("need at least 20 time samples")
    if not np.all(np.diff(t) > 0):
        raise ValueError("t must be strictly increasing")

    if isinstance(data, Mapping):
        names = list(fields) if fields is not None else list(data.keys())
        arrays = [np.asarray(data[k], dtype=float).ravel() for k in names]
    elif isinstance(data, (list, tuple)):
        arrays = [np.asarray(a, dtype=float).ravel() for a in data]
        names = list(fields) if fields is not None else (
            ["x"] if len(arrays) == 1 else [f"x{i + 1}" for i in range(len(arrays))])
    else:
        a = np.asarray(data, dtype=float)
        if a.ndim == 1:
            arrays = [a]
        elif a.ndim == 2 and a.shape[0] == t.size:
            arrays = [a[:, j] for j in range(a.shape[1])]       # (n_t, n_fields)
        else:
            raise ValueError("array data must have shape (n_t,) or (n_t, n_fields)")
        names = list(fields) if fields is not None else (
            ["x"] if len(arrays) == 1 else [f"x{i + 1}" for i in range(len(arrays))])
    if len(names) != len(arrays):
        raise ValueError("fields must name every series")
    for nm, a in zip(names, arrays):
        if a.size != t.size:
            raise ValueError(f"series {nm!r} has {a.size} samples but t has {t.size}")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"series {nm!r} contains non-finite values")
    return np.stack(arrays), t, names


def discover_ode(
    data: Any,
    t: Any,
    *,
    fields: Optional[Sequence[str]] = None,
    time_order: int = 1,
    max_power: int = 3,
    time_name: str = "t",
    derivative_method: str = "savgol",
    window: Optional[int] = None,
    noise_std: Optional[Sequence[float]] = None,
    threshold: Optional[float] = None,
    n_thresholds: int = 25,
    cv_folds: int = 5,
    n_bootstrap: int = 50,
    stability: float = 0.6,
    ridge: float = 1e-6,
    seed: Optional[int] = 0,
) -> DiscoveredODE:
    """Discover a sparse polynomial ODE system from one time series.

    Parameters
    ----------
    data : ``{name: series}``, a list of series, an array of shape ``(n_t,)`` for
        one state, or ``(n_t, n_states)`` for several.
    t : strictly increasing 1-D time array.
    time_order : 1 for ``x' = f(x)``; 2 for ``x'' = f(x, x')`` (oscillators).
    max_power : highest total polynomial degree in the library variables.
    derivative_method : ``"savgol"`` (noise-robust local polynomial, default) or
        ``"fd"`` (plain central differences; fine for clean data).
    window : Savitzky-Golay window in samples; chosen by cross-validation when None.
    noise_std : known noise level per state; estimated when None (reported only).
    threshold, n_thresholds, cv_folds, n_bootstrap, stability, ridge, seed :
        sparse-regression controls, as in :func:`discover_pde`.
    """
    if time_order not in (1, 2):
        raise ValueError("time_order must be 1 or 2")
    if max_power < 1:
        raise ValueError("max_power must be >= 1")
    if derivative_method not in ("savgol", "fd"):
        raise ValueError("derivative_method must be 'savgol' or 'fd'")
    U, tg, names = _prepare_series(data, t, fields)
    F = U.shape[0]
    rng = np.random.default_rng(seed)

    if noise_std is None:
        sig = [estimate_noise(U[i]) for i in range(F)]
    else:
        sig = [float(s) for s in np.atleast_1d(noise_std)]
        if len(sig) == 1:
            sig = sig * F
        if len(sig) != F:
            raise ValueError("noise_std needs one value per state")

    method = "fd" if derivative_method == "fd" else "savgol"
    windows = [window if window is not None else _gcv_window(U[i], 0, 3, False) for i in range(F)]

    def deriv(i: int, order: int) -> np.ndarray:
        return smooth_derivative(U[i], tg, axis=0, order=order, method=method,
                                 window=windows[i], periodic=False)

    smooth = [deriv(i, 0) for i in range(F)]
    if time_order == 1:
        variables = list(names)
        columns_src = smooth
        targets = [deriv(i, 1) for i in range(F)]
        trim_order = 1
    else:
        variables = list(names) + [f"{n}_{time_name}" for n in names]
        columns_src = smooth + [deriv(i, 1) for i in range(F)]
        targets = [deriv(i, 2) for i in range(F)]
        trim_order = 2
    if method == "savgol":
        w = max(windows)
        trim = int(w * (1.0 + 0.5 * max(trim_order - 1, 0)) // 2) + 1
    else:
        trim = trim_order + 1
    if tg.size - 2 * trim < 10:
        raise ValueError("data too short after trimming the smoothing boundary; use more samples "
                         "or a smaller window")
    sl = slice(trim, -trim)
    cols_src = [c[sl] for c in columns_src]
    targets = [b[sl] for b in targets]
    rows_t = tg[sl]

    monos = _monomials(len(variables), max_power)
    terms = [DiscoveredTerm(p) for p in monos]
    A = np.ones((rows_t.size, len(monos)))
    for k, p in enumerate(monos):
        for j, pp in enumerate(p):
            if pp:
                A[:, k] = A[:, k] * cols_src[j] ** pp
    labels = [tm.label(variables, []) for tm in terms]

    equations: List[FieldEquation] = []
    for i in range(F):
        coef, std, inc, rel, cv, tau = _sparse_regress(
            A, targets[i], rows_t, threshold=threshold, n_thresholds=n_thresholds,
            cv_folds=cv_folds, n_bootstrap=n_bootstrap, stability=stability, ridge=ridge, rng=rng)
        keep = np.where(coef != 0)[0]
        equations.append(FieldEquation(
            field=names[i], time_order=time_order, terms=[terms[k] for k in keep],
            coefficients=coef[keep], coef_std=std[keep], rel_residual=rel, cv_error=cv,
            threshold=tau, inclusion={labels[k]: float(inc[k]) for k in range(len(labels))},
            library_size=A.shape[1]))

    warn: List[str] = []
    for e in equations:
        if not e.terms:
            warn.append(f"[{e.field}] no terms survived: the data may be static, or the library too small.")
        if e.cv_error > 0.5:
            warn.append(f"[{e.field}] held-out error is {e.cv_error:.2f}: the equation is probably not "
                        "in the library (or the noise is too high). Try a larger max_power, "
                        "time_order=2, or more data.")
    for w_ in warn:
        warnings.warn(w_, UserWarning, stacklevel=2)
    return DiscoveredODE(fields=names, variables=variables, time_name=time_name,
                         time_order=time_order, equations=equations, noise_level=sig, warnings=warn)