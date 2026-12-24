"""Shared plumbing for the uncertainty tools: one object (:class:`Problem`) that every method consumes.

A *problem* is a weighted residual function ``r(theta)`` (model minus data, divided by the 1-sigma noise) over
the **free** parameters. It is built from

* a model ``model(x, *theta)`` with data ``x, y`` and noise ``sigma`` (the same convention as
  :func:`physresearch.experiment.curve_fit`), or
* an existing :class:`physresearch.experiment.FitResult`, or
* a bare ``residuals(theta)`` callable, which is how an inverse problem whose forward map is a PDE or ODE
  solve enters: the callable runs the solver and returns ``(simulated - observed) / sigma``.

Noise convention.  With ``sigma`` given the noise is *known*: ``chi2 = |r|^2`` is a log-likelihood
(``-chi2/2``) and the Fisher covariance is used as it stands.  Without ``sigma`` the noise level is
*unknown*: the covariance is scaled by ``chi2/dof`` and the Bayesian likelihood marginalises the noise
variance with a Jeffreys prior, ``log L = -(n/2) log chi2``.  Everything NumPy/SciPy.
"""
from __future__ import annotations

import math
import warnings
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import optimize

from physresearch.experiment.fitting import _param_names, _setup_params

__all__ = ["Problem", "as_problem", "numerical_jacobian", "numerical_hessian"]

ArrayLike = Union[Sequence[float], np.ndarray]


# ----------------------------------------------------------------------------- finite differences
def _step(p: np.ndarray, rel_step: float, k: int) -> float:
    scale = abs(float(p[k]))
    if scale == 0.0:
        scale = max(float(np.max(np.abs(p))), 1.0)
    return rel_step * scale


def numerical_jacobian(f: Callable[[np.ndarray], Any], p: ArrayLike, rel_step: float = 1e-5) -> np.ndarray:
    """Central-difference Jacobian of a vector function ``f(p)``, shape ``(len(f(p)), len(p))``.

    Raise ``rel_step`` (e.g. ``1e-4``) when ``f`` is itself a numerical solve with a loose tolerance.
    """
    p = np.atleast_1d(np.asarray(p, dtype=float)).ravel()
    f0 = np.atleast_1d(np.asarray(f(p), dtype=float)).ravel()
    J = np.empty((f0.size, p.size))
    for k in range(p.size):
        h = _step(p, rel_step, k)
        pp, pm = p.copy(), p.copy()
        pp[k] += h
        pm[k] -= h
        fp = np.atleast_1d(np.asarray(f(pp), dtype=float)).ravel()
        fm = np.atleast_1d(np.asarray(f(pm), dtype=float)).ravel()
        J[:, k] = (fp - fm) / (2.0 * h)
    return J


def numerical_hessian(f: Callable[[np.ndarray], float], p: ArrayLike, rel_step: float = 1e-4) -> np.ndarray:
    """Central-difference Hessian of a scalar function ``f(p)``."""
    p = np.atleast_1d(np.asarray(p, dtype=float)).ravel()
    n = p.size
    h = np.array([_step(p, rel_step, k) for k in range(n)])
    f0 = float(f(p))
    H = np.empty((n, n))
    for i in range(n):
        ei = np.zeros(n)
        ei[i] = h[i]
        H[i, i] = (float(f(p + ei)) - 2.0 * f0 + float(f(p - ei))) / h[i] ** 2
        for j in range(i + 1, n):
            ej = np.zeros(n)
            ej[j] = h[j]
            H[i, j] = H[j, i] = (float(f(p + ei + ej)) - float(f(p + ei - ej))
                                 - float(f(p - ei + ej)) + float(f(p - ei - ej))) / (4.0 * h[i] * h[j])
    return H


# ----------------------------------------------------------------------------- the problem object
class Problem:
    """Weighted least-squares problem over the free parameters (see the module docstring).

    Attributes
    ----------
    names : free parameter names;  ``theta0`` : starting values;  ``lo`` / ``hi`` : bounds
    n : number of data (residuals);  ``sigma_known`` : whether the residuals carry absolute 1-sigma errors
    fixed : ``{name: value}`` parameters held constant (reported, never varied)
    """

    def __init__(self, residuals: Callable[[np.ndarray], Any], theta: ArrayLike, names: Sequence[str], *,
                 n: Optional[int] = None, sigma_known: bool = True, lo: Optional[ArrayLike] = None,
                 hi: Optional[ArrayLike] = None, fixed: Optional[Dict[str, float]] = None,
                 model: Optional[Callable[..., Any]] = None, x: Any = None, y: Any = None, sigma: Any = None,
                 jac: Optional[Callable[[np.ndarray], np.ndarray]] = None, label: str = "problem") -> None:
        self._res = residuals
        self.theta0 = np.atleast_1d(np.asarray(theta, dtype=float)).ravel().copy()
        self.names = list(names)
        if len(self.names) != self.theta0.size:
            raise ValueError(f"{len(self.names)} names for {self.theta0.size} parameters")
        r0 = np.atleast_1d(np.asarray(residuals(self.theta0), dtype=float)).ravel()
        if not np.all(np.isfinite(r0)):
            raise ValueError("residuals are not finite at the starting parameters")
        self.n = int(r0.size if n is None else n)
        self.sigma_known = bool(sigma_known)
        p = self.theta0.size
        self.lo = np.full(p, -np.inf) if lo is None else np.broadcast_to(np.asarray(lo, float), (p,)).copy()
        self.hi = np.full(p, np.inf) if hi is None else np.broadcast_to(np.asarray(hi, float), (p,)).copy()
        self.fixed = dict(fixed or {})
        self.model, self.x, self.y, self.sigma = model, x, y, sigma
        self._jac = jac
        self.label = label
        self._best: Optional[Tuple[np.ndarray, float, bool]] = None

    # ------------------------------------------------------------------ basics
    @property
    def n_params(self) -> int:
        return self.theta0.size

    @property
    def dof(self) -> int:
        return self.n - self.n_params

    def residuals(self, q: ArrayLike) -> np.ndarray:
        return np.atleast_1d(np.asarray(self._res(np.asarray(q, dtype=float)), dtype=float)).ravel()

    def chi2(self, q: ArrayLike) -> float:
        r = self.residuals(q)
        return float(r @ r)

    def loglike(self, q: ArrayLike) -> float:
        """Gaussian log-likelihood up to a constant: ``-chi2/2`` (known noise) or ``-(n/2) log chi2`` (unknown)."""
        c = self.chi2(q)
        if not np.isfinite(c):
            return -np.inf
        if self.sigma_known:
            return -0.5 * c
        return -0.5 * self.n * math.log(max(c, np.finfo(float).tiny))

    def jacobian(self, q: ArrayLike, rel_step: float = 1e-5) -> np.ndarray:
        """``d r / d theta`` of the weighted residuals, shape ``(n, n_params)``."""
        q = np.asarray(q, dtype=float)
        if self._jac is not None:
            return np.asarray(self._jac(q), dtype=float)
        return numerical_jacobian(self.residuals, q, rel_step)

    def noise_variance(self, chi2_min: float) -> float:
        """Scale factor applied to the Fisher covariance: 1 for known noise, ``chi2/dof`` otherwise."""
        if self.sigma_known:
            return 1.0
        return chi2_min / self.dof if self.dof > 0 else float("nan")

    # ------------------------------------------------------------------ optimisation
    def fit(self, start: Optional[ArrayLike] = None, fixed: Optional[Dict[int, float]] = None,
            max_nfev: Optional[int] = None) -> Tuple[np.ndarray, float, bool]:
        """Least squares from ``start`` with the parameters in ``fixed`` (``{index: value}``) held constant.

        Returns the full parameter vector, ``chi2`` and a success flag."""
        base = (self.theta0 if start is None else np.asarray(start, dtype=float)).copy()
        fixed = dict(fixed or {})
        for i, v in fixed.items():
            base[i] = v
        free = np.array([i for i in range(self.n_params) if i not in fixed], dtype=int)
        if free.size == 0:
            return base, self.chi2(base), True
        lo, hi = self.lo[free], self.hi[free]
        x0 = base[free].copy()
        width = np.where(np.isfinite(hi - lo), hi - lo, 1.0)
        x0 = np.minimum(np.maximum(x0, lo + 1e-9 * width), hi - 1e-9 * width)

        def g(z: np.ndarray) -> np.ndarray:
            p = base.copy()
            p[free] = z
            return self.residuals(p)

        bounded = bool(np.any(np.isfinite(lo)) or np.any(np.isfinite(hi)))
        method = "trf" if bounded or self.n < free.size else "lm"
        try:
            res = optimize.least_squares(g, x0, bounds=(lo, hi), method=method, x_scale="jac", max_nfev=max_nfev)
        except (ValueError, FloatingPointError) as exc:  # pragma: no cover - solver specific failures
            warnings.warn(f"least-squares refit failed: {exc}", RuntimeWarning, stacklevel=2)
            return base, self.chi2(base), False
        out = base.copy()
        out[free] = res.x
        r = self.residuals(out)
        return out, float(r @ r), bool(res.success)

    def best(self) -> Tuple[np.ndarray, float]:
        """Best-fit parameters and ``chi2`` (computed once from ``theta0`` and cached)."""
        if self._best is None:
            q, c, ok = self.fit()
            if not ok:
                warnings.warn("the least-squares refit did not report convergence; results are evaluated at its "
                              "last iterate", RuntimeWarning, stacklevel=2)
            self._best = (q, c, ok)
        return self._best[0], self._best[1]

    def at(self, theta: ArrayLike) -> "Problem":
        """Pin the 'best' point to ``theta`` without refitting (evaluate everything exactly there)."""
        q = np.asarray(theta, dtype=float).copy()
        self._best = (q, self.chi2(q), True)
        return self

    def __repr__(self) -> str:
        return (f"Problem({self.label}: n={self.n}, free={self.names}, "
                f"{'known' if self.sigma_known else 'unknown'} noise)")


# ----------------------------------------------------------------------------- construction
def _effective_sigma(fit: Any) -> Optional[np.ndarray]:
    """1-sigma y-errors of a fit, with x-errors folded in by the effective-variance method."""
    yerr = None if fit.yerr is None else np.asarray(fit.yerr, dtype=float)
    if getattr(fit, "xerr", None) is None:
        return yerr
    x = np.asarray(fit.x, dtype=float)
    h = 1e-6 * np.maximum(np.abs(x), 1.0)
    dfdx = (np.asarray(fit.model(x + h, *fit.values), dtype=float)
            - np.asarray(fit.model(x - h, *fit.values), dtype=float)) / (2.0 * h)
    base = np.zeros_like(x) if yerr is None else yerr ** 2
    return np.sqrt(base + (dfdx * np.asarray(fit.xerr, dtype=float)) ** 2)


def _from_fit(fit: Any) -> Problem:
    names_all = list(fit.names)
    free = [names_all.index(k) for k in fit.free_names]
    base = np.asarray(fit.values, dtype=float).copy()
    sig = _effective_sigma(fit)
    w = np.ones(fit.n) if sig is None else 1.0 / sig
    x, y, model = np.asarray(fit.x, dtype=float), np.asarray(fit.y, dtype=float), fit.model

    def resid(q: np.ndarray) -> np.ndarray:
        p = base.copy()
        p[free] = q
        return (np.asarray(model(x, *p), dtype=float) - y) * w

    prob = Problem(resid, base[free], [names_all[i] for i in free], sigma_known=bool(fit.absolute_sigma),
                   fixed=dict(fit.fixed), model=model, x=x, y=y, sigma=sig, label="fit")
    return prob.at(base[free])


def as_problem(model: Any = None, x: Any = None, y: Any = None, sigma: Any = None, *, theta: Any = None,
               residuals: Optional[Callable[[np.ndarray], Any]] = None, names: Optional[Sequence[str]] = None,
               bounds: Any = None, fixed: Optional[Dict[str, float]] = None,
               sigma_known: Optional[bool] = None, jac: Optional[Callable[..., Any]] = None,
               refit: bool = True) -> Problem:
    """Build a :class:`Problem` from whatever the caller has.

    ``model`` may be a :class:`Problem` (returned unchanged), a :class:`physresearch.experiment.FitResult`, or a callable
    ``model(x, *theta)`` used with ``x``, ``y`` and ``sigma``. Pass ``residuals=callable(theta)`` instead to wrap
    any forward solver. ``theta`` is the best-fit value (or a start); it is polished by a least-squares refit
    unless ``refit=False``, in which case every quantity is evaluated exactly at ``theta``.
    ``bounds`` and ``fixed`` follow :func:`physresearch.experiment.curve_fit`; ``sigma_known`` overrides the noise
    convention (default: known when ``sigma`` is given). ``jac(x, *theta)`` is an optional analytic model Jacobian.
    """
    if isinstance(model, Problem):
        return model
    if model is not None and hasattr(model, "free_names") and hasattr(model, "values") and hasattr(model, "chi2"):
        prob = _from_fit(model)
        return prob if not refit else _polished(prob)

    if residuals is not None:
        if theta is None:
            raise ValueError("residuals=... needs the parameter vector theta (best fit or a start)")
        if isinstance(theta, dict):
            names = list(theta.keys()) if names is None else list(names)
            theta = [theta[k] for k in names]
        th = np.atleast_1d(np.asarray(theta, dtype=float)).ravel()
        nm = list(names) if names is not None else [f"p{i}" for i in range(th.size)]
        lo, hi = _bounds_arrays(nm, bounds)
        fx = dict(fixed or {})
        free = [i for i, k in enumerate(nm) if k not in fx]
        full = th.copy()
        for k, v in fx.items():
            full[nm.index(k)] = v

        def resid(q: np.ndarray) -> np.ndarray:
            p = full.copy()
            p[free] = q
            return np.atleast_1d(np.asarray(residuals(p), dtype=float)).ravel()

        prob = Problem(resid, full[free], [nm[i] for i in free], sigma_known=True if sigma_known is None else sigma_known,
                       lo=lo[free], hi=hi[free], fixed=fx, label="residuals")
        return _polished(prob) if refit else prob.at(prob.theta0)

    if not callable(model):
        raise TypeError("give a model callable (with x, y), a FitResult, a Problem, or residuals=...")
    if x is None or y is None:
        raise ValueError("a model callable needs the data x and y")
    xa = np.atleast_1d(np.asarray(x, dtype=float))
    ya = np.atleast_1d(np.asarray(y, dtype=float))
    if xa.shape[0] != ya.shape[0]:
        raise ValueError("x and y must have the same length")
    n = ya.shape[0]
    if sigma is None:
        w, known = np.ones(n), False
    else:
        s = np.asarray(sigma, dtype=float)
        s = np.full(n, float(s)) if s.ndim == 0 else s
        if s.shape != (n,) or np.any(s <= 0) or not np.all(np.isfinite(s)):
            raise ValueError("sigma must be a positive scalar or one positive value per data point")
        w, known = 1.0 / s, True
    if sigma_known is not None:
        known = bool(sigma_known)
    p0 = theta
    if p0 is None:
        raise ValueError("theta (best-fit values or a starting guess) is required")
    pnames, p_init, lo, hi, free_idx, fixed_vals = _setup_params(model, p0, bounds, fixed, names)

    def full(q: np.ndarray) -> np.ndarray:
        p = fixed_vals.copy()
        p[free_idx] = q
        return p

    wb = w.reshape((-1,) + (1,) * (ya.ndim - 1))

    def resid(q: np.ndarray) -> np.ndarray:
        return ((np.asarray(model(xa, *full(q)), dtype=float).reshape(ya.shape) - ya) * wb).ravel()

    jac_fn = None
    if jac is not None:
        def jac_fn(q: np.ndarray) -> np.ndarray:  # noqa: F811
            return np.asarray(jac(xa, *full(q)), dtype=float)[:, free_idx] * w[:, None]

    fx = {pnames[i]: float(fixed_vals[i]) for i in range(len(pnames)) if i not in set(free_idx.tolist())}
    prob = Problem(resid, p_init[free_idx], [pnames[i] for i in free_idx], n=ya.size, sigma_known=known,
                   lo=lo[free_idx], hi=hi[free_idx], fixed=fx, model=model, x=xa, y=ya,
                   sigma=None if sigma is None else 1.0 / w, jac=jac_fn, label="model")
    return _polished(prob) if refit else prob.at(prob.theta0)


def _bounds_arrays(names: Sequence[str], bounds: Any) -> Tuple[np.ndarray, np.ndarray]:
    lo = np.full(len(names), -np.inf)
    hi = np.full(len(names), np.inf)
    if isinstance(bounds, dict):
        for k, (a, b) in bounds.items():
            if k not in names:
                raise ValueError(f"bounds for unknown parameter {k!r}")
            lo[list(names).index(k)], hi[list(names).index(k)] = a, b
    elif bounds is not None:
        a, b = bounds
        lo = np.broadcast_to(np.asarray(a, dtype=float), (len(names),)).copy()
        hi = np.broadcast_to(np.asarray(b, dtype=float), (len(names),)).copy()
    return lo, hi


def _polished(prob: Problem) -> Problem:
    prob.best()
    return prob