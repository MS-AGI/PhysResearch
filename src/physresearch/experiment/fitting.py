"""Least-squares fitting for experimental data (NumPy/SciPy only).

* :func:`curve_fit`   weighted nonlinear least squares with bounds, fixed parameters, robust losses
  and a proper covariance matrix.
* :func:`odr_fit`     orthogonal-distance regression: errors in **both** x and y, any model.
* :func:`york_fit`    exact straight-line fit with x/y errors and their correlation (York et al. 2004).
* :func:`linear_fit`, :func:`poly_fit`   closed-form weighted linear / polynomial fits.
* :class:`FitResult`  parameters, uncertainties, covariance, chi-square, p-value, AIC/BIC, residual
  diagnostics, confidence and prediction bands.
* :func:`compare_models`, :func:`f_test`, :func:`likelihood_ratio_test`  model selection.

Conventions: ``yerr`` / ``xerr`` are 1-sigma standard deviations. With ``absolute_sigma=True`` (the default
when ``yerr`` is given) the covariance is used as is and chi-square is a meaningful goodness-of-fit
statistic. With ``absolute_sigma=False`` (the default without ``yerr``) the covariance is scaled by the
reduced chi-square, exactly as :func:`scipy.optimize.curve_fit` does.
"""
from __future__ import annotations

import inspect
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import optimize, sparse, stats

__all__ = [
    "FitResult", "curve_fit", "odr_fit", "york_fit", "linear_fit", "poly_fit",
    "ModelComparison", "compare_models", "akaike_weights", "f_test", "likelihood_ratio_test",
    "residual_diagnostics",
]

ArrayLike = Union[Sequence[float], np.ndarray]


# ----------------------------------------------------------------------------- helpers
def _as_float_array(a: Any, name: str) -> np.ndarray:
    arr = np.asarray(a, dtype=float)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    return arr


def _sigma_array(err: Optional[ArrayLike], n: int, name: str) -> Optional[np.ndarray]:
    if err is None:
        return None
    s = np.asarray(err, dtype=float)
    if s.ndim == 0:
        s = np.full(n, float(s))
    if s.shape != (n,):
        raise ValueError(f"{name} must be a scalar or have shape ({n},), got {s.shape}")
    if not np.all(np.isfinite(s)) or np.any(s <= 0):
        raise ValueError(f"{name} must be finite and strictly positive")
    return s


def _param_names(model: Callable, n_params: Optional[int], names: Optional[Sequence[str]]) -> List[str]:
    if names is not None:
        return list(names)
    try:
        sig = inspect.signature(model)
        params = [p for p in sig.parameters.values()
                  if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
        out = [p.name for p in params[1:]]
        if n_params is None or len(out) == n_params:
            return out
    except (TypeError, ValueError):
        pass
    if n_params is None:
        raise ValueError("cannot infer parameter names: pass p0 or param_names")
    return [f"p{i}" for i in range(n_params)]


def _pinv_cov(J: np.ndarray) -> Tuple[np.ndarray, int]:
    """``(J^T J)^-1`` through the SVD; returns the covariance and the numerical rank."""
    _, s, vt = np.linalg.svd(J, full_matrices=False)
    if s.size == 0:
        return np.zeros((0, 0)), 0
    tol = np.finfo(float).eps * max(J.shape) * s[0]
    keep = s > tol
    vt = vt[keep]
    cov = (vt.T / s[keep] ** 2) @ vt
    return cov, int(keep.sum())


def _numeric_jacobian(f: Callable[[np.ndarray], np.ndarray], p: np.ndarray) -> np.ndarray:
    f0 = np.asarray(f(p), dtype=float)
    J = np.empty((f0.size, p.size))
    for k in range(p.size):
        h = 1e-6 * max(abs(p[k]), 1e-3)
        pp, pm = p.copy(), p.copy()
        pp[k] += h
        pm[k] -= h
        J[:, k] = (np.asarray(f(pp)) - np.asarray(f(pm))) / (2 * h)
    return J


# ----------------------------------------------------------------------------- FitResult
@dataclass
class FitResult:
    """Outcome of a fit. ``params`` / ``errors`` are dictionaries keyed by parameter name."""

    names: List[str]
    values: np.ndarray
    cov: np.ndarray
    chi2: float
    dof: int
    n: int
    model: Callable[..., np.ndarray]
    x: np.ndarray
    y: np.ndarray
    yerr: Optional[np.ndarray] = None
    xerr: Optional[np.ndarray] = None
    absolute_sigma: bool = False
    residuals: np.ndarray = field(default_factory=lambda: np.zeros(0))
    weighted_residuals: np.ndarray = field(default_factory=lambda: np.zeros(0))
    x_adjusted: Optional[np.ndarray] = None
    fixed: Dict[str, float] = field(default_factory=dict)
    free_names: List[str] = field(default_factory=list)
    jac: Optional[np.ndarray] = None
    success: bool = True
    message: str = ""
    method: str = "least_squares"
    n_free: int = 0

    # ------------------------------------------------------------------ parameter access
    @property
    def params(self) -> Dict[str, float]:
        return {k: float(v) for k, v in zip(self.names, self.values)}

    @property
    def errors(self) -> Dict[str, float]:
        sd = np.sqrt(np.clip(np.diag(self.cov), 0.0, None))
        return {k: float(v) for k, v in zip(self.names, sd)}

    @property
    def stderr(self) -> np.ndarray:
        return np.sqrt(np.clip(np.diag(self.cov), 0.0, None))

    @property
    def correlation(self) -> np.ndarray:
        sd = self.stderr
        with np.errstate(divide="ignore", invalid="ignore"):
            c = self.cov / np.outer(sd, sd)
        c[~np.isfinite(c)] = 0.0
        np.fill_diagonal(c, np.where(sd > 0, 1.0, 0.0))
        return c

    def __getitem__(self, name: str) -> float:
        return self.params[name]

    # ------------------------------------------------------------------ goodness of fit
    @property
    def rss(self) -> float:
        return float(np.sum(self.residuals ** 2))

    @property
    def reduced_chi2(self) -> float:
        return float(self.chi2 / self.dof) if self.dof > 0 else float("nan")

    @property
    def p_value(self) -> float:
        """Probability of a chi-square at least this large if the model and ``yerr`` are right.

        Only meaningful when ``yerr`` was supplied as absolute 1-sigma errors.
        """
        if self.dof <= 0 or self.yerr is None:
            return float("nan")
        return float(stats.chi2.sf(self.chi2, self.dof))

    @property
    def r_squared(self) -> float:
        ss_tot = float(np.sum((self.y - np.mean(self.y)) ** 2))
        return float(1.0 - self.rss / ss_tot) if ss_tot > 0 else float("nan")

    @property
    def adjusted_r_squared(self) -> float:
        if self.dof <= 0:
            return float("nan")
        return float(1.0 - (1.0 - self.r_squared) * (self.n - 1) / self.dof)

    @property
    def loglike(self) -> float:
        """Gaussian log-likelihood (up to model-independent constants when sigma is unknown)."""
        if self.yerr is not None and self.absolute_sigma:
            return float(-0.5 * self.chi2 - np.sum(np.log(self.yerr)) - 0.5 * self.n * math.log(2 * math.pi))
        rss = max(self.rss, np.finfo(float).tiny)
        return float(-0.5 * self.n * (math.log(2 * math.pi * rss / self.n) + 1.0))

    @property
    def aic(self) -> float:
        return float(-2.0 * self.loglike + 2.0 * self.n_free)

    @property
    def aicc(self) -> float:
        k, n = self.n_free, self.n
        if n - k - 1 <= 0:
            return float("inf")
        return float(self.aic + 2.0 * k * (k + 1) / (n - k - 1))

    @property
    def bic(self) -> float:
        return float(-2.0 * self.loglike + self.n_free * math.log(self.n))

    # ------------------------------------------------------------------ prediction
    def predict(self, x: ArrayLike) -> np.ndarray:
        return np.asarray(self.model(np.asarray(x, dtype=float), *self.values), dtype=float)

    def _free_index(self) -> List[int]:
        return [self.names.index(k) for k in self.free_names]

    def _prediction_variance(self, x: np.ndarray) -> np.ndarray:
        idx = self._free_index()
        if not idx:
            return np.zeros_like(x)
        base = self.values.copy()

        def g(q: np.ndarray) -> np.ndarray:
            p = base.copy()
            p[idx] = q
            return np.asarray(self.model(x, *p), dtype=float)

        G = _numeric_jacobian(g, base[idx])
        C = self.cov[np.ix_(idx, idx)]
        return np.einsum("ij,jk,ik->i", G, C, G)

    def confidence_band(self, x: ArrayLike, level: float = 0.95) -> Tuple[np.ndarray, np.ndarray]:
        """Pointwise confidence band for the *model curve* (delta method)."""
        x = np.asarray(x, dtype=float)
        y0 = self.predict(x)
        sd = np.sqrt(np.clip(self._prediction_variance(x), 0, None))
        t = self._quantile(level)
        return y0 - t * sd, y0 + t * sd

    def prediction_band(self, x: ArrayLike, level: float = 0.95,
                        noise: Optional[Union[float, ArrayLike]] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Band for a *new observation*: curve uncertainty plus measurement noise.

        ``noise`` is the 1-sigma noise of the new point(s); by default the RMS of ``yerr`` when
        given and otherwise the residual standard deviation.
        """
        x = np.asarray(x, dtype=float)
        y0 = self.predict(x)
        if noise is None:
            noise = (float(np.sqrt(np.mean(self.yerr ** 2))) if self.yerr is not None
                     else float(np.sqrt(self.rss / max(self.dof, 1))))
        var = self._prediction_variance(x) + np.asarray(noise, dtype=float) ** 2
        t = self._quantile(level)
        sd = np.sqrt(var)
        return y0 - t * sd, y0 + t * sd

    def _quantile(self, level: float) -> float:
        if not 0 < level < 1:
            raise ValueError("level must be in (0, 1)")
        if self.absolute_sigma or self.dof <= 0:
            return float(stats.norm.ppf(0.5 + level / 2))
        return float(stats.t.ppf(0.5 + level / 2, self.dof))

    def confint(self, level: float = 0.95) -> Dict[str, Tuple[float, float]]:
        """Wald (symmetric) confidence intervals; use profile likelihood for strongly non-linear fits."""
        t = self._quantile(level)
        err = self.errors
        return {k: (v - t * err[k], v + t * err[k]) for k, v in self.params.items()}

    def diagnostics(self) -> Dict[str, float]:
        return residual_diagnostics(self)

    # ------------------------------------------------------------------ display
    def summary(self) -> str:
        lines = [f"Fit ({self.method}): n={self.n}, free={self.n_free}, dof={self.dof}, "
                 f"chi2={self.chi2:.6g}, reduced chi2={self.reduced_chi2:.4g}"
                 + (f", p={self.p_value:.4g}" if self.yerr is not None and self.dof > 0 else ""),
                 f"R2={self.r_squared:.6g}  AIC={self.aic:.6g}  BIC={self.bic:.6g}"
                 + ("" if self.absolute_sigma else "   (errors scaled by reduced chi2)")]
        err = self.errors
        width = max(len(k) for k in self.names) if self.names else 1
        for k, v in self.params.items():
            tag = "  (fixed)" if k in self.fixed else ""
            lines.append(f"  {k:<{width}} = {v: .8g} +/- {err[k]:.3g}{tag}")
        if not self.success:
            lines.append(f"  WARNING: {self.message}")
        return "\n".join(lines)

    __str__ = summary


def residual_diagnostics(fit: FitResult) -> Dict[str, float]:
    """Randomness and normality tests on the weighted residuals (ordered as the data are given).

    * ``runs_p``        Wald-Wolfowitz runs test on residual signs (small p: systematic structure).
    * ``durbin_watson`` about 2 for uncorrelated residuals; < 1 positive serial correlation.
    * ``shapiro_p``     normality of the weighted residuals (needs 3 <= n <= 5000).
    * ``chi2_p``        goodness of fit (only with absolute ``yerr``).
    """
    r = np.asarray(fit.weighted_residuals, dtype=float)
    out: Dict[str, float] = {"chi2_p": fit.p_value, "reduced_chi2": fit.reduced_chi2}
    pos = r > 0
    n1, n2 = int(pos.sum()), int((~pos).sum())
    if n1 > 0 and n2 > 0:
        runs = 1 + int(np.sum(pos[1:] != pos[:-1]))
        n = n1 + n2
        mu = 2.0 * n1 * n2 / n + 1.0
        var = 2.0 * n1 * n2 * (2.0 * n1 * n2 - n) / (n ** 2 * (n - 1.0))
        z = (runs - mu) / math.sqrt(var) if var > 0 else 0.0
        out["runs"] = float(runs)
        out["runs_p"] = float(2.0 * stats.norm.sf(abs(z)))
    else:
        out["runs"] = 1.0
        out["runs_p"] = 0.0
    denom = float(np.sum(r ** 2))
    out["durbin_watson"] = float(np.sum(np.diff(r) ** 2) / denom) if denom > 0 and r.size > 1 else float("nan")
    if 3 <= r.size <= 5000 and np.ptp(r) > 0:
        out["shapiro_p"] = float(stats.shapiro(r).pvalue)
    else:
        out["shapiro_p"] = float("nan")
    return out


# ----------------------------------------------------------------------------- curve_fit
def curve_fit(model: Callable[..., np.ndarray], x: ArrayLike, y: ArrayLike,
              p0: Optional[Union[Sequence[float], Dict[str, float]]] = None, *,
              yerr: Optional[ArrayLike] = None, xerr: Optional[ArrayLike] = None,
              bounds: Optional[Union[Tuple[Any, Any], Dict[str, Tuple[float, float]]]] = None,
              fixed: Optional[Dict[str, float]] = None, param_names: Optional[Sequence[str]] = None,
              absolute_sigma: Optional[bool] = None, loss: str = "linear", f_scale: float = 1.0,
              jac: Optional[Callable[..., np.ndarray]] = None, method: str = "trf",
              max_nfev: Optional[int] = None) -> FitResult:
    """Weighted nonlinear least squares ``y ~ model(x, *params)``.

    Parameters
    ----------
    model : callable ``model(x, a, b, ...)`` returning an array shaped like ``x``.
    p0 : initial guess as a sequence or ``{name: value}``; defaults to ones.
    yerr : 1-sigma errors on ``y`` (scalar or per point).
    xerr : 1-sigma errors on ``x``; when given the fit is delegated to :func:`odr_fit`.
    bounds : ``(lower, upper)`` sequences (as SciPy) or ``{name: (lo, hi)}``.
    fixed : ``{name: value}`` parameters held constant (they stay in ``params`` with zero error).
    loss : ``linear`` (default), ``soft_l1``, ``huber``, ``cauchy``, ``arctan`` for outlier-robust fits;
        the reported covariance is then the usual Gauss-Newton estimate and only approximate.
    """
    if xerr is not None:
        return odr_fit(model, x, y, xerr=xerr, yerr=yerr, p0=p0, bounds=bounds, fixed=fixed,
                       param_names=param_names, absolute_sigma=absolute_sigma, max_nfev=max_nfev)
    x = _as_float_array(x, "x")
    y = _as_float_array(y, "y")
    if x.shape[0] != y.shape[0]:
        raise ValueError("x and y must have the same length")
    n = y.shape[0]
    sig = _sigma_array(yerr, n, "yerr")
    names, p_init, lo, hi, free_idx, fixed_vals = _setup_params(model, p0, bounds, fixed, param_names)
    n_free = len(free_idx)
    if n < 1 or n_free < 1:
        raise ValueError("need at least one data point and one free parameter")
    w = np.ones(n) if sig is None else 1.0 / sig

    def full(q: np.ndarray) -> np.ndarray:
        p = fixed_vals.copy()
        p[free_idx] = q
        return p

    def resid(q: np.ndarray) -> np.ndarray:
        return (np.asarray(model(x, *full(q)), dtype=float) - y) * w

    jac_fn = None
    if jac is not None:
        def jac_fn(q: np.ndarray) -> np.ndarray:  # noqa: F811
            Jf = np.asarray(jac(x, *full(q)), dtype=float)
            return Jf[:, free_idx] * w[:, None]

    q0 = p_init[free_idx]
    kw: Dict[str, Any] = dict(loss=loss, f_scale=f_scale, max_nfev=max_nfev, x_scale="jac")
    bounded = np.any(np.isfinite(lo[free_idx])) or np.any(np.isfinite(hi[free_idx]))
    use_method = method
    if bounded and method == "lm":
        use_method = "trf"
    if loss != "linear" and method == "lm":
        use_method = "trf"
    res = optimize.least_squares(resid, q0, jac=jac_fn if jac_fn else "2-point",
                                 bounds=(lo[free_idx], hi[free_idx]), method=use_method, **kw)
    q = res.x
    r = resid(q)
    chi2 = float(np.sum(r ** 2))
    J = res.jac if res.jac is not None else _numeric_jacobian(resid, q)
    cov_free, _ = _pinv_cov(np.asarray(J, dtype=float))
    dof = n - n_free
    abs_sig = (sig is not None) if absolute_sigma is None else bool(absolute_sigma)
    if not abs_sig:
        cov_free = cov_free * (chi2 / dof if dof > 0 else np.nan)
    cov = np.zeros((len(names), len(names)))
    cov[np.ix_(free_idx, free_idx)] = cov_free
    p_full = full(q)
    raw_res = np.asarray(model(x, *p_full), dtype=float) - y
    return FitResult(
        names=names, values=p_full, cov=cov, chi2=chi2, dof=dof, n=n, model=model, x=x, y=y, yerr=sig,
        absolute_sigma=abs_sig, residuals=raw_res, weighted_residuals=r,
        fixed={names[i]: float(p_full[i]) for i in range(len(names)) if i not in free_idx},
        free_names=[names[i] for i in free_idx], jac=np.asarray(J), success=bool(res.success),
        message=str(res.message), method=f"least_squares/{use_method}/{loss}", n_free=n_free)


def _setup_params(model, p0, bounds, fixed, param_names):
    """Resolve names, initial values, bounds and the free/fixed split."""
    fixed = dict(fixed or {})
    if isinstance(p0, dict):
        if param_names is not None:
            names = list(param_names)
        else:
            # the model signature gives the full ordered parameter list, so ``fixed`` may name parameters
            # that p0 leaves out; fall back to the keys of p0 (then fixed) when the signature is unusable
            try:
                names = _param_names(model, None, None)
            except (ValueError, TypeError):
                names = []
            if not names or not set(names) >= (set(p0) | set(fixed)):
                names = list(p0.keys()) + [k for k in fixed if k not in p0]
        p_init = np.array([float(p0.get(k, fixed.get(k, 1.0))) for k in names])
    elif p0 is not None:
        p_init = np.asarray(p0, dtype=float).ravel()
        names = _param_names(model, p_init.size, param_names)
    else:
        names = _param_names(model, None, param_names)
        p_init = np.ones(len(names))
    if len(names) != p_init.size:
        raise ValueError(f"{len(names)} parameter names for {p_init.size} initial values")
    unknown = set(fixed) - set(names)
    if unknown:
        raise ValueError(f"fixed contains unknown parameters {sorted(unknown)}; known: {names}")
    lo = np.full(len(names), -np.inf)
    hi = np.full(len(names), np.inf)
    if isinstance(bounds, dict):
        for k, (a, b) in bounds.items():
            if k not in names:
                raise ValueError(f"bounds for unknown parameter {k!r}")
            lo[names.index(k)], hi[names.index(k)] = a, b
    elif bounds is not None:
        a, b = bounds
        lo = np.broadcast_to(np.asarray(a, dtype=float), (len(names),)).copy()
        hi = np.broadcast_to(np.asarray(b, dtype=float), (len(names),)).copy()
    for k, v in fixed.items():
        p_init[names.index(k)] = float(v)
    free_idx = np.array([i for i, k in enumerate(names) if k not in fixed], dtype=int)
    # nudge starting values strictly inside the bounds
    for i in free_idx:
        if p_init[i] <= lo[i]:
            p_init[i] = lo[i] + (1e-3 if not np.isfinite(hi[i]) else 1e-3 * (hi[i] - lo[i]))
        if p_init[i] >= hi[i]:
            p_init[i] = hi[i] - (1e-3 if not np.isfinite(lo[i]) else 1e-3 * (hi[i] - lo[i]))
    return names, p_init, lo, hi, free_idx, p_init.copy()


# ----------------------------------------------------------------------------- ODR
def odr_fit(model: Callable[..., np.ndarray], x: ArrayLike, y: ArrayLike, *, xerr: ArrayLike,
            yerr: Optional[ArrayLike] = None, p0: Optional[Union[Sequence[float], Dict[str, float]]] = None,
            bounds: Optional[Any] = None, fixed: Optional[Dict[str, float]] = None,
            param_names: Optional[Sequence[str]] = None, absolute_sigma: Optional[bool] = None,
            max_nfev: Optional[int] = None) -> FitResult:
    """Orthogonal distance regression: minimise ``sum[((y - f(x + d))/sy)^2 + (d/sx)^2]`` over parameters
    *and* the unobserved true-x offsets ``d``.

    Works for any model ``model(x, *params)`` of one independent variable. ``xerr`` is required; ``yerr``
    defaults to ``xerr``-free (unit) weights scaled by the fit when omitted. The reported covariance is the
    parameter block of the inverse of the full normal matrix, which accounts for the x errors exactly in the
    linearised sense (and reduces to the effective-variance result for a straight line).
    """
    x = _as_float_array(x, "x")
    y = _as_float_array(y, "y")
    n = y.shape[0]
    if x.shape[0] != n:
        raise ValueError("x and y must have the same length")
    sx = _sigma_array(xerr, n, "xerr")
    sy = _sigma_array(yerr, n, "yerr")
    names, p_init, lo, hi, free_idx, fixed_vals = _setup_params(model, p0, bounds, fixed, param_names)
    n_free = len(free_idx)
    if sy is None and sx is not None:
        sy_eff = np.ones(n)
    else:
        sy_eff = sy
    wy, wx = 1.0 / sy_eff, 1.0 / sx

    def full(q: np.ndarray) -> np.ndarray:
        p = fixed_vals.copy()
        p[free_idx] = q
        return p

    def resid(z: np.ndarray) -> np.ndarray:
        q, d = z[:n_free], z[n_free:]
        ry = (np.asarray(model(x + d, *full(q)), dtype=float) - y) * wy
        return np.concatenate([ry, d * wx])

    # start the offsets at zero; sparse Jacobian: y-residuals couple only to their own d_i
    z0 = np.concatenate([p_init[free_idx], np.zeros(n)])
    sp = sparse.lil_matrix((2 * n, n_free + n), dtype=int)
    sp[:n, :n_free] = 1
    for i in range(n):
        sp[i, n_free + i] = 1
        sp[n + i, n_free + i] = 1
    lb = np.concatenate([lo[free_idx], np.full(n, -np.inf)])
    ub = np.concatenate([hi[free_idx], np.full(n, np.inf)])
    res = optimize.least_squares(resid, z0, bounds=(lb, ub), jac_sparsity=sp.tocsr(), x_scale="jac",
                                 method="trf", max_nfev=max_nfev, tr_solver="lsmr" if n > 400 else None,
                                 ftol=1e-14, xtol=1e-14, gtol=1e-14)
    if n <= 400 and not (np.any(np.isfinite(lb)) or np.any(np.isfinite(ub))):
        # the trust-region path stalls ~1e-6 short in flat, strongly correlated valleys; a Levenberg-Marquardt
        # polish from its solution converges to machine-level agreement (kept only if it does not raise chi2)
        try:
            pol = optimize.least_squares(resid, res.x, method="lm", ftol=1e-15, xtol=1e-15, gtol=1e-15)
            if pol.cost <= res.cost:
                res = pol
        except (ValueError, FloatingPointError):  # pragma: no cover - fall back to the trf solution
            pass
    z = res.x
    q, d = z[:n_free], z[n_free:]
    r = resid(z)
    chi2 = float(np.sum(r ** 2))
    Jfull = res.jac.toarray() if sparse.issparse(res.jac) else np.asarray(res.jac)
    # covariance of the parameters = block of (J^T J)^-1 (profiles out the nuisance offsets)
    cov_full, _ = _pinv_cov(Jfull)
    cov_free = cov_full[:n_free, :n_free]
    dof = n - n_free
    abs_sig = (sy is not None) if absolute_sigma is None else bool(absolute_sigma)
    if not abs_sig:
        cov_free = cov_free * (chi2 / dof if dof > 0 else np.nan)
    cov = np.zeros((len(names), len(names)))
    cov[np.ix_(free_idx, free_idx)] = cov_free
    p_full = full(q)
    raw_res = np.asarray(model(x + d, *p_full), dtype=float) - y
    return FitResult(
        names=names, values=p_full, cov=cov, chi2=chi2, dof=dof, n=n, model=model, x=x, y=y, yerr=sy, xerr=sx,
        absolute_sigma=abs_sig, residuals=raw_res, weighted_residuals=r[:n] * 1.0, x_adjusted=x + d,
        fixed={names[i]: float(p_full[i]) for i in range(len(names)) if i not in free_idx},
        free_names=[names[i] for i in free_idx], jac=Jfull[:, :n_free], success=bool(res.success),
        message=str(res.message), method="odr", n_free=n_free)


# ----------------------------------------------------------------------------- York straight line
def york_fit(x: ArrayLike, y: ArrayLike, xerr: ArrayLike, yerr: ArrayLike,
             r: Union[float, ArrayLike] = 0.0, *, tol: float = 1e-15, max_iter: int = 200) -> FitResult:
    """Exact straight-line fit ``y = a + b x`` with errors in both coordinates (York et al. 2004,
    Am. J. Phys. 72, 367), optionally with correlation ``r`` between the x and y errors of each point.

    Returns a :class:`FitResult` with parameters ``a`` (intercept) and ``b`` (slope). The goodness of fit is
    the York statistic ``S`` and the parameter errors are the published analytic ones (scaled by
    ``sqrt(S/dof)`` only if you ask for it via ``absolute_sigma=False`` on a copy; here they are absolute).
    """
    x = _as_float_array(x, "x")
    y = _as_float_array(y, "y")
    n = x.size
    sx = _sigma_array(xerr, n, "xerr")
    sy = _sigma_array(yerr, n, "yerr")
    rr = np.broadcast_to(np.asarray(r, dtype=float), (n,)).copy()
    if np.any(np.abs(rr) >= 1):
        raise ValueError("|r| must be < 1")
    wx, wy = 1.0 / sx ** 2, 1.0 / sy ** 2
    alpha = np.sqrt(wx * wy)
    b, *_ = np.polyfit(x, y, 1), None
    b = float(b[0])
    for _ in range(max_iter):
        W = wx * wy / (wx + b ** 2 * wy - 2.0 * b * rr * alpha)
        xbar = np.sum(W * x) / np.sum(W)
        ybar = np.sum(W * y) / np.sum(W)
        U, V = x - xbar, y - ybar
        beta = W * (U / wy + b * V / wx - (b * U + V) * rr / alpha)
        b_new = float(np.sum(W * beta * V) / np.sum(W * beta * U))
        if abs(b_new - b) <= tol * max(abs(b_new), 1e-300):
            b = b_new
            break
        b = b_new
    W = wx * wy / (wx + b ** 2 * wy - 2.0 * b * rr * alpha)
    xbar = np.sum(W * x) / np.sum(W)
    ybar = np.sum(W * y) / np.sum(W)
    U, V = x - xbar, y - ybar
    beta = W * (U / wy + b * V / wx - (b * U + V) * rr / alpha)
    a = float(ybar - b * xbar)
    xa = xbar + beta
    xm = np.sum(W * xa) / np.sum(W)
    u = xa - xm
    var_b = 1.0 / np.sum(W * u ** 2)
    var_a = 1.0 / np.sum(W) + xm ** 2 * var_b
    cov_ab = -xm * var_b
    S = float(np.sum(W * (y - b * x - a) ** 2))
    cov = np.array([[var_a, cov_ab], [cov_ab, var_b]])

    def line(xx, a, b):
        return a + b * xx

    ya = a + b * xa
    return FitResult(
        names=["a", "b"], values=np.array([a, b]), cov=cov, chi2=S, dof=n - 2, n=n, model=line, x=x, y=y,
        yerr=sy, xerr=sx, absolute_sigma=True, residuals=a + b * x - y,
        weighted_residuals=(y - a - b * x) * np.sqrt(W), x_adjusted=xa, free_names=["a", "b"],
        success=True, message="York 2004 iteration converged", method="york", n_free=2)


# ----------------------------------------------------------------------------- linear / polynomial
def linear_fit(x: ArrayLike, y: ArrayLike, yerr: Optional[ArrayLike] = None, *,
               absolute_sigma: Optional[bool] = None) -> FitResult:
    """Closed-form weighted straight-line fit ``y = a + b x`` (exact covariance)."""
    return poly_fit(x, y, 1, yerr=yerr, absolute_sigma=absolute_sigma, names=("a", "b"))


def poly_fit(x: ArrayLike, y: ArrayLike, degree: int, yerr: Optional[ArrayLike] = None, *,
             absolute_sigma: Optional[bool] = None, names: Optional[Sequence[str]] = None) -> FitResult:
    """Weighted polynomial fit ``y = c0 + c1 x + ... + c_deg x^deg`` by the normal equations in a
    centred/scaled basis (good conditioning); coefficients are returned in the original variable."""
    x = _as_float_array(x, "x")
    y = _as_float_array(y, "y")
    n = x.size
    if degree < 0 or degree + 1 > n:
        raise ValueError("degree must satisfy 0 <= degree < n")
    sig = _sigma_array(yerr, n, "yerr")
    w = np.ones(n) if sig is None else 1.0 / sig
    x0, sc = float(np.mean(x)), float(np.std(x)) or 1.0
    t = (x - x0) / sc
    A = np.vander(t, degree + 1, increasing=True) * w[:, None]
    coef_t, *_ = np.linalg.lstsq(A, y * w, rcond=None)
    cov_t, _ = _pinv_cov(A)
    # transform u = (x - x0)/sc back to powers of x:  c = T c_t
    k = degree + 1
    T = np.zeros((k, k))
    for j in range(k):
        # (x - x0)^j / sc^j expanded in powers of x
        for i in range(j + 1):
            T[i, j] = math.comb(j, i) * (-x0) ** (j - i) / sc ** j
    coef = T @ coef_t
    cov = T @ cov_t @ T.T
    r = (np.vander(x, k, increasing=True) @ coef - y)
    wr = r * w
    chi2 = float(np.sum(wr ** 2))
    dof = n - k
    abs_sig = (sig is not None) if absolute_sigma is None else bool(absolute_sigma)
    if not abs_sig:
        cov = cov * (chi2 / dof if dof > 0 else np.nan)
    pnames = list(names) if names is not None else [f"c{i}" for i in range(k)]

    def poly(xx, *c):
        return np.polynomial.polynomial.polyval(np.asarray(xx, dtype=float), c)

    return FitResult(names=pnames, values=coef, cov=cov, chi2=chi2, dof=dof, n=n, model=poly, x=x, y=y,
                     yerr=sig, absolute_sigma=abs_sig, residuals=r, weighted_residuals=wr,
                     free_names=pnames, success=True, message="linear least squares",
                     method="polynomial", n_free=k)


# ----------------------------------------------------------------------------- model comparison
def akaike_weights(scores: ArrayLike) -> np.ndarray:
    """Akaike weights ``w_i ~ exp(-Delta_i/2)`` from AIC/AICc/BIC scores (lower is better)."""
    s = np.asarray(scores, dtype=float)
    d = s - np.min(s)
    w = np.exp(-0.5 * d)
    return w / w.sum()


@dataclass
class ModelComparison:
    names: List[str]
    criterion: str
    scores: np.ndarray
    delta: np.ndarray
    weights: np.ndarray
    n_params: List[int]
    chi2: List[float]
    best: str

    def table(self) -> str:
        head = f"{'model':<20}{'k':>4}{'chi2/RSS':>14}{self.criterion:>12}{'delta':>10}{'weight':>10}"
        rows = [head]
        for i, nm in enumerate(self.names):
            star = " *" if nm == self.best else ""
            rows.append(f"{nm:<20}{self.n_params[i]:>4}{self.chi2[i]:>14.5g}{self.scores[i]:>12.5g}"
                        f"{self.delta[i]:>10.3g}{self.weights[i]:>10.3g}{star}")
        return "\n".join(rows)

    __str__ = table


def compare_models(fits: Union[Dict[str, FitResult], Sequence[FitResult]], criterion: str = "aicc",
                   names: Optional[Sequence[str]] = None) -> ModelComparison:
    """Rank fits of the **same data** by ``aic``, ``aicc`` or ``bic`` (lower is better).

    Differences of about 2 are weak, 6 strong and 10 very strong evidence (Burnham & Anderson; Kass & Raftery
    for BIC). The fits must share the same ``y``, ``yerr`` and ``absolute_sigma`` handling.
    """
    if isinstance(fits, dict):
        names = list(fits.keys())
        fl = list(fits.values())
    else:
        fl = list(fits)
        names = list(names) if names is not None else [f"model{i}" for i in range(len(fl))]
    if len(fl) < 2:
        raise ValueError("need at least two fits to compare")
    if len({f.n for f in fl}) != 1:
        raise ValueError("fits must be to the same data (different n)")
    crit = criterion.lower()
    if crit not in ("aic", "aicc", "bic"):
        raise ValueError("criterion must be 'aic', 'aicc' or 'bic'")
    scores = np.array([getattr(f, crit) for f in fl])
    best = names[int(np.argmin(scores))]
    return ModelComparison(names=list(names), criterion=crit.upper() if crit != "aicc" else "AICc",
                           scores=scores, delta=scores - scores.min(), weights=akaike_weights(scores),
                           n_params=[f.n_free for f in fl],
                           chi2=[f.chi2 if (f.yerr is not None and f.absolute_sigma) else f.rss for f in fl],
                           best=best)


def f_test(simple: FitResult, complex_: FitResult) -> Dict[str, float]:
    """Nested-model F-test: is the extra flexibility of ``complex_`` justified?

    ``F = [(RSS1 - RSS2)/(k2 - k1)] / [RSS2/(n - k2)]``. With weighted fits the weighted chi-squares are used
    (so the test is the same whether or not ``yerr`` is absolute). Models must be nested and fitted to the
    same data; the test is unreliable when the extra parameter sits on a boundary (e.g. a peak amplitude
    that may be zero).
    """
    if simple.n != complex_.n:
        raise ValueError("fits must be to the same data")
    k1, k2, n = simple.n_free, complex_.n_free, simple.n
    if k2 <= k1:
        raise ValueError("the complex model must have more free parameters than the simple one")
    if n - k2 <= 0:
        raise ValueError("not enough data for the complex model")
    c1, c2 = simple.chi2, complex_.chi2
    F = ((c1 - c2) / (k2 - k1)) / (c2 / (n - k2)) if c2 > 0 else float("inf")
    F = max(F, 0.0)
    return {"F": float(F), "df1": float(k2 - k1), "df2": float(n - k2),
            "p_value": float(stats.f.sf(F, k2 - k1, n - k2))}


def likelihood_ratio_test(simple: FitResult, complex_: FitResult) -> Dict[str, float]:
    """Likelihood-ratio (chi-square difference) test for nested models with **known** absolute errors:
    ``Delta chi2 = chi2_simple - chi2_complex ~ chi2(k2 - k1)`` under the simple model."""
    if not (simple.absolute_sigma and complex_.absolute_sigma and simple.yerr is not None):
        raise ValueError("likelihood_ratio_test needs absolute yerr on both fits; use f_test otherwise")
    df = complex_.n_free - simple.n_free
    if df <= 0:
        raise ValueError("the complex model must have more free parameters")
    d = max(simple.chi2 - complex_.chi2, 0.0)
    return {"delta_chi2": float(d), "df": float(df), "p_value": float(stats.chi2.sf(d, df))}