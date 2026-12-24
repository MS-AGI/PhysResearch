"""Result containers shared by every uncertainty method.

All methods return a :class:`ParameterEstimate` (or a subclass) so that downstream tools (error propagation,
plots, comparison) treat a Fisher covariance, a bootstrap ensemble and an MCMC chain identically: each offers
``values``, ``errors``, ``cov``, ``confint``, ``draw`` and ``summary``.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

__all__ = ["ParameterEstimate", "weighted_quantile", "hpd_interval"]


def weighted_quantile(x: np.ndarray, q: Any, weights: Optional[np.ndarray] = None) -> np.ndarray:
    """Quantiles ``q`` (0..1) of 1-D ``x`` with optional non-negative ``weights``."""
    x = np.asarray(x, dtype=float)
    q = np.atleast_1d(np.asarray(q, dtype=float))
    if weights is None:
        return np.quantile(x, q)
    w = np.asarray(weights, dtype=float)
    order = np.argsort(x)
    x, w = x[order], w[order]
    cum = np.cumsum(w) - 0.5 * w
    cum /= w.sum()
    return np.interp(q, cum, x)


def hpd_interval(x: np.ndarray, level: float = 0.95) -> Tuple[float, float]:
    """Narrowest interval containing ``level`` of the (equally weighted) samples ``x``."""
    s = np.sort(np.asarray(x, dtype=float))
    n = s.size
    k = max(int(math.ceil(level * n)), 1)
    if k >= n:
        return float(s[0]), float(s[-1])
    widths = s[k - 1:] - s[: n - k + 1]
    i = int(np.argmin(widths))
    return float(s[i]), float(s[i + k - 1])


class ParameterEstimate:
    """Point estimate plus uncertainty of the free parameters of a problem.

    Parameters
    ----------
    names, values : parameter names and the point estimate (best fit, MAP, or posterior mean)
    cov : covariance matrix, if the method provides one (otherwise computed from ``samples``)
    samples, weights : ``(n, p)`` draws (bootstrap replicates, posterior samples) with optional weights
    method : short label of how it was obtained
    dof : degrees of freedom when the noise level was estimated from the data (Student-t intervals)
    """

    def __init__(self, names: Sequence[str], values: Any, *, cov: Optional[np.ndarray] = None,
                 samples: Optional[np.ndarray] = None, weights: Optional[np.ndarray] = None, method: str = "",
                 dof: Optional[int] = None, details: Optional[Dict[str, Any]] = None,
                 fixed: Optional[Dict[str, float]] = None) -> None:
        self.names: List[str] = list(names)
        self.values = np.atleast_1d(np.asarray(values, dtype=float)).copy()
        self._cov = None if cov is None else np.atleast_2d(np.asarray(cov, dtype=float))
        self.samples = None if samples is None else np.asarray(samples, dtype=float)
        self.weights = None if weights is None else np.asarray(weights, dtype=float)
        self.method = method
        self.dof = dof
        self.details: Dict[str, Any] = dict(details or {})
        self.fixed: Dict[str, float] = dict(fixed or {})

    # ------------------------------------------------------------------ moments
    @property
    def cov(self) -> np.ndarray:
        if self._cov is not None:
            return self._cov
        if self.samples is not None and self.samples.shape[0] > 1:
            w = self.weights
            if w is None:
                return np.atleast_2d(np.cov(self.samples, rowvar=False))
            return np.atleast_2d(np.cov(self.samples, rowvar=False, aweights=w))
        return np.full((len(self.names), len(self.names)), np.nan)

    @property
    def errors(self) -> Dict[str, float]:
        return {k: float(v) for k, v in zip(self.names, self.stderr)}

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

    @property
    def params(self) -> Dict[str, float]:
        return {k: float(v) for k, v in zip(self.names, self.values)}

    def __getitem__(self, name: str) -> float:
        return self.params[name]

    # ------------------------------------------------------------------ intervals
    def _check_level(self, level: float) -> None:
        if not 0.0 < level < 1.0:
            raise ValueError("level must be in (0, 1)")

    def confint(self, level: float = 0.95) -> Dict[str, Tuple[float, float]]:
        """Interval per parameter: equal-tailed sample quantiles when samples exist, else Wald (normal, or
        Student-t when the noise level was estimated from the data)."""
        self._check_level(level)
        if self.samples is not None:
            lo_q, hi_q = 0.5 - level / 2, 0.5 + level / 2
            out = {}
            for j, k in enumerate(self.names):
                a, b = weighted_quantile(self.samples[:, j], [lo_q, hi_q], self.weights)
                out[k] = (float(a), float(b))
            return out
        z = stats.t.ppf(0.5 + level / 2, self.dof) if self.dof else stats.norm.ppf(0.5 + level / 2)
        sd = self.errors
        return {k: (v - z * sd[k], v + z * sd[k]) for k, v in self.params.items()}

    def credible_interval(self, level: float = 0.95, kind: str = "hpd") -> Dict[str, Tuple[float, float]]:
        """Bayesian-style interval from samples: ``kind='hpd'`` (narrowest) or ``'equal'`` (equal tails)."""
        if self.samples is None:
            return self.confint(level)
        if kind == "equal" or self.weights is not None:
            return self.confint(level)
        return {k: hpd_interval(self.samples[:, j], level) for j, k in enumerate(self.names)}

    # ------------------------------------------------------------------ sampling
    def draw(self, n: int = 1000, rng: Any = None) -> np.ndarray:
        """``n`` parameter vectors from the uncertainty: resampled posterior/bootstrap draws when the method has
        samples, else a multivariate normal from the covariance (Gaussian/Laplace approximation)."""
        from physresearch._rng import resolve_rng
        g = resolve_rng(rng)
        if self.samples is not None:
            p = None if self.weights is None else self.weights / self.weights.sum()
            idx = g.choice(self.samples.shape[0], size=int(n), replace=True, p=p)
            return self.samples[idx].copy()
        cov = self.cov
        if not np.all(np.isfinite(cov)):
            raise ValueError("this estimate has no finite covariance to draw from")
        w, V = np.linalg.eigh(0.5 * (cov + cov.T))
        A = V * np.sqrt(np.clip(w, 0.0, None))
        return self.values + g.standard_normal((int(n), len(self.values))) @ A.T

    # ------------------------------------------------------------------ display
    def summary(self, level: float = 0.95) -> str:
        ci = self.confint(level)
        width = max((len(k) for k in self.names), default=1)
        head = f"{self.method or 'estimate'}  ({int(round(level * 100))}% intervals)"
        lines = [head]
        err = self.errors
        for k, v in self.params.items():
            lo, hi = ci[k]
            lines.append(f"  {k:<{width}} = {v: .6g} +/- {err[k]:.3g}   [{lo:.6g}, {hi:.6g}]")
        for k, v in self.fixed.items():
            lines.append(f"  {k:<{width}} = {v: .6g}   (fixed)")
        for k, v in self.details.items():
            if isinstance(v, (str, int, float, bool)):
                lines.append(f"  {k}: {v if not isinstance(v, float) else format(v, '.4g')}")
        return "\n".join(lines)

    __str__ = summary

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.method!r} {self.params}>"