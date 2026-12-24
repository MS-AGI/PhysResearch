"""Profile-likelihood confidence intervals.

The profile of parameter ``theta_j`` is ``chi2_p(t) = min over the other parameters of chi2(theta | theta_j = t)``.
The confidence interval at level ``alpha`` is where the profile rises by ``Delta`` above its minimum, with

* known noise: ``Delta = chi2_ppf(alpha, df)`` (``df = 1`` for one parameter at a time, ``df = n_free`` for a
  simultaneous region),
* unknown noise: ``(chi2 - chi2_min) / s^2 <= df * F_ppf(alpha, df, dof)`` with ``s^2 = chi2_min / dof``.

Unlike the Fisher (Wald) interval it follows the real shape of the likelihood, so it is asymmetric where the model
is non-linear, respects bounds, and **exposes practical non-identifiability**: a profile that never reaches the
threshold gives an *open* interval (``-inf`` / ``+inf``), a flat valley that the Wald error would hide.
"""
from __future__ import annotations

import math
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import interpolate, stats

from ._problem import Problem, as_problem
from .fisher import covariance_from_information
from .results import ParameterEstimate

__all__ = ["ProfileResult", "profile_likelihood", "delta_threshold"]


def delta_threshold(level: float, df: int = 1, dof: Optional[int] = None) -> float:
    """Rise of the (noise-normalised) profile that defines a ``level`` confidence region."""
    if not 0.0 < level < 1.0:
        raise ValueError("level must be in (0, 1)")
    if dof is None:
        return float(stats.chi2.ppf(level, df))
    if dof <= 0:
        raise ValueError("unknown-noise intervals need positive degrees of freedom (more data than parameters)")
    return float(df * stats.f.ppf(level, df, dof))


class ProfileResult(ParameterEstimate):
    """Best fit with profile-likelihood intervals; ``profiles[name]`` holds the curve for plotting.

    ``profiles[name]`` is a dict with ``grid`` (parameter values, ascending), ``delta`` (rise above the minimum),
    ``theta`` (the re-optimised other parameters along the curve), and ``lower`` / ``upper`` status strings:
    ``'closed'`` (the threshold was crossed), ``'open'`` (it never was: practical non-identifiability) or
    ``'bound'`` (a parameter bound was reached first).
    """

    def __init__(self, names, values, *, cov, profiles: Dict[str, Dict[str, Any]], level: float, df: int,
                 dof: Optional[int], chi2_min: float, details: Optional[Dict[str, Any]] = None,
                 fixed: Optional[Dict[str, float]] = None) -> None:
        super().__init__(names, values, cov=cov, method="profile likelihood", dof=dof, details=details, fixed=fixed)
        self.profiles = profiles
        self.level = float(level)
        self.df = int(df)
        self.chi2_min = float(chi2_min)

    def _interval_from_curve(self, name: str, thr: float) -> Tuple[float, float]:
        pr = self.profiles.get(name)
        if pr is None:
            raise KeyError(f"no profile was computed for {name!r}; computed: {list(self.profiles)}")
        grid, delta = np.asarray(pr["grid"]), np.asarray(pr["delta"])
        best = float(self.params[name])
        ends: List[float] = []
        for side in ("lower", "upper"):
            sel = grid <= best if side == "lower" else grid >= best
            g, d = grid[sel], delta[sel]
            order = np.argsort(-g) if side == "lower" else np.argsort(g)
            g, d = g[order], np.maximum.accumulate(d[order])
            if d.size < 2 or d[-1] < thr:
                status = pr[side]
                ends.append(-math.inf if side == "lower" else math.inf)
                if status == "bound":
                    ends[-1] = float(g[-1])
                continue
            keep = np.concatenate([[True], np.diff(d) > 1e-12 * max(1.0, abs(d[-1]))])
            f = interpolate.PchipInterpolator(d[keep], g[keep], extrapolate=False)
            ends.append(float(f(thr)))
        return ends[0], ends[1]

    def confint(self, level: Optional[float] = None) -> Dict[str, Tuple[float, float]]:
        """Profile intervals at ``level`` (default: the level the profiles were computed for). Other levels are
        read off the stored curves and are ``+/-inf`` where the curve does not reach them."""
        lvl = self.level if level is None else level
        self._check_level(lvl)
        thr = delta_threshold(lvl, self.df, self.dof)
        return {k: self._interval_from_curve(k, thr) for k in self.profiles}

    def identifiable(self, level: Optional[float] = None) -> Dict[str, bool]:
        """``True`` for each profiled parameter whose interval is finite on both sides (or ends at a bound)."""
        ci = self.confint(level)
        return {k: bool(np.isfinite(lo) and np.isfinite(hi)) for k, (lo, hi) in ci.items()}

    def summary(self, level: Optional[float] = None) -> str:
        lvl = self.level if level is None else level
        ci = self.confint(lvl)
        width = max((len(k) for k in self.names), default=1)
        lines = [f"profile likelihood  ({int(round(lvl * 100))}% intervals, df={self.df})"]
        for k, v in self.params.items():
            if k in ci:
                lo, hi = ci[k]
                tag = ""
                pr = self.profiles[k]
                if pr["lower"] == "open" or pr["upper"] == "open":
                    tag = "   <-- open interval: not practically identifiable"
                lines.append(f"  {k:<{width}} = {v: .6g}   [{lo:.6g}, {hi:.6g}]{tag}")
            else:
                lines.append(f"  {k:<{width}} = {v: .6g}   (not profiled)")
        for k, v in self.fixed.items():
            lines.append(f"  {k:<{width}} = {v: .6g}   (fixed)")
        if self.details.get("better_optimum_found"):
            lines.append("  WARNING: a profile found a lower chi2 than the starting fit; the likelihood is "
                         "multi-modal or the fit had not converged")
        return "\n".join(lines)

    __str__ = summary


def _walk(prob: Problem, j: int, direction: int, q_hat: np.ndarray, chi2_min: float, s2: float, h0: float,
          thr_stop: float, growth: float, max_steps: int) -> Dict[str, Any]:
    """March ``theta_j`` away from the optimum, re-optimising the rest, until the profile passes ``thr_stop``."""
    pts, dels, others = [], [], []
    start = q_hat.copy()
    t = float(q_hat[j])
    h = h0
    status = "open"
    lo, hi = float(prob.lo[j]), float(prob.hi[j])
    for _ in range(max_steps):
        t_next = t + direction * h
        at_bound = False
        if direction < 0 and t_next <= lo:
            t_next, at_bound = lo, True
        if direction > 0 and t_next >= hi:
            t_next, at_bound = hi, True
        if at_bound and abs(t_next - t) < 1e-12 * max(1.0, abs(t)):
            status = "bound"
            break
        q, c, _ok = prob.fit(start=start, fixed={j: t_next})
        if not np.isfinite(c):
            status = "open"
            break
        delta = (c - chi2_min) / s2
        pts.append(t_next)
        dels.append(delta)
        others.append(q.copy())
        start = q
        t = t_next
        if delta > thr_stop:
            status = "closed"
            break
        if at_bound:
            status = "bound"
            break
        h *= growth
    return {"t": pts, "delta": dels, "q": others, "status": status}


def profile_likelihood(model: Any = None, x: Any = None, y: Any = None, sigma: Any = None, *,
                       which: Optional[Sequence[str]] = None, level: float = 0.95,
                       extra_levels: Sequence[float] = (0.6827,), simultaneous: bool = False, step: float = 0.5,
                       growth: float = 1.25, max_steps: int = 30, **kw: Any) -> ProfileResult:
    """Profile-likelihood intervals for some or all free parameters.

    Parameters
    ----------
    model, x, y, sigma, **kw : as for :func:`physresearch.uq.fisher_uncertainty` (a model callable, a ``FitResult`` or
        ``residuals=callable(theta)``; extra keywords go to :func:`physresearch.uq.as_problem`).
    which : names of the parameters to profile (default: all free parameters).
    level : confidence level of the main interval; ``extra_levels`` are also guaranteed to be reached.
    simultaneous : use ``df = n_free`` so that the intervals are the projection of the joint confidence region.
    step, growth, max_steps : first step in units of the Fisher standard error, geometric step growth, and the
        step budget per side; a side that has not crossed the threshold by then is reported as open.

    Returns
    -------
    :class:`ProfileResult` (a :class:`~physresearch.uq.ParameterEstimate`): ``confint()`` gives the intervals,
    ``identifiable()`` flags closed ones, ``profiles`` holds the curves, and :func:`physresearch.uq.plot_profiles` draws them.
    """
    prob = as_problem(model, x, y, sigma, **kw)
    q_hat, chi2_min = prob.best()
    names = prob.names
    sel = list(range(len(names))) if which is None else [names.index(k) for k in which]
    s2 = prob.noise_variance(chi2_min)
    dof = None if prob.sigma_known else prob.dof
    df = prob.n_params if simultaneous else 1
    levels = sorted({float(level), *[float(v) for v in extra_levels]})
    thr_stop = 1.4 * max(delta_threshold(v, df, dof) for v in levels)

    J = prob.jacobian(q_hat)
    cov0, _info = covariance_from_information(J.T @ J)
    cov = cov0 * s2
    sd = np.sqrt(np.clip(np.diag(cov0), 0.0, None) * s2)

    profiles: Dict[str, Dict[str, Any]] = {}
    better = False
    for j in sel:
        h0 = step * sd[j] if np.isfinite(sd[j]) and sd[j] > 0 else 0.1 * max(abs(q_hat[j]), 1e-2)
        lo_side = _walk(prob, j, -1, q_hat, chi2_min, s2, h0, thr_stop, growth, max_steps)
        hi_side = _walk(prob, j, +1, q_hat, chi2_min, s2, h0, thr_stop, growth, max_steps)
        grid = np.array(lo_side["t"][::-1] + [float(q_hat[j])] + hi_side["t"])
        delta = np.array(lo_side["delta"][::-1] + [0.0] + hi_side["delta"])
        thetas = np.array(lo_side["q"][::-1] + [q_hat.copy()] + hi_side["q"])
        if np.any(delta < -1e-6 * max(1.0, chi2_min / s2)):
            better = True
        profiles[names[j]] = {"grid": grid, "delta": np.maximum(delta, 0.0), "theta": thetas,
                              "lower": lo_side["status"], "upper": hi_side["status"]}
    details: Dict[str, Any] = {"chi2_min": chi2_min, "better_optimum_found": better}
    res = ProfileResult(names, q_hat, cov=cov, profiles=profiles, level=level, df=df, dof=dof, chi2_min=chi2_min,
                        details=details, fixed=prob.fixed)
    if better:
        warnings.warn("a profile reached a lower chi2 than the starting fit: the likelihood may be multi-modal; "
                      "restart from the better optimum", RuntimeWarning, stacklevel=2)
    return res