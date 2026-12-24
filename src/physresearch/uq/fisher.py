"""Parameter uncertainty from local curvature: Fisher information, observed information, Laplace.

For residuals ``r(theta)`` (model minus data over sigma) the Gauss-Newton Fisher information is
``F = J^T J`` with ``J = dr/dtheta``, and the parameter covariance is ``F^-1`` (Cramer-Rao). With unknown
noise it is multiplied by ``chi2/dof``. The covariance is exact for a model linear in its parameters and
a first-order (delta-method) approximation otherwise; use :mod:`~physresearch.uq.profile`, :mod:`~physresearch.uq.bootstrap` or
:mod:`~physresearch.uq.mcmc` when the model is strongly non-linear or the data few.

A rank-deficient ``F`` means some parameter combination does not affect the data. The covariance of the parameters
that take part in such a direction is reported as ``inf`` instead of the misleadingly small pseudo-inverse value.
"""
from __future__ import annotations

import warnings
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np
from scipy import optimize

from ._problem import Problem, as_problem, numerical_hessian
from .results import ParameterEstimate

__all__ = ["fisher_matrix", "fisher_uncertainty", "observed_information", "covariance_from_information",
           "laplace_approximation"]


def covariance_from_information(F: np.ndarray, rtol: float = 1e-10) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Invert an information matrix scale-invariantly; flag parameters that lie in a null direction.

    Returns ``(cov, info)`` with ``info = {"rank", "condition", "unidentifiable": [indices]}``. The matrix is first
    rescaled to unit diagonal, so ``rtol`` does not depend on the units of the parameters.
    """
    F = 0.5 * (np.asarray(F, dtype=float) + np.asarray(F, dtype=float).T)
    p = F.shape[0]
    d = np.sqrt(np.clip(np.diag(F), 0.0, None))
    dead = d <= 0.0
    dd = np.where(dead, 1.0, d)
    Fs = F / np.outer(dd, dd)
    Fs[dead, :] = 0.0
    Fs[:, dead] = 0.0
    w, V = np.linalg.eigh(Fs)
    keep = w > rtol * max(float(w.max()), 1e-300)
    inv_w = np.where(keep, 1.0 / np.where(keep, w, 1.0), 0.0)
    Cs = (V * inv_w) @ V.T
    cov = Cs / np.outer(dd, dd)
    null = V[:, ~keep]
    bad = set(np.where(dead)[0].tolist())
    if null.size:
        share = np.sum(null ** 2, axis=1)
        bad |= set(np.where(share > 1e-6)[0].tolist())
    for j in bad:
        cov[j, :] = 0.0
        cov[:, j] = 0.0
        cov[j, j] = np.inf
    cond = float(w.max() / w.min()) if bool(keep.all()) else float("inf")
    return cov, {"rank": int(keep.sum()), "condition": cond, "unidentifiable": sorted(bad)}


def fisher_matrix(model: Any = None, x: Any = None, y: Any = None, sigma: Any = None, *, rel_step: float = 1e-5,
                  **kw: Any) -> np.ndarray:
    """Gauss-Newton Fisher information ``J^T J`` of the free parameters at the best fit.

    ``model`` may be a callable ``model(x, *theta)`` (with ``x, y, sigma, theta=``), a
    :class:`~physresearch.experiment.FitResult`, or ``None`` with ``residuals=callable(theta)``. Extra keywords go to
    :func:`physresearch.uq.as_problem` (``theta, names, bounds, fixed, refit, jac, sigma_known``).
    """
    prob = as_problem(model, x, y, sigma, **kw)
    q, _ = prob.best()
    J = prob.jacobian(q, rel_step)
    return J.T @ J


def fisher_uncertainty(model: Any = None, x: Any = None, y: Any = None, sigma: Any = None, *,
                       rel_step: float = 1e-5, rtol: float = 1e-10, **kw: Any) -> ParameterEstimate:
    """Covariance and standard errors from the Fisher information (delta method).

    Equivalent to what :func:`physresearch.experiment.curve_fit` reports, but available for any residual function,
    including one that calls a PDE/ODE solver, and with identifiability flags for rank-deficient problems.

    >>> est = fisher_uncertainty(model, x, y, sigma=0.1, theta=[1.0, 0.5])
    >>> est.errors, est.confint(0.95)
    """
    prob = as_problem(model, x, y, sigma, **kw)
    q, chi2 = prob.best()
    J = prob.jacobian(q, rel_step)
    F = J.T @ J
    cov0, info = covariance_from_information(F, rtol)
    s2 = prob.noise_variance(chi2)
    cov = cov0 * s2 if np.isfinite(s2) else np.full_like(cov0, np.nan)
    if info["unidentifiable"]:
        names = [prob.names[j] for j in info["unidentifiable"]]
        warnings.warn(f"parameters {names} are not identifiable from these data (singular Fisher information); "
                      "their uncertainty is reported as inf", RuntimeWarning, stacklevel=2)
    details = {"chi2": chi2, "dof": prob.dof, "condition_number": info["condition"], "rank": info["rank"]}
    if prob.sigma_known and prob.dof > 0:
        details["reduced_chi2"] = chi2 / prob.dof
    return ParameterEstimate(prob.names, q, cov=cov, method="fisher information (Gauss-Newton)",
                             dof=None if prob.sigma_known else prob.dof, details=details, fixed=prob.fixed)


def observed_information(model: Any = None, x: Any = None, y: Any = None, sigma: Any = None, *,
                         rel_step: float = 1e-4, **kw: Any) -> np.ndarray:
    """Observed information: the full Hessian of ``chi2/2`` at the best fit (keeps the second-derivative terms
    that Gauss-Newton drops, so it is the better curvature when residuals are large)."""
    prob = as_problem(model, x, y, sigma, **kw)
    q, _ = prob.best()
    return numerical_hessian(lambda p: 0.5 * prob.chi2(p), q, rel_step)


def laplace_approximation(logp: Callable[[np.ndarray], float], theta0: Sequence[float], *,
                          names: Optional[Sequence[str]] = None, bounds: Any = None, find_mode: bool = True,
                          rel_step: float = 1e-4) -> ParameterEstimate:
    """Gaussian (Laplace) approximation to a posterior ``exp(logp)`` around its mode.

    ``logp(theta)`` is any log-posterior (up to a constant). The mode is found from ``theta0`` unless
    ``find_mode=False`` (``theta0`` is then taken to be the mode). The covariance is the inverse Hessian of
    ``-logp`` and ``details['log_evidence']`` is the Laplace estimate
    ``logp(mode) + (d/2) log(2 pi) - (1/2) log det H`` for model comparison.
    """
    th0 = np.atleast_1d(np.asarray(theta0, dtype=float)).ravel()
    d = th0.size
    nm = list(names) if names is not None else [f"p{i}" for i in range(d)]

    def neg(p: np.ndarray) -> float:
        v = float(logp(p))
        return -v if np.isfinite(v) else 1e300

    mode = th0
    if find_mode:
        res = optimize.minimize(neg, th0, method="L-BFGS-B" if bounds is not None else "BFGS", bounds=bounds)
        mode = res.x
        if not res.success:
            warnings.warn(f"mode search did not converge ({res.message})", RuntimeWarning, stacklevel=2)
    H = numerical_hessian(neg, mode, rel_step)
    H = 0.5 * (H + H.T)
    w, V = np.linalg.eigh(H)
    if np.any(w <= 0):
        warnings.warn("the Hessian at the mode is not positive definite (not a proper maximum or a flat direction); "
                      "the covariance uses only the curved directions", RuntimeWarning, stacklevel=2)
    keep = w > 1e-12 * max(float(w.max()), 1e-300)
    cov = (V[:, keep] / w[keep]) @ V[:, keep].T
    logdet = float(np.sum(np.log(w[keep])))
    log_ev = float(-neg(mode) + 0.5 * d * np.log(2 * np.pi) - 0.5 * logdet)
    return ParameterEstimate(nm, mode, cov=cov, method="laplace approximation",
                             details={"log_evidence": log_ev, "log_posterior_at_mode": float(-neg(mode))})