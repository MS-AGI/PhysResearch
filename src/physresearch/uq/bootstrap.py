"""Bootstrap uncertainty for any :class:`~physresearch.uq.Problem`.

Works on the weighted residual vector ``r(theta)``, so it applies equally to a curve fit and to an inverse
problem whose forward map is a PDE/ODE solve. For a replicate, the data are replaced and the model refitted:

* ``'residual'``    resample the fitted residuals (rescaled by ``sqrt(n/dof)``): ``r*(theta) = r(theta) - r_hat + e*``
* ``'parametric'``  draw ``e*`` from the noise model (``N(0, 1)`` for known sigma, ``N(0, chi2/dof)`` otherwise)
* ``'case'``        resample whole data points (pairs): ``r*(theta) = r(theta)[idx]`` (assumes one independent
  residual per datum; the most assumption-free choice, and the noisiest for few data)

The result is a :class:`~physresearch.uq.ParameterEstimate` holding the replicates in ``samples``; ``confint`` gives
percentile intervals.
"""
from __future__ import annotations

import warnings
from typing import Any, Optional

import numpy as np

from ._problem import Problem, as_problem
from .results import ParameterEstimate

__all__ = ["bootstrap"]

_KINDS = ("residual", "parametric", "case")


def bootstrap(model: Any = None, x: Any = None, y: Any = None, sigma: Any = None, *, n_boot: int = 500,
              kind: str = "residual", rng: Any = None, max_nfev: Optional[int] = 200, **kw: Any) -> ParameterEstimate:
    """Bootstrap the free parameters (see the module docstring for ``kind``).

    Inputs are as for :func:`physresearch.uq.fisher_uncertainty`. Replicates whose refit fails or leaves the bounds'
    feasible region are discarded and counted in ``details['n_failed']``.
    """
    if kind not in _KINDS:
        raise ValueError(f"kind must be one of {_KINDS}")
    from physresearch._rng import resolve_rng
    g = resolve_rng(rng)
    prob = as_problem(model, x, y, sigma, **kw)
    q_hat, chi2_min = prob.best()
    r_hat = prob.residuals(q_hat)
    n = r_hat.size
    dof = prob.dof
    if kind == "residual" and dof <= 0:
        raise ValueError("residual bootstrap needs more data than free parameters")
    s = 1.0 if prob.sigma_known else float(np.sqrt(chi2_min / dof)) if dof > 0 else 1.0
    centred = r_hat - r_hat.mean() if kind == "residual" else r_hat
    scale = float(np.sqrt(n / dof)) if (kind == "residual" and dof > 0) else 1.0

    reps, fails = [], 0
    for _ in range(int(n_boot)):
        if kind == "case":
            idx = g.integers(0, n, size=n)

            def rb(q, idx=idx):
                return prob.residuals(q)[idx]
        else:
            e = scale * g.choice(centred, size=n, replace=True) if kind == "residual" else s * g.standard_normal(n)

            def rb(q, e=e):
                return prob.residuals(q) - r_hat + e
        try:
            sub = Problem(rb, q_hat, prob.names, n=n, sigma_known=prob.sigma_known, lo=prob.lo, hi=prob.hi)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                q, c, ok = sub.fit(max_nfev=max_nfev)
        except Exception:  # noqa: BLE001 - a failed replicate is counted, not fatal
            fails += 1
            continue
        if ok and np.all(np.isfinite(q)):
            reps.append(q)
        else:
            fails += 1
    if len(reps) < max(10, n_boot // 2):
        raise RuntimeError(f"only {len(reps)} of {n_boot} bootstrap fits converged; check the model or raise max_nfev")
    S = np.array(reps)
    details = {"n_boot": len(reps), "n_failed": fails, "kind": kind,
               "max_abs_bias": float(np.max(np.abs(S.mean(axis=0) - q_hat)))}
    return ParameterEstimate(prob.names, q_hat, samples=S, method=f"bootstrap ({kind})", details=details,
                             fixed=prob.fixed)