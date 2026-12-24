"""Propagate parameter uncertainty to derived quantities and model predictions.

* :func:`propagate`        ``f(theta)`` -> mean, std and interval by the delta method (``'linear'``) or by pushing
  draws of the estimate through ``f`` (``'sampling'``, the default whenever the estimate has samples).
* :func:`predictive_band`  confidence band of ``model(x, *theta)`` on a grid, optionally with the observation noise
  added to give a prediction band.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional

import numpy as np

from ._problem import numerical_jacobian
from .results import ParameterEstimate

__all__ = ["propagate", "predictive_band", "PropagatedValue"]


class PropagatedValue:
    """Mean/std/interval of a derived quantity (scalar or array-valued)."""

    def __init__(self, mean, std, lower, upper, level, method, samples=None):
        self.mean, self.std, self.lower, self.upper = mean, std, lower, upper
        self.level, self.method, self.samples = level, method, samples

    def __repr__(self) -> str:
        return (f"PropagatedValue({self.method}: mean={np.round(self.mean, 6)}, std={np.round(self.std, 6)}, "
                f"{int(round(self.level * 100))}% [{np.round(self.lower, 6)}, {np.round(self.upper, 6)}])")


def _full(est: ParameterEstimate) -> Callable[[np.ndarray], np.ndarray]:
    return lambda th: np.asarray(th, dtype=float)


def propagate(f: Callable[[np.ndarray], Any], est: ParameterEstimate, *, method: str = "auto",
              level: float = 0.95, n: int = 2000, rng: Any = None, rel_step: float = 1e-5) -> PropagatedValue:
    """Uncertainty of ``f(theta)`` where ``theta`` has the distribution described by ``est``.

    ``f`` takes the vector of free parameters (in ``est.names`` order). ``method='linear'`` uses
    ``cov_f = G cov G^T`` with a numerical gradient; ``'sampling'`` evaluates ``f`` on ``n`` draws (percentile
    interval); ``'auto'`` picks sampling when ``est`` carries samples and linear otherwise.
    """
    if not 0.0 < level < 1.0:
        raise ValueError("level must be in (0, 1)")
    use = method
    if use == "auto":
        use = "sampling" if est.samples is not None else "linear"
    if use == "linear":
        th = est.values
        f0 = np.asarray(f(th), dtype=float)
        G = numerical_jacobian(lambda p: np.asarray(f(p), dtype=float), th, rel_step)
        var = np.einsum("ij,jk,ik->i", G, est.cov, G).reshape(f0.shape)
        sd = np.sqrt(np.clip(var, 0.0, None))
        from scipy import stats
        z = stats.t.ppf(0.5 + level / 2, est.dof) if est.dof else stats.norm.ppf(0.5 + level / 2)
        return PropagatedValue(f0, sd, f0 - z * sd, f0 + z * sd, level, "linear")
    if use == "sampling":
        D = est.draw(n, rng)
        vals = np.array([np.asarray(f(t), dtype=float) for t in D])
        a, b = np.quantile(vals, [0.5 - level / 2, 0.5 + level / 2], axis=0)
        return PropagatedValue(vals.mean(axis=0), vals.std(axis=0, ddof=1), a, b, level, "sampling", vals)
    raise ValueError("method must be 'auto', 'linear' or 'sampling'")


def predictive_band(model: Callable[..., Any], x: Any, est: ParameterEstimate, *, sigma: Optional[float] = None,
                    fixed_values: Optional[Dict[str, float]] = None, level: float = 0.95, n: int = 2000,
                    rng: Any = None) -> Dict[str, np.ndarray]:
    """Band of ``model(x, *theta)`` over the parameter uncertainty.

    ``est`` holds the free parameters; fixed ones (``est.fixed``, or ``fixed_values``) are re-inserted by name and
    the full vector is passed to ``model`` in the order of its signature, so the model must take its
    parameters in the order ``free..., fixed...`` unless ``names`` of all parameters are already ``est.names``.
    Pass ``sigma`` to add Gaussian observation noise and get a *prediction* band instead of a confidence band.
    """
    from physresearch._rng import resolve_rng
    g = resolve_rng(rng)
    xa = np.asarray(x, dtype=float)
    extra = [v for _, v in {**est.fixed, **(fixed_values or {})}.items()]
    D = est.draw(n, g)
    ys = np.array([np.asarray(model(xa, *t, *extra), dtype=float) for t in D])
    if sigma is not None:
        ys = ys + float(sigma) * g.standard_normal(ys.shape)
    a, m, b = np.quantile(ys, [0.5 - level / 2, 0.5, 0.5 + level / 2], axis=0)
    return {"x": xa, "median": m, "lower": a, "upper": b, "mean": ys.mean(axis=0), "std": ys.std(axis=0, ddof=1)}