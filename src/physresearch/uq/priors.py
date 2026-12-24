"""Independent one-dimensional priors for the Bayesian methods (MCMC, nested sampling, variational inference).

Each prior provides ``logpdf``, the inverse CDF ``ppf`` (nested sampling samples the unit cube and maps it
through ``ppf``) and ``rvs``. A :class:`PriorSet` is a product of them, one per parameter.

>>> from physresearch.uq import priors
>>> ps = priors.PriorSet([priors.Uniform(0, 5), priors.LogUniform(1e-3, 1.0), priors.Normal(0, 2)])
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
from scipy import stats

__all__ = ["Prior", "Uniform", "LogUniform", "Normal", "LogNormal", "HalfNormal", "TruncatedNormal", "FromScipy",
           "Flat", "PriorSet", "as_priors"]


class Prior:
    """Base class of a 1-D prior."""

    lo: float = -math.inf
    hi: float = math.inf

    def logpdf(self, x: Any) -> Any:
        raise NotImplementedError

    def ppf(self, u: Any) -> Any:
        raise NotImplementedError

    def rvs(self, size: Any = None, rng: Optional[np.random.Generator] = None) -> Any:
        rng = np.random.default_rng() if rng is None else rng
        return self.ppf(rng.uniform(size=size))


class Flat(Prior):
    """Improper flat prior (valid for MCMC and VI, not for nested sampling, which needs a proper prior)."""

    def logpdf(self, x):
        return np.zeros_like(np.asarray(x, dtype=float))

    def ppf(self, u):
        raise ValueError("a Flat prior has no inverse CDF: give nested sampling a proper prior (e.g. Uniform)")


class Uniform(Prior):
    def __init__(self, lo: float, hi: float) -> None:
        if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
            raise ValueError("Uniform needs finite lo < hi")
        self.lo, self.hi = float(lo), float(hi)

    def logpdf(self, x):
        x = np.asarray(x, dtype=float)
        return np.where((x >= self.lo) & (x <= self.hi), -math.log(self.hi - self.lo), -np.inf)

    def ppf(self, u):
        return self.lo + (self.hi - self.lo) * np.asarray(u, dtype=float)


class LogUniform(Prior):
    """Jeffreys (scale-invariant) prior on a positive parameter, uniform in ``log x`` over ``[lo, hi]``."""

    def __init__(self, lo: float, hi: float) -> None:
        if not (0 < lo < hi < math.inf):
            raise ValueError("LogUniform needs 0 < lo < hi < inf")
        self.lo, self.hi = float(lo), float(hi)
        self._norm = math.log(self.hi / self.lo)

    def logpdf(self, x):
        x = np.asarray(x, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where((x >= self.lo) & (x <= self.hi), -np.log(x) - math.log(self._norm), -np.inf)

    def ppf(self, u):
        return self.lo * np.exp(self._norm * np.asarray(u, dtype=float))


class FromScipy(Prior):
    """Any frozen ``scipy.stats`` distribution, e.g. ``FromScipy(stats.gamma(2.0, scale=0.5))``."""

    def __init__(self, dist: Any) -> None:
        self.dist = dist
        self.lo, self.hi = (float(v) for v in dist.support())

    def logpdf(self, x):
        return self.dist.logpdf(x)

    def ppf(self, u):
        return self.dist.ppf(u)

    def rvs(self, size=None, rng=None):
        return self.dist.rvs(size=size, random_state=rng)


class Normal(FromScipy):
    def __init__(self, mu: float, sd: float) -> None:
        if sd <= 0:
            raise ValueError("sd must be positive")
        super().__init__(stats.norm(mu, sd))
        self.mu, self.sd = float(mu), float(sd)


class LogNormal(FromScipy):
    """``log x ~ Normal(mu, sd)`` (``x > 0``)."""

    def __init__(self, mu: float, sd: float) -> None:
        if sd <= 0:
            raise ValueError("sd must be positive")
        super().__init__(stats.lognorm(s=sd, scale=math.exp(mu)))


class HalfNormal(FromScipy):
    def __init__(self, scale: float) -> None:
        if scale <= 0:
            raise ValueError("scale must be positive")
        super().__init__(stats.halfnorm(scale=scale))


class TruncatedNormal(FromScipy):
    def __init__(self, mu: float, sd: float, lo: float, hi: float) -> None:
        if sd <= 0 or not lo < hi:
            raise ValueError("need sd > 0 and lo < hi")
        super().__init__(stats.truncnorm((lo - mu) / sd, (hi - mu) / sd, loc=mu, scale=sd))


class PriorSet:
    """Product of independent priors, one per parameter, in the parameter order of the problem."""

    def __init__(self, priors: Sequence[Prior]) -> None:
        self.priors: List[Prior] = list(priors)

    def __len__(self) -> int:
        return len(self.priors)

    def logpdf(self, theta: Any) -> float:
        th = np.asarray(theta, dtype=float).ravel()
        total = 0.0
        for p, v in zip(self.priors, th):
            lp = float(p.logpdf(v))
            if lp == -math.inf:
                return -math.inf
            total += lp
        return total

    def ppf(self, u: Any) -> np.ndarray:
        u = np.asarray(u, dtype=float)
        return np.array([float(p.ppf(ui)) for p, ui in zip(self.priors, u.ravel())])

    def rvs(self, n: int, rng: Optional[np.random.Generator] = None) -> np.ndarray:
        rng = np.random.default_rng() if rng is None else rng
        return np.column_stack([np.asarray(p.rvs(n, rng), dtype=float) for p in self.priors])

    @property
    def proper(self) -> bool:
        return not any(isinstance(p, Flat) for p in self.priors)


def as_priors(spec: Any, names: Sequence[str], lo: Optional[np.ndarray] = None, hi: Optional[np.ndarray] = None,
              default: Optional[Sequence[Prior]] = None) -> PriorSet:
    """Normalise a user prior specification to a :class:`PriorSet`.

    ``spec`` is ``None`` (use bounds as uniform priors where finite, else ``default`` or flat), a
    :class:`PriorSet`, a list with one :class:`Prior` or ``(lo, hi)`` tuple per parameter, or a dict by name.
    """
    n = len(names)
    if isinstance(spec, PriorSet):
        if len(spec) != n:
            raise ValueError(f"{len(spec)} priors for {n} parameters")
        return spec
    items: List[Any]
    if isinstance(spec, dict):
        unknown = set(spec) - set(names)
        if unknown:
            raise ValueError(f"priors for unknown parameters {sorted(unknown)}; free parameters: {list(names)}")
        items = [spec.get(k) for k in names]
    elif spec is None:
        items = [None] * n
    else:
        items = list(spec)
        if len(items) != n:
            raise ValueError(f"{len(items)} priors for {n} parameters")
    out: List[Prior] = []
    for i, it in enumerate(items):
        if isinstance(it, Prior):
            out.append(it)
        elif isinstance(it, (tuple, list)) and len(it) == 2:
            out.append(Uniform(float(it[0]), float(it[1])))
        elif it is None:
            if lo is not None and hi is not None and np.isfinite(lo[i]) and np.isfinite(hi[i]):
                out.append(Uniform(float(lo[i]), float(hi[i])))
            elif default is not None:
                out.append(default[i])
            else:
                out.append(Flat())
        else:
            raise TypeError(f"cannot interpret prior {it!r} for parameter {names[i]!r}")
    return PriorSet(out)