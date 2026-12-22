"""Stochastic dynamics: SDE integrators, Langevin dynamics, Fokker-Planck, rare events.

* :func:`euler_maruyama`, :func:`milstein` for ``dX = a(X,t) dt + b(X,t) dW`` (many paths at once).
* :func:`brownian_paths`, :func:`mean_square_displacement`, :func:`ornstein_uhlenbeck_exact`.
* :func:`langevin_overdamped`, :func:`langevin_baoab` (underdamped, configurational sampling).
* :class:`FokkerPlanck1D`: conservative finite-volume solution with Chang-Cooper fluxes
  (positivity preserving, exact stationary state), the PDE counterpart of the SDE.
* Rare events: :func:`kramers_rate`, :func:`mean_first_passage_time` (exact 1-D quadrature),
  :func:`fixed_effort_splitting` (multilevel splitting estimate of a small probability).
NumPy/SciPy only.
"""
from __future__ import annotations

from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np
from scipy import integrate, sparse
from scipy.sparse.linalg import splu

def euler_maruyama(drift: Callable, diffusion: Callable, x0, t_grid: Sequence[float], n_paths: int = 1,
                   seed: Optional[int] = None) -> np.ndarray:
    """Paths of ``dX = drift(X,t) dt + diffusion(X,t) dW``. State shape (d,) or scalar; returns
    ``(n_times, n_paths, d)``. ``diffusion`` returns (n_paths, d) (diagonal noise) or (n_paths, d, m)."""
    rng = np.random.default_rng(seed)
    t = np.asarray(t_grid, float)
    x = np.broadcast_to(np.atleast_1d(np.asarray(x0, float)), (n_paths, np.atleast_1d(x0).size)).copy()
    out = np.empty((len(t), *x.shape))
    out[0] = x
    for k in range(len(t) - 1):
        dt = t[k + 1] - t[k]
        a, b = np.asarray(drift(x, t[k])), np.asarray(diffusion(x, t[k]))
        if b.ndim == 3:
            dw = rng.normal(size=(n_paths, b.shape[2])) * np.sqrt(dt)
            x = x + a * dt + np.einsum("pdm,pm->pd", b, dw)
        else:
            x = x + a * dt + b * rng.normal(size=x.shape) * np.sqrt(dt)
        out[k + 1] = x
    return out


def milstein(drift: Callable, diffusion: Callable, diffusion_dx: Callable, x0, t_grid: Sequence[float],
             n_paths: int = 1, seed: Optional[int] = None) -> np.ndarray:
    """Milstein scheme (strong order 1) for scalar-noise, diagonal SDEs:
    adds ``0.5 b b' (dW^2 - dt)``. ``diffusion_dx(X,t)`` is ``db/dx``."""
    rng = np.random.default_rng(seed)
    t = np.asarray(t_grid, float)
    x = np.broadcast_to(np.atleast_1d(np.asarray(x0, float)), (n_paths, np.atleast_1d(x0).size)).copy()
    out = np.empty((len(t), *x.shape))
    out[0] = x
    for k in range(len(t) - 1):
        dt = t[k + 1] - t[k]
        dw = rng.normal(size=x.shape) * np.sqrt(dt)
        b = np.asarray(diffusion(x, t[k]))
        x = x + np.asarray(drift(x, t[k])) * dt + b * dw + 0.5 * b * np.asarray(diffusion_dx(x, t[k])) * (dw ** 2 - dt)
        out[k + 1] = x
    return out


def brownian_paths(n_steps: int, dt: float, n_paths: int = 1, dim: int = 1, D: float = 0.5,
                   seed: Optional[int] = None) -> np.ndarray:
    """Free Brownian motion with diffusion constant ``D`` (``<x^2> = 2 D d t``); (n_steps+1, n_paths, dim)."""
    rng = np.random.default_rng(seed)
    inc = rng.normal(scale=np.sqrt(2 * D * dt), size=(n_steps, n_paths, dim))
    return np.concatenate([np.zeros((1, n_paths, dim)), np.cumsum(inc, axis=0)], axis=0)


def mean_square_displacement(paths: np.ndarray, max_lag: Optional[int] = None) -> np.ndarray:
    """Time-averaged, ensemble-averaged MSD for lags ``0..max_lag`` from (n_times, n_paths, dim) paths."""
    n = paths.shape[0]
    max_lag = (n - 1) if max_lag is None else min(max_lag, n - 1)
    return np.array([np.mean(np.sum((paths[l:] - paths[:n - l]) ** 2, axis=-1)) if l else 0.0
                     for l in range(max_lag + 1)])


def ornstein_uhlenbeck_exact(x0: float, t: np.ndarray, theta: float, mu: float, sigma: float
                             ) -> Tuple[np.ndarray, np.ndarray]:
    """Mean and variance of ``dX = theta (mu - X) dt + sigma dW`` started at ``x0``."""
    t = np.asarray(t, float)
    return (mu + (x0 - mu) * np.exp(-theta * t),
            sigma ** 2 / (2 * theta) * (1 - np.exp(-2 * theta * t)))


def langevin_overdamped(force: Callable[[np.ndarray], np.ndarray], x0, dt: float, n_steps: int, *,
                        D: float = 1.0, kT: float = 1.0, n_paths: int = 1, seed: Optional[int] = None,
                        record_every: int = 1) -> np.ndarray:
    """Brownian dynamics ``dx = (D/kT) F dt + sqrt(2 D dt) xi``; Boltzmann sampling of ``exp(-U/kT)``."""
    rng = np.random.default_rng(seed)
    x = np.broadcast_to(np.atleast_1d(np.asarray(x0, float)), (n_paths, np.atleast_1d(x0).size)).copy()
    rec = [x.copy()]
    for k in range(n_steps):
        x = x + D / kT * force(x) * dt + np.sqrt(2 * D * dt) * rng.normal(size=x.shape)
        if (k + 1) % record_every == 0:
            rec.append(x.copy())
    return np.array(rec)


def langevin_baoab(force: Callable[[np.ndarray], np.ndarray], x0, v0, dt: float, n_steps: int, *, gamma: float = 1.0,
                   kT: float = 1.0, mass: float = 1.0, n_paths: int = 1, seed: Optional[int] = None,
                   record_every: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """Underdamped Langevin ``m dv = F dt - gamma m v dt + sqrt(2 gamma m kT) dW`` with the BAOAB splitting
    (Leimkuhler-Matthews), which samples the configurational Boltzmann distribution very accurately."""
    rng = np.random.default_rng(seed)
    d = np.atleast_1d(x0).size
    x = np.broadcast_to(np.atleast_1d(np.asarray(x0, float)), (n_paths, d)).copy()
    v = np.broadcast_to(np.atleast_1d(np.asarray(v0, float)), (n_paths, d)).copy()
    c1 = np.exp(-gamma * dt)
    c2 = np.sqrt((1 - c1 ** 2) * kT / mass)
    f = force(x)
    X, V = [x.copy()], [v.copy()]
    for k in range(n_steps):
        v = v + 0.5 * dt * f / mass
        x = x + 0.5 * dt * v
        v = c1 * v + c2 * rng.normal(size=v.shape)
        x = x + 0.5 * dt * v
        f = force(x)
        v = v + 0.5 * dt * f / mass
        if (k + 1) % record_every == 0:
            X.append(x.copy()); V.append(v.copy())
    return np.array(X), np.array(V)


class FokkerPlanck1D:
    """``dp/dt = -d/dx [ A(x) p - D(x) dp/dx ]`` on ``[a, b]``, finite volume with Chang-Cooper weights.

    Zero-flux (reflecting) boundaries conserve ``integral p`` exactly; backward-Euler (or
    Crank-Nicolson, ``theta=0.5``) time stepping; the discrete stationary state is the
    exact Boltzmann-like solution ``p ~ exp(integral A/D)`` for the face-centred coefficients.
    """

    def __init__(self, a: float, b: float, n: int, drift: Callable[[np.ndarray], np.ndarray],
                 diffusion: Callable[[np.ndarray], np.ndarray]) -> None:
        self.edges = np.linspace(a, b, n + 1)
        self.x = 0.5 * (self.edges[1:] + self.edges[:-1])
        self.h = (b - a) / n
        self.n = n
        xf = self.edges[1:-1]
        A, D = np.asarray(drift(xf), float), np.asarray(diffusion(xf), float)
        w = A * self.h / D
        with np.errstate(divide="ignore", invalid="ignore"):
            delta = np.where(np.abs(w) < 1e-8, 0.5 - w / 12.0, 1.0 / w - 1.0 / np.expm1(w))
        # flux at face i+1/2: F = (D/h) [ (1-delta) ... ] written as F = c_l p_i - c_r p_{i+1}
        cl = A * (1 - delta) + D / self.h
        cr = D / self.h - A * delta
        self.cl, self.cr = cl, cr
        L = sparse.lil_matrix((n, n))
        for i in range(n - 1):               # face between cell i and i+1
            L[i, i] -= cl[i] / self.h; L[i, i + 1] += cr[i] / self.h
            L[i + 1, i] += cl[i] / self.h; L[i + 1, i + 1] -= cr[i] / self.h
        self.L = L.tocsc()

    def evolve(self, p0: np.ndarray, times: Sequence[float], theta: float = 1.0, substeps: int = 1) -> np.ndarray:
        """Densities at ``times`` (first entry is the starting time)."""
        p = np.asarray(p0, float).copy()
        t = np.asarray(times, float)
        out = [p.copy()]
        I = sparse.identity(self.n, format="csc")
        for k in range(len(t) - 1):
            dt = (t[k + 1] - t[k]) / substeps
            lu = splu((I - theta * dt * self.L).tocsc())
            for _ in range(substeps):
                p = lu.solve(p + (1 - theta) * dt * (self.L @ p))
            out.append(p.copy())
        return np.array(out)

    def stationary(self) -> np.ndarray:
        """Normalised stationary density (null vector of the generator)."""
        ratio = self.cl / self.cr
        logp = np.concatenate([[0.0], np.cumsum(np.log(ratio))])
        p = np.exp(logp - logp.max())
        return p / (p.sum() * self.h)

    def moments(self, p: np.ndarray) -> Tuple[float, float]:
        m = float(np.sum(self.x * p) * self.h)
        return m, float(np.sum((self.x - m) ** 2 * p) * self.h)


def mean_first_passage_time(potential: Callable[[np.ndarray], np.ndarray], x0: float, a: float, b: float, *,
                            D: float = 1.0, kT: float = 1.0, reflecting: str = "left") -> float:
    """Mean exit time of overdamped diffusion in ``U`` from ``x0`` to the absorbing boundary ``b``
    (reflecting at ``a``) -- or the reverse with ``reflecting="right"``. Exact quadrature
    ``T = (1/D) int_{x0}^{b} e^{U(y)/kT} int_a^y e^{-U(z)/kT} dz dy``."""
    beta = 1.0 / kT
    if reflecting == "right":
        flip = lambda y: potential(-y)
        return mean_first_passage_time(flip, -x0, -b, -a, D=D, kT=kT, reflecting="left")
    inner = lambda y: integrate.quad(lambda z: np.exp(-beta * potential(np.array(z))), a, y, limit=200)[0]
    outer = lambda y: np.exp(beta * potential(np.array(y))) * inner(y)
    return float(integrate.quad(outer, x0, b, limit=200)[0] / D)


def kramers_rate(potential: Callable[[np.ndarray], np.ndarray], x_min: float, x_barrier: float, *, gamma: float = 1.0,
                 kT: float = 1.0, mass: float = 1.0, regime: str = "overdamped", h: float = 1e-4) -> float:
    """Kramers escape rate from a minimum over a barrier from curvatures of ``potential``.
    ``overdamped``: ``w_min w_b / (2 pi gamma) e^{-dU/kT}``; ``underdamped`` (spatial-diffusion-limited) adds
    the Kramers turnover factor ``sqrt(gamma^2/4 + w_b^2) - gamma/2) / w_b``. ``gamma`` is the friction rate
    (mass=1 units); for Brownian dynamics with diffusion constant ``D`` use ``gamma = kT / D``."""
    U = potential
    k = lambda x: (U(np.array(x + h)) - 2 * U(np.array(x)) + U(np.array(x - h))) / h ** 2
    wmin, wb = np.sqrt(abs(k(x_min)) / mass), np.sqrt(abs(k(x_barrier)) / mass)
    dU = float(U(np.array(x_barrier)) - U(np.array(x_min)))
    pref = wmin / (2 * np.pi) * (np.sqrt(gamma ** 2 / 4 + wb ** 2) - gamma / 2) / wb
    if regime == "overdamped":
        pref = wmin * wb / (2 * np.pi * gamma)
    return float(pref * np.exp(-dU / kT))


def fixed_effort_splitting(step: Callable[[np.ndarray, np.random.Generator], np.ndarray],
                           sample_start: Callable[[int, np.random.Generator], np.ndarray],
                           score: Callable[[np.ndarray], np.ndarray], levels: Sequence[float], *,
                           n_per_level: int = 500, n_steps: int = 200, seed: Optional[int] = None
                           ) -> Dict[str, object]:
    """Fixed-effort multilevel splitting estimate of ``P(score reaches levels[-1] within n_steps)``.

    Each stage launches ``n_per_level`` trajectories of ``n_steps`` from the states that crossed the
    previous level (resampled), recording the first state at which ``score >= level``. The estimate is
    the product of stage success fractions; the stage list is returned so the error can be judged.
    """
    rng = np.random.default_rng(seed)
    starts = sample_start(n_per_level, rng)
    elapsed = np.zeros(len(starts), int)          # steps already used, so the total budget is n_steps
    probs = []
    for lev in levels:
        x = starts.copy()
        hit = np.zeros(len(x), bool)
        frozen = x.copy()
        t_hit = elapsed.copy()
        for k in range(n_steps):
            alive = (~hit) & (elapsed + k < n_steps)
            if not alive.any():
                break
            x = step(x, rng)
            new = alive & (score(x) >= lev)
            frozen[new] = x[new]
            t_hit[new] = elapsed[new] + k + 1
            hit |= new
        probs.append(float(hit.mean()))
        if not hit.any():
            return {"probability": 0.0, "stage_probabilities": probs}
        pick = rng.integers(0, hit.sum(), size=n_per_level)
        starts, elapsed = frozen[hit][pick], t_hit[hit][pick]
    return {"probability": float(np.prod(probs)), "stage_probabilities": probs}


__all__ = [
    "euler_maruyama", "milstein", "brownian_paths", "mean_square_displacement", "ornstein_uhlenbeck_exact",
    "langevin_overdamped", "langevin_baoab", "FokkerPlanck1D", "kramers_rate", "mean_first_passage_time",
    "fixed_effort_splitting",
]