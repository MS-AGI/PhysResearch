"""Statistical mechanics: lattice Monte Carlo, analysis and free energies.

* Models on a periodic hypercubic lattice (1-3 dimensions): :class:`IsingModel`,
  :class:`PottsModel`, :class:`XYModel`, :class:`HeisenbergModel`.
* Updates: vectorised checkerboard Metropolis for all models, Wolff cluster
  updates for Ising and Potts, and replica exchange (parallel tempering).
* Analysis: autocorrelation time, jackknife and binning errors, specific heat,
  susceptibility, Binder cumulant, finite-size scaling (Binder crossing, data
  collapse, power-law fits for critical exponents).
* Free energy: Zwanzig exponential averaging, Bennett acceptance ratio,
  thermodynamic integration, and integration of the energy along temperature.
* Exact 2-D Ising (Onsager) results for validation.

Conventions: energies and magnetisations are per site, ``k_B = 1``, couplings in
units where ``J = 1`` unless given.
"""
from __future__ import annotations

from collections import deque
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import optimize
from scipy.integrate import simpson, trapezoid
from scipy.special import ellipk

# ------------------------------------------------------------------------ lattice base
class _Lattice:
    """Shared lattice machinery: neighbour sums, sublattice masks and total counts."""

    name = "lattice"

    def __init__(self, L: int, dim: int = 2, J: float = 1.0, seed: Optional[int] = None) -> None:
        if L < 2 or L % 2:
            raise ValueError("L must be an even integer >= 2 (checkerboard updates need even size)")
        if dim not in (1, 2, 3):
            raise ValueError("dim must be 1, 2 or 3")
        self.L, self.dim, self.J = int(L), int(dim), float(J)
        self.N = self.L ** self.dim
        self.shape = (self.L,) * self.dim
        self.rng = np.random.default_rng(seed)
        idx = np.indices(self.shape).sum(axis=0)
        self._masks = [(idx % 2) == p for p in (0, 1)]
        flat = np.arange(self.N).reshape(self.shape)
        self.neighbors = np.stack(
            [np.roll(flat, s, axis=ax).ravel() for ax in range(self.dim) for s in (1, -1)], axis=1)

    def _nbr_sum(self, arr: np.ndarray) -> np.ndarray:
        """Sum of neighbouring values; ``arr`` has the lattice shape (plus optional trailing axes)."""
        out = np.zeros_like(arr)
        for ax in range(self.dim):
            out = out + np.roll(arr, 1, axis=ax) + np.roll(arr, -1, axis=ax)
        return out

    # -- API every model implements
    def sweep(self, T: float) -> float:            # pragma: no cover - interface
        raise NotImplementedError

    def energy(self) -> float:                     # pragma: no cover
        raise NotImplementedError

    def magnetization(self) -> float:              # pragma: no cover
        raise NotImplementedError

    def total_energy(self) -> float:
        return self.energy() * self.N

    def get_state(self) -> np.ndarray:
        return self.state.copy()

    def set_state(self, s: np.ndarray) -> None:
        self.state = np.array(s, copy=True)


# ------------------------------------------------------------------------- Ising / Potts
def _metropolis_accept(dE: np.ndarray, beta: float) -> np.ndarray:
    """Acceptance probability of a symmetric single-site proposal: ``min(1, e^{-beta dE})`` except that
    zero-energy moves are accepted with probability 1/2 (still detailed balance, since ``a(0)`` is
    unconstrained). Accepting them always makes the parallel checkerboard update deterministic on states
    where every spin has ``dE = 0`` and leaves such states unreachable (non-ergodic on short 1-D rings)."""
    p = np.exp(-beta * np.clip(dE, 0, 50 / beta))
    return np.where(dE < 0, 1.0, np.where(dE == 0, 0.5, p))


class IsingModel(_Lattice):
    """``H = -J sum_<ij> s_i s_j - h sum_i s_i`` with ``s = +/-1``."""

    name = "ising"

    def __init__(self, L: int, dim: int = 2, J: float = 1.0, h: float = 0.0, seed: Optional[int] = None,
                 start: str = "random") -> None:
        super().__init__(L, dim, J, seed)
        self.h = float(h)
        self.state = (np.ones(self.shape, dtype=np.int8) if start == "ordered"
                      else (2 * self.rng.integers(0, 2, size=self.shape) - 1).astype(np.int8))

    def sweep(self, T: float) -> float:
        beta = 1.0 / T
        acc = 0.0
        s = self.state
        for mask in self._masks:
            nb = self._nbr_sum(s.astype(np.int16))
            dE = 2.0 * s * (self.J * nb + self.h)
            flip = mask & (self.rng.random(self.shape) < _metropolis_accept(dE, beta))
            s[flip] *= -1
            acc += flip.sum()
        return acc / self.N

    def energy(self) -> float:
        s = self.state.astype(float)
        bonds = sum((s * np.roll(s, 1, axis=ax)).sum() for ax in range(self.dim))
        return float((-self.J * bonds - self.h * s.sum()) / self.N)

    def magnetization(self) -> float:
        return float(abs(self.state.sum()) / self.N)

    def wolff_step(self, T: float) -> int:
        """One Wolff cluster flip (valid for ``h = 0``). Returns the cluster size."""
        if self.h != 0.0:
            raise ValueError("Wolff updates require h = 0")
        p = 1.0 - np.exp(-2.0 * self.J / T)
        flat = self.state.reshape(-1)
        seed = int(self.rng.integers(self.N))
        val = flat[seed]
        in_cluster = np.zeros(self.N, dtype=bool)
        in_cluster[seed] = True
        stack = [seed]
        size = 1
        nbrs = self.neighbors
        rand = self.rng.random
        while stack:
            i = stack.pop()
            cand = nbrs[i]
            ok = (~in_cluster[cand]) & (flat[cand] == val)
            for j in cand[ok]:
                if not in_cluster[j] and rand() < p:
                    in_cluster[j] = True
                    stack.append(j)
                    size += 1
        flat[in_cluster] *= -1
        return size


class PottsModel(_Lattice):
    """``H = -J sum_<ij> delta(s_i, s_j)`` with ``s in {0..q-1}``."""

    name = "potts"

    def __init__(self, L: int, q: int = 3, dim: int = 2, J: float = 1.0, seed: Optional[int] = None) -> None:
        super().__init__(L, dim, J, seed)
        if q < 2:
            raise ValueError("q must be >= 2")
        self.q = int(q)
        self.state = self.rng.integers(0, self.q, size=self.shape).astype(np.int8)

    def _count(self, s: np.ndarray, value: np.ndarray) -> np.ndarray:
        c = np.zeros(self.shape, dtype=np.int16)
        for ax in range(self.dim):
            c += (np.roll(s, 1, axis=ax) == value)
            c += (np.roll(s, -1, axis=ax) == value)
        return c

    def sweep(self, T: float) -> float:
        beta = 1.0 / T
        acc = 0.0
        s = self.state
        for mask in self._masks:
            new = ((s + self.rng.integers(1, self.q, size=self.shape)) % self.q).astype(np.int8)
            dE = -self.J * (self._count(s, new) - self._count(s, s))
            flip = mask & (self.rng.random(self.shape) < _metropolis_accept(dE, beta))
            s[flip] = new[flip]
            acc += flip.sum()
        return acc / self.N

    def energy(self) -> float:
        s = self.state
        return float(-self.J * sum((s == np.roll(s, 1, axis=ax)).sum() for ax in range(self.dim)) / self.N)

    def magnetization(self) -> float:
        counts = np.bincount(self.state.ravel(), minlength=self.q)
        return float((self.q * counts.max() / self.N - 1.0) / (self.q - 1.0))

    def wolff_step(self, T: float) -> int:
        p = 1.0 - np.exp(-self.J / T)
        flat = self.state.reshape(-1)
        seed = int(self.rng.integers(self.N))
        val = flat[seed]
        new_val = (val + self.rng.integers(1, self.q)) % self.q
        in_cluster = np.zeros(self.N, dtype=bool)
        in_cluster[seed] = True
        stack, size = [seed], 1
        while stack:
            i = stack.pop()
            cand = self.neighbors[i]
            for j in cand[(~in_cluster[cand]) & (flat[cand] == val)]:
                if not in_cluster[j] and self.rng.random() < p:
                    in_cluster[j] = True
                    stack.append(j)
                    size += 1
        flat[in_cluster] = new_val
        return size


# --------------------------------------------------------------------- XY / Heisenberg
class XYModel(_Lattice):
    """``H = -J sum_<ij> cos(theta_i - theta_j)``. Metropolis with an adaptive step."""

    name = "xy"

    def __init__(self, L: int, dim: int = 2, J: float = 1.0, seed: Optional[int] = None) -> None:
        super().__init__(L, dim, J, seed)
        self.state = self.rng.uniform(0, 2 * np.pi, size=self.shape)
        self.delta = 1.0

    def sweep(self, T: float) -> float:
        beta = 1.0 / T
        th = self.state
        acc = 0.0
        for mask in self._masks:
            new = th + self.rng.uniform(-self.delta, self.delta, size=self.shape)
            dE = np.zeros(self.shape)
            for ax in range(self.dim):
                for sh in (1, -1):
                    nb = np.roll(th, sh, axis=ax)
                    dE -= self.J * (np.cos(new - nb) - np.cos(th - nb))
            flip = mask & ((dE <= 0) | (self.rng.random(self.shape) < np.exp(-beta * np.clip(dE, 0, 50 / beta))))
            th[flip] = new[flip]
            acc += flip.sum()
        rate = acc / self.N
        self.delta = float(np.clip(self.delta * np.exp(rate - 0.5), 0.05, np.pi))
        self.state = np.mod(th, 2 * np.pi)
        return rate

    def energy(self) -> float:
        th = self.state
        return float(-self.J * sum(np.cos(th - np.roll(th, 1, axis=ax)).sum() for ax in range(self.dim)) / self.N)

    def magnetization(self) -> float:
        return float(np.hypot(np.cos(self.state).sum(), np.sin(self.state).sum()) / self.N)

    def helicity_modulus(self, T: float) -> float:
        """Spin stiffness along axis 0 (a Kosterlitz-Thouless diagnostic)."""
        th = self.state
        d = th - np.roll(th, 1, axis=0)
        return float((self.J * np.cos(d).sum() - (self.J ** 2 / T) * np.sin(d).sum() ** 2) / self.N)


class HeisenbergModel(_Lattice):
    """Classical Heisenberg model ``H = -J sum_<ij> S_i . S_j`` with unit vectors."""

    name = "heisenberg"

    def __init__(self, L: int, dim: int = 3, J: float = 1.0, seed: Optional[int] = None) -> None:
        super().__init__(L, dim, J, seed)
        v = self.rng.normal(size=self.shape + (3,))
        self.state = v / np.linalg.norm(v, axis=-1, keepdims=True)
        self.delta = 0.5

    def sweep(self, T: float) -> float:
        beta = 1.0 / T
        s = self.state
        acc = 0.0
        for mask in self._masks:
            nb = self._nbr_sum(s)
            new = s + self.delta * self.rng.normal(size=s.shape)
            new /= np.linalg.norm(new, axis=-1, keepdims=True)
            dE = -self.J * np.einsum("...c,...c->...", new - s, nb)
            flip = mask & ((dE <= 0) | (self.rng.random(self.shape) < np.exp(-beta * np.clip(dE, 0, 50 / beta))))
            s[flip] = new[flip]
            acc += flip.sum()
        rate = acc / self.N
        self.delta = float(np.clip(self.delta * np.exp(rate - 0.5), 0.02, 2.0))
        return rate

    def energy(self) -> float:
        s = self.state
        return float(-self.J * sum(np.einsum("...c,...c->...", s, np.roll(s, 1, axis=ax)).sum()
                                   for ax in range(self.dim)) / self.N)

    def magnetization(self) -> float:
        return float(np.linalg.norm(self.state.reshape(-1, 3).sum(axis=0)) / self.N)


# ---------------------------------------------------------------------------- drivers
def simulate(model: _Lattice, T: float, n_therm: int = 500, n_meas: int = 2000, *,
             algorithm: str = "metropolis", every: int = 1) -> Dict[str, np.ndarray]:
    """Equilibrate then measure. Returns ``{"e", "m"}`` per-site samples.

    ``algorithm`` is ``"metropolis"`` or ``"wolff"`` (Ising and Potts). One
    ``wolff`` measurement step is a fixed number of cluster flips, chosen from the mean
    cluster size after burn-in so that about one lattice volume of spins moves, so costs
    are comparable between algorithms.
    """
    if algorithm not in ("metropolis", "wolff"):
        raise ValueError("algorithm must be 'metropolis' or 'wolff'")
    flips = 1                                       # elementary moves per ``step`` (Wolff: cluster flips)

    def step() -> None:
        if algorithm == "metropolis":
            model.sweep(T)
        else:
            for _ in range(flips):
                model.wolff_step(T)

    if algorithm == "wolff":
        # Burn in until ~one volume has moved per step, then fix the number of cluster flips per step from the mean
        # cluster size of 20 further flips. The count must not depend on the current state: stopping "after N spins
        # have moved" correlates the measurement time with the cluster sizes and biases the averages towards
        # ordered, large-cluster states.
        for _ in range(n_therm):
            moved = 0
            while moved < model.N:
                moved += model.wolff_step(T)
        flips = max(1, int(round(model.N / np.mean([model.wolff_step(T) for _ in range(20)]))))
        n_therm = 0
    for _ in range(n_therm):
        step()
    e = np.empty(n_meas)
    m = np.empty(n_meas)
    for k in range(n_meas):
        for _ in range(every):
            step()
        e[k], m[k] = model.energy(), model.magnetization()
    return {"e": e, "m": m}


def parallel_tempering(factory: Callable[[int], _Lattice], temperatures: Sequence[float], n_sweeps: int = 1000,
                       *, swap_every: int = 1, n_therm: int = 200, seed: Optional[int] = None
                       ) -> Dict[str, Any]:
    """Replica exchange Monte Carlo.

    ``factory(i)`` builds the model for replica ``i``. Adjacent replicas swap
    configurations with probability ``min(1, exp((b_i - b_j)(E_i - E_j)))``.
    Returns per-temperature energy and magnetisation samples and the swap
    acceptance rate for each adjacent pair; a pair acceptance near 20-40% means
    the temperature ladder is well spaced.
    """
    T = np.asarray(temperatures, float)
    order = np.argsort(T)
    T = T[order]
    reps = [factory(i) for i in range(len(T))]
    rng = np.random.default_rng(seed)
    n = len(T)
    e = np.empty((n, n_sweeps))
    m = np.empty((n, n_sweeps))
    tried = np.zeros(max(n - 1, 1))
    accepted = np.zeros(max(n - 1, 1))
    for sweep in range(n_therm + n_sweeps):
        for r, Tr in zip(reps, T):
            r.sweep(Tr)
        if sweep % swap_every == 0:
            for k in range(sweep % 2, n - 1, 2):
                a, b = reps[k], reps[k + 1]
                dlt = (1.0 / T[k] - 1.0 / T[k + 1]) * (a.total_energy() - b.total_energy())
                if k < len(tried):
                    tried[k] += 1
                if dlt >= 0 or rng.random() < np.exp(dlt):
                    sa, sb = a.get_state(), b.get_state()
                    a.set_state(sb)
                    b.set_state(sa)
                    accepted[k] += 1
        if sweep >= n_therm:
            for k, r in enumerate(reps):
                e[k, sweep - n_therm] = r.energy()
                m[k, sweep - n_therm] = r.magnetization()
    return {"T": T, "e": e, "m": m, "swap_acceptance": accepted / np.maximum(tried, 1)}


# ---------------------------------------------------------------------------- analysis
def autocorrelation_time(x: np.ndarray, c: float = 5.0) -> float:
    """Integrated autocorrelation time with Sokal's automatic windowing."""
    x = np.asarray(x, float)
    x = x - x.mean()
    n = len(x)
    if n < 8 or not np.any(x):
        return 1.0
    f = np.fft.rfft(x, 2 * n)
    acf = np.fft.irfft(f * np.conj(f))[:n]
    acf /= acf[0]
    tau = 2 * np.cumsum(acf) - 1.0
    window = np.arange(n) < c * tau
    w = int(np.argmin(window)) if not window.all() else n - 1
    return float(max(tau[w], 1.0))


def binning_error(x: np.ndarray, levels: int = 8) -> Tuple[float, float]:
    """Mean and error of the mean from blocking; the error is the plateau value
    of the blocked standard error (the largest over the usable levels)."""
    x = np.asarray(x, float)
    errs = []
    y = x.copy()
    for _ in range(levels):
        if len(y) < 16:
            break
        errs.append(y.std(ddof=1) / np.sqrt(len(y)))
        y = 0.5 * (y[: len(y) // 2 * 2 : 2] + y[1 : len(y) // 2 * 2 : 2])
    return float(x.mean()), float(max(errs) if errs else x.std(ddof=1) / np.sqrt(len(x)))


def jackknife(func: Callable[..., float], *samples: np.ndarray, n_blocks: int = 20) -> Tuple[float, float]:
    """Jackknife estimate and error of ``func(*samples)`` (for non-linear estimators
    such as the specific heat or Binder cumulant). Samples are split into blocks."""
    arrs = [np.asarray(s, float) for s in samples]
    n = len(arrs[0])
    nb = min(n_blocks, n)
    edges = np.linspace(0, n, nb + 1).astype(int)
    est = float(func(*arrs))
    reps = []
    for b in range(nb):
        keep = np.ones(n, bool)
        keep[edges[b]:edges[b + 1]] = False
        reps.append(float(func(*[a[keep] for a in arrs])))
    reps = np.array(reps)
    err = float(np.sqrt((nb - 1) / nb * np.sum((reps - reps.mean()) ** 2)))
    return est, err


def thermodynamics(e: np.ndarray, m: np.ndarray, T: float, N: int) -> Dict[str, float]:
    """Specific heat per site, susceptibility per site and Binder cumulant from samples
    of per-site energy ``e`` and magnetisation ``m``."""
    e, m = np.asarray(e, float), np.asarray(m, float)
    return {
        "e": float(e.mean()), "m": float(m.mean()),
        "C": float(N * e.var() / T ** 2),
        "chi": float(N * (np.mean(m ** 2) - np.mean(m) ** 2) / T),
        "binder": float(1.0 - np.mean(m ** 4) / (3.0 * np.mean(m ** 2) ** 2)),
    }


def binder_crossing(T: np.ndarray, U_small: np.ndarray, U_large: np.ndarray) -> float:
    """Temperature where the Binder cumulants of two sizes cross (linear interpolation
    around the sign change of ``U_large - U_small``)."""
    T = np.asarray(T, float)
    d = np.asarray(U_large, float) - np.asarray(U_small, float)
    exact = np.where(d == 0)[0]
    if len(exact):
        return float(T[exact[0]])
    idx = np.where(np.sign(d[:-1]) * np.sign(d[1:]) < 0)[0]
    if len(idx) == 0:
        raise ValueError("no crossing in the supplied temperature range")
    i = int(idx[0])
    return float(T[i] - d[i] * (T[i + 1] - T[i]) / (d[i + 1] - d[i]))


def scaling_collapse(Ls: Sequence[int], T: np.ndarray, values: Sequence[np.ndarray], *, Tc0: float,
                     nu0: float = 1.0, ratio0: float = 0.0) -> Dict[str, float]:
    """Finite-size scaling data collapse ``O(T, L) = L^{ratio} F((T - Tc) L^{1/nu})``.

    Adjusts ``Tc``, ``nu`` and ``ratio`` (e.g. ``-beta/nu`` for the magnetisation,
    ``gamma/nu`` for the susceptibility, ``alpha/nu`` for specific heat) to minimise the
    spread of the rescaled curves. ``values[k]`` is the observable for size ``Ls[k]`` on
    the common temperature array ``T``.
    """
    T = np.asarray(T, float)
    vals = [np.asarray(v, float) for v in values]

    def cost(p: np.ndarray) -> float:
        Tc, nu, r = p
        if nu <= 0.05:
            return 1e9
        xs = [(T - Tc) * L ** (1.0 / nu) for L in Ls]
        ys = [v * L ** (-r) for v, L in zip(vals, Ls)]
        lo = max(x.min() for x in xs)
        hi = min(x.max() for x in xs)
        if hi <= lo:
            return 1e9
        grid = np.linspace(lo, hi, 60)
        curves = np.array([np.interp(grid, x, y) for x, y in zip(xs, ys)])
        scale = np.abs(curves).mean() + 1e-300
        return float(np.mean(curves.std(axis=0)) / scale)

    res = optimize.minimize(cost, [Tc0, nu0, ratio0], method="Nelder-Mead",
                            options={"xatol": 1e-5, "fatol": 1e-9, "maxiter": 4000})
    return {"Tc": float(res.x[0]), "nu": float(res.x[1]), "ratio": float(res.x[2]), "cost": float(res.fun)}


def power_law_fit(L: Sequence[float], y: Sequence[float], yerr: Optional[Sequence[float]] = None
                  ) -> Tuple[float, float, float]:
    """Fit ``y = A L^p`` by weighted least squares in log space.
    Returns ``(p, p_err, A)``; use it for ``chi_max ~ L^{gamma/nu}`` and similar."""
    lx, ly = np.log(np.asarray(L, float)), np.log(np.asarray(y, float))
    w = np.ones_like(lx) if yerr is None else (np.asarray(y, float) / np.asarray(yerr, float))
    A = np.vstack([lx, np.ones_like(lx)]).T * w[:, None]
    coef, *_ = np.linalg.lstsq(A, ly * w, rcond=None)
    dof = max(len(lx) - 2, 1)
    resid = (ly - (coef[0] * lx + coef[1])) * w
    cov = np.linalg.inv(A.T @ A) * (resid @ resid / dof)
    return float(coef[0]), float(np.sqrt(cov[0, 0])), float(np.exp(coef[1]))


# -------------------------------------------------------------------------- free energies
def zwanzig(dU: np.ndarray, beta: float) -> float:
    """Free-energy difference ``F_B - F_A = -kT ln <exp(-beta dU)>_A`` with ``dU = U_B - U_A``
    sampled in ensemble A (exponential averaging; unreliable when distributions barely overlap)."""
    x = -beta * np.asarray(dU, float)
    mx = x.max()
    return float(-(mx + np.log(np.mean(np.exp(x - mx)))) / beta)


def bennett_acceptance_ratio(dU_forward: np.ndarray, dU_reverse: np.ndarray, beta: float
                             ) -> Tuple[float, float]:
    """Bennett acceptance ratio estimate of ``F_B - F_A``.

    ``dU_forward = U_B - U_A`` evaluated on samples from A; ``dU_reverse = U_A - U_B`` on
    samples from B. Returns ``(delta_F, standard_error)``. Much more reliable than
    :func:`zwanzig` for moderate overlap.
    """
    wF, wR = beta * np.asarray(dU_forward, float), beta * np.asarray(dU_reverse, float)
    nF, nR = len(wF), len(wR)
    M = np.log(nF / nR)

    def f(x: float) -> float:
        # sum Fermi(M + wF - x) - sum Fermi(-M + wR + x) = 0
        a = 1.0 / (1.0 + np.exp(np.clip(M + wF - x, -700, 700)))
        b = 1.0 / (1.0 + np.exp(np.clip(-M + wR + x, -700, 700)))
        return a.sum() - b.sum()

    lo = min(-wR.max(), wF.min()) - 50
    hi = max(-wR.min(), wF.max()) + 50
    x = optimize.brentq(f, lo, hi, xtol=1e-12)
    # asymptotic variance (Shirts & Pande)
    fF = 1.0 / (1.0 + np.exp(np.clip(M + wF - x, -700, 700)))
    fR = 1.0 / (1.0 + np.exp(np.clip(-M + wR + x, -700, 700)))
    var = (np.mean(fF ** 2) - np.mean(fF) ** 2) / (nF * np.mean(fF) ** 2) + \
          (np.mean(fR ** 2) - np.mean(fR) ** 2) / (nR * np.mean(fR) ** 2)
    return float(x / beta), float(np.sqrt(max(var, 0.0)) / beta)


def thermodynamic_integration(lambdas: Sequence[float], dU_dlambda: Sequence[float]) -> float:
    """``Delta F = integral_0^1 <dU/dlambda> dlambda`` by Simpson's rule (trapezoid for 2 points)."""
    lam, g = np.asarray(lambdas, float), np.asarray(dU_dlambda, float)
    return float(simpson(g, x=lam) if len(lam) >= 3 else trapezoid(g, lam))


def free_energy_from_energy(T: Sequence[float], e: Sequence[float], *, entropy_inf: float) -> np.ndarray:
    """Free energy per site along a temperature scan by integrating the energy:
    ``beta f(beta) = beta0 f(beta0) + integral e d beta`` from the high-temperature end.

    ``T`` must be decreasing from a high reference temperature where ``beta0 f(beta0) ~ -s_inf``
    (``entropy_inf = ln 2`` for Ising, ``ln q`` for Potts). Returns ``f(T)`` aligned with ``T``.
    """
    T = np.asarray(T, float)
    beta = 1.0 / T
    order = np.argsort(beta)
    b, ee = beta[order], np.asarray(e, float)[order]
    bf0 = -entropy_inf + b[0] * ee[0]
    inc = np.concatenate([[0.0], np.cumsum(0.5 * (ee[1:] + ee[:-1]) * np.diff(b))])
    bf = bf0 + inc
    out = np.empty_like(bf)
    out[order] = bf / b
    return out


# ----------------------------------------------------------------------- exact 2-D Ising
def ising2d_critical_temperature(J: float = 1.0) -> float:
    """``T_c = 2J / ln(1 + sqrt 2)`` for the square-lattice Ising model."""
    return 2.0 * J / np.log(1.0 + np.sqrt(2.0))


def onsager_magnetization(T: Any, J: float = 1.0) -> np.ndarray:
    """Spontaneous magnetisation of the infinite square lattice (0 above ``T_c``)."""
    T = np.asarray(T, float)
    s = np.sinh(2.0 * J / T)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.where(T < ising2d_critical_temperature(J), (1.0 - s ** -4.0) ** 0.125, 0.0)
    return np.nan_to_num(m)


def onsager_energy(T: Any, J: float = 1.0) -> np.ndarray:
    """Internal energy per site of the infinite square lattice (Onsager)."""
    T = np.asarray(T, float)
    b = 2.0 * J / T
    k = 2.0 * np.sinh(b) / np.cosh(b) ** 2
    K = ellipk(k ** 2)
    return -J / np.tanh(b) * (1.0 + 2.0 / np.pi * (2.0 * np.tanh(b) ** 2 - 1.0) * K)


# ``simulate`` here is the lattice Monte-Carlo driver, reached as ``statsmech.simulate``;
# the top-level ``physresearch.simulate`` is the formula/ODE/PDE entry point (``physresearch.simulator``).
# They no longer clash because ``physresearch`` does not star-import the domain modules.
__all__ = [
    "IsingModel", "PottsModel", "XYModel", "HeisenbergModel", "simulate", "parallel_tempering",
    "autocorrelation_time", "binning_error", "jackknife", "thermodynamics",
    "binder_crossing", "scaling_collapse", "power_law_fit",
    "zwanzig", "bennett_acceptance_ratio", "thermodynamic_integration", "free_energy_from_energy",
    "ising2d_critical_temperature", "onsager_energy", "onsager_magnetization",
]