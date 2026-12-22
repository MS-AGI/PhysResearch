"""Particle-physics tools.

* Relativistic kinematics (c = 1, metric ``(+,-,-,-)``): four-vectors as ``(E, px, py, pz)`` arrays,
  :func:`minkowski_dot`, :func:`invariant_mass`, :func:`boost_matrix`, :func:`boost`, Mandelstam variables,
  two-body decay/scattering momenta, Compton scattering, threshold energies.
* Phase space: :func:`two_body_phase_space`, :func:`rambo` (massless n-body, uniform with exact weight),
  :func:`dalitz_boundary` and :func:`three_body_dalitz_density` for Dalitz plots.
* Cross sections: Rutherford, Klein-Nishina, ``e+e- -> mu+mu-`` (QED), Breit-Wigner and the relativistic form,
  numerical angular and phase-space integration helpers.
* Feynman-diagram helpers: Dirac gamma matrices, slashed momenta, traces, and spin-summed squared amplitudes
  built from traces (verified against closed forms for ``e+e- -> mu+mu-``).
* Wick-rotated lattice field theory: :class:`ScalarPhi4Lattice` (Euclidean ``phi^4`` in 1-4 dimensions, Metropolis)
  and :class:`U1Lattice2D` (2-D compact U(1) gauge theory with its exact plaquette expectation value).
NumPy/SciPy only. Natural units unless stated.
"""
from __future__ import annotations

from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np
from scipy import integrate, special

from .qft import gamma_matrices, slash

ALPHA = 1.0 / 137.035999084
_G = np.diag([1.0, -1.0, -1.0, -1.0])


# ------------------------------------------------------------------------------ kinematics
def minkowski_dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a[..., 0] * b[..., 0] - np.sum(a[..., 1:] * b[..., 1:], axis=-1)


def invariant_mass(*p: np.ndarray) -> np.ndarray:
    """Invariant mass of the sum of four-vectors (negative squared mass returns ``nan``)."""
    tot = sum(np.asarray(x, float) for x in p)
    m2 = minkowski_dot(tot, tot)
    return np.sqrt(np.where(m2 >= -1e-12 * np.abs(tot[..., 0]) ** 2, np.maximum(m2, 0.0), np.nan))


def boost_matrix(beta: Sequence[float]) -> np.ndarray:
    """Lorentz boost taking a frame to one moving with velocity ``beta`` (3-vector, c = 1) relative to it:
    ``p' = L p`` gives momenta as seen by the moving observer."""
    b = np.asarray(beta, float)
    b2 = float(b @ b)
    if b2 >= 1.0:
        raise ValueError("|beta| must be < 1")
    g = 1.0 / np.sqrt(1.0 - b2)
    L = np.eye(4)
    L[0, 0] = g
    L[0, 1:] = -g * b
    L[1:, 0] = -g * b
    L[1:, 1:] += (g - 1.0) * np.outer(b, b) / b2 if b2 > 0 else 0.0
    return L


def boost(p: np.ndarray, beta: Sequence[float]) -> np.ndarray:
    """Transform four-vector(s) to the frame moving with velocity ``beta``."""
    return np.asarray(p, float) @ boost_matrix(beta).T


def mandelstam(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, p4: np.ndarray) -> Tuple[float, float, float]:
    """``s, t, u`` for ``1 + 2 -> 3 + 4``; ``s + t + u = sum m_i^2``."""
    s = minkowski_dot(p1 + p2, p1 + p2)
    t = minkowski_dot(p1 - p3, p1 - p3)
    u = minkowski_dot(p1 - p4, p1 - p4)
    return float(s), float(t), float(u)


def two_body_momentum(M: float, m1: float, m2: float) -> float:
    """Momentum of either daughter in the rest frame of a parent of mass ``M`` (``M >= m1 + m2``)."""
    if M < m1 + m2:
        raise ValueError("below threshold")
    return float(np.sqrt((M ** 2 - (m1 + m2) ** 2) * (M ** 2 - (m1 - m2) ** 2)) / (2 * M))


def threshold_energy(m_beam: float, m_target: float, final_masses: Sequence[float]) -> float:
    """Minimum beam lab energy for a fixed-target reaction producing ``final_masses``."""
    M = sum(final_masses)
    return float((M ** 2 - m_beam ** 2 - m_target ** 2) / (2 * m_target))


def compton_wavelength_shift(theta: np.ndarray, m: float = 1.0) -> np.ndarray:
    """``lambda' - lambda = (1 - cos theta)/m`` (in units of hbar = c = 1)."""
    return (1.0 - np.cos(theta)) / m


# ------------------------------------------------------------------------------ phase space
def two_body_phase_space(M: float, m1: float, m2: float) -> float:
    """``Phi_2 = p* / (4 pi M)`` (integrated two-body phase space, ``int d^3p1 d^3p2 delta^4 / (2E 2E (2pi)^6)`` ``* (2 pi)^4``
    convention ``p*/(4 pi M)``)."""
    return two_body_momentum(M, m1, m2) / (4 * np.pi * M)


def rambo(n: int, E_cm: float, n_events: int = 1, seed: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Massless RAMBO (Kleiss-Stirling-Ellis): uniform ``n``-body phase space in the centre-of-mass frame.

    Returns ``(momenta, weights)`` with momenta shape ``(n_events, n, 4)`` and one constant weight (the massless
    ``n``-body volume ``(pi/2)^(n-1) E^(2n-4) / ((n-1)!(n-2)!)`` in the ``(2 pi)^{4-3n}`` convention) per event, so
    ``weights.mean() * ...`` integrates any observable by averaging it over events.
    """
    if n < 2:
        raise ValueError("n must be >= 2")
    rng = np.random.default_rng(seed)
    c = 2 * rng.random((n_events, n)) - 1
    phi = 2 * np.pi * rng.random((n_events, n))
    E = -np.log(rng.random((n_events, n)) * rng.random((n_events, n)))
    st = np.sqrt(1 - c ** 2)
    q = np.stack([E, E * st * np.cos(phi), E * st * np.sin(phi), E * c], axis=-1)
    Q = q.sum(axis=1)
    M = np.sqrt(Q[:, 0] ** 2 - np.sum(Q[:, 1:] ** 2, axis=1))
    b = -Q[:, 1:] / M[:, None]
    x = E_cm / M
    g = Q[:, 0] / M
    a = 1.0 / (1.0 + g)
    bq = np.sum(b[:, None, :] * q[:, :, 1:], axis=-1)
    p = np.empty_like(q)
    p[..., 0] = x[:, None] * (g[:, None] * q[..., 0] + bq)
    p[..., 1:] = x[:, None, None] * (q[..., 1:] + b[:, None, :] * q[..., 0:1] + (a[:, None] * bq)[..., None] * b[:, None, :])
    vol = (np.pi / 2) ** (n - 1) * E_cm ** (2 * n - 4) / (special.factorial(n - 1) * special.factorial(n - 2)) \
        / (2 * np.pi) ** (3 * n - 4)
    return p, np.full(n_events, vol)


def dalitz_boundary(M: float, m1: float, m2: float, m3: float, n: int = 400) -> Tuple[np.ndarray, np.ndarray]:
    """Boundary of the Dalitz plot in ``(m12^2, m23^2)`` for ``M -> 1 2 3`` (closed curve, ``n`` points per branch)."""
    s12 = np.linspace((m1 + m2) ** 2, (M - m3) ** 2, n)
    rs = 2 * np.sqrt(np.maximum(s12, 1e-12 * M ** 2))
    E2 = (s12 - m1 ** 2 + m2 ** 2) / rs
    E3 = (M ** 2 - s12 - m3 ** 2) / rs
    p2 = np.sqrt(np.maximum(E2 ** 2 - m2 ** 2, 0)); p3 = np.sqrt(np.maximum(E3 ** 2 - m3 ** 2, 0))
    lo = (E2 + E3) ** 2 - (p2 + p3) ** 2
    hi = (E2 + E3) ** 2 - (p2 - p3) ** 2
    return np.concatenate([s12, s12[::-1]]), np.concatenate([lo, hi[::-1]])


def three_body_dalitz_density(M: float, m1: float, m2: float, m3: float, amplitude2: Callable[[np.ndarray, np.ndarray], np.ndarray],
                              n_grid: int = 200) -> Dict[str, np.ndarray]:
    """Dalitz-plot density ``d Gamma/(dm12^2 dm23^2) = |A|^2 / ((2 pi)^3 32 M^3)`` on a grid (zero outside
    the allowed region). Returns ``{"m12sq", "m23sq", "density", "width"}`` with ``width`` the integral
    of the density (the partial width for the given ``|A|^2``)."""
    s12 = np.linspace((m1 + m2) ** 2, (M - m3) ** 2, n_grid)
    s23 = np.linspace((m2 + m3) ** 2, (M - m1) ** 2, n_grid)
    A, B = np.meshgrid(s12, s23, indexing="ij")
    rA = 2 * np.sqrt(np.maximum(A, 1e-12 * M ** 2))          # avoids 0/0 at s12 = 0 for massless pairs
    E2 = (A - m1 ** 2 + m2 ** 2) / rA
    E3 = (M ** 2 - A - m3 ** 2) / rA
    p2 = np.sqrt(np.maximum(E2 ** 2 - m2 ** 2, 0)); p3 = np.sqrt(np.maximum(E3 ** 2 - m3 ** 2, 0))
    lo, hi = (E2 + E3) ** 2 - (p2 + p3) ** 2, (E2 + E3) ** 2 - (p2 - p3) ** 2
    inside = (B >= lo) & (B <= hi)
    dens = np.where(inside, amplitude2(A, B), 0.0) / ((2 * np.pi) ** 3 * 32 * M ** 3)
    w = integrate.trapezoid(integrate.trapezoid(dens, s23, axis=1), s12)
    return {"m12sq": s12, "m23sq": s23, "density": dens, "width": float(w)}


# ------------------------------------------------------------------------------ cross sections
def rutherford(theta: np.ndarray, Z1: float, Z2: float, E: float, alpha: float = ALPHA) -> np.ndarray:
    """Non-relativistic ``d sigma / d Omega = (Z1 Z2 alpha / (4 E sin^2(theta/2)))^2`` (``E`` kinetic energy, hbar = c = 1)."""
    return (Z1 * Z2 * alpha / (4 * E * np.sin(np.asarray(theta) / 2) ** 2)) ** 2


def klein_nishina(theta: np.ndarray, k: float, alpha: float = ALPHA, m: float = 1.0) -> np.ndarray:
    """Unpolarised Compton ``d sigma/d Omega`` for photon energy ``k`` (units of ``m``, ``hbar = c = 1``)."""
    c = np.cos(theta)
    r = 1.0 / (1.0 + (k / m) * (1.0 - c))
    return 0.5 * (alpha / m) ** 2 * r ** 2 * (r + 1.0 / r - np.sin(theta) ** 2)


def klein_nishina_total(k: float, alpha: float = ALPHA, m: float = 1.0) -> float:
    """Closed form total cross section ``2 pi (alpha/m)^2 {...}``; ``k`` in the same units as ``m``."""
    x = k / m
    t1 = (1 + x) / x ** 3 * (2 * x * (1 + x) / (1 + 2 * x) - np.log1p(2 * x))
    t2 = np.log1p(2 * x) / (2 * x) - (1 + 3 * x) / (1 + 2 * x) ** 2
    return float(2 * np.pi * (alpha / m) ** 2 * (t1 + t2))


def sigma_ee_mumu(s: float, alpha: float = ALPHA) -> float:
    """``sigma(e+e- -> mu+mu-) = 4 pi alpha^2 / (3 s)`` for massless leptons."""
    return 4 * np.pi * alpha ** 2 / (3 * s)


def breit_wigner(E: np.ndarray, E0: float, gamma: float, peak: float = 1.0) -> np.ndarray:
    """Non-relativistic Breit-Wigner line ``peak * (gamma/2)^2 / ((E-E0)^2 + (gamma/2)^2)``."""
    return peak * (gamma / 2) ** 2 / ((np.asarray(E) - E0) ** 2 + (gamma / 2) ** 2)


def relativistic_breit_wigner(s: np.ndarray, M: float, gamma: float) -> np.ndarray:
    """``|1/(s - M^2 + i M Gamma)|^2`` (constant-width relativistic propagator squared)."""
    return 1.0 / ((np.asarray(s) - M ** 2) ** 2 + (M * gamma) ** 2)


# ------------------------------------------------------------------------------ Dirac traces
# ``gamma_matrices`` / ``slash`` are defined once, in ``qft`` (which also supports the
# Weyl and Majorana representations); re-exported here so ``particle.gamma_matrices``
# and ``particle.slash`` keep working.  Defaults reproduce the Dirac-representation
# behaviour this module always had.
_GAM = gamma_matrices()


def dirac_trace(*mats: np.ndarray) -> complex:
    M = np.eye(4, dtype=complex)
    for m in mats:
        M = M @ m
    return complex(np.trace(M))


def ee_to_mumu_spin_summed(p1: np.ndarray, p2: np.ndarray, k1: np.ndarray, k2: np.ndarray, e: float,
                           m_e: float = 0.0, m_mu: float = 0.0) -> float:
    """Spin-summed ``sum |M|^2`` for ``e-(p1) e+(p2) -> mu-(k1) mu+(k2)`` via photon exchange, from traces:
    ``(e^4 / s^2) L^{mu nu} H_{mu nu}`` with ``L = Tr[(p2- m) gamma^mu (p1+ m) gamma^nu]`` and the muon
    analogue. Massless result: ``8 e^4 (t^2 + u^2)/s^2`` -> ``e^4 (1 + cos^2 theta) * 4``-type closed form."""
    s = minkowski_dot(p1 + p2, p1 + p2)
    I = np.eye(4)
    Le = np.empty((4, 4), complex); Hm = np.empty((4, 4), complex)
    for mu in range(4):
        for nu in range(4):
            Le[mu, nu] = dirac_trace(slash(p2) - m_e * I, _GAM[mu], slash(p1) + m_e * I, _GAM[nu])
            Hm[mu, nu] = dirac_trace(slash(k1) + m_mu * I, _GAM[mu], slash(k2) - m_mu * I, _GAM[nu])
    contraction = sum(_G[mu, mu] * _G[nu, nu] * Le[mu, nu] * Hm[mu, nu] for mu in range(4) for nu in range(4))
    return float((e ** 4 / s ** 2 * contraction).real)


# ------------------------------------------------------------------------------ lattice QFT
class ScalarPhi4Lattice:
    """Euclidean ``S = sum_x [ 1/2 sum_mu (phi_{x+mu} - phi_x)^2 + 1/2 m^2 phi^2 + lambda/4! phi^4 ]`` on a periodic
    ``L^d`` lattice (lattice spacing 1). Metropolis with a checkerboard update; ``lam = 0`` is the free field with
    the exact momentum-space propagator available from :meth:`free_propagator_zero` for validation."""

    def __init__(self, L: int, dim: int = 2, m2: float = 1.0, lam: float = 0.0, seed: Optional[int] = None) -> None:
        if L % 2:
            raise ValueError("L must be even")
        self.L, self.dim, self.m2, self.lam = int(L), int(dim), float(m2), float(lam)
        self.shape = (self.L,) * self.dim
        self.rng = np.random.default_rng(seed)
        self.phi = self.rng.normal(scale=0.5, size=self.shape)
        idx = np.indices(self.shape).sum(axis=0)
        self._masks = [(idx % 2) == p for p in (0, 1)]
        self.delta = 1.5

    def _nbr(self) -> np.ndarray:
        out = np.zeros(self.shape)
        for ax in range(self.dim):
            out += np.roll(self.phi, 1, axis=ax) + np.roll(self.phi, -1, axis=ax)
        return out

    def sweep(self) -> float:
        acc = 0.0
        for mask in self._masks:
            nb = self._nbr()
            old = self.phi
            new = old + self.rng.uniform(-self.delta, self.delta, size=self.shape)
            S = lambda f: (self.dim * f ** 2 - f * nb) + 0.5 * self.m2 * f ** 2 + self.lam / 24.0 * f ** 4
            dS = S(new) - S(old)
            ok = mask & ((dS <= 0) | (self.rng.random(self.shape) < np.exp(-np.clip(dS, 0, 700))))
            self.phi = np.where(ok, new, old)
            acc += ok.sum() / mask.sum() / 2
        self.delta = float(np.clip(self.delta * np.exp(acc - 0.4), 0.1, 6.0))
        return acc

    def run(self, n_therm: int = 500, n_meas: int = 2000, every: int = 2) -> Dict[str, np.ndarray]:
        for _ in range(n_therm):
            self.sweep()
        phi2, mag, corr = [], [], []
        for _ in range(n_meas):
            for _ in range(every):
                self.sweep()
            phi2.append(np.mean(self.phi ** 2)); mag.append(abs(self.phi.mean()))
            f = np.fft.fftn(self.phi)
            c = np.fft.ifftn(np.abs(f) ** 2).real / self.phi.size
            corr.append(c[tuple([slice(None)] + [0] * (self.dim - 1))])
        return {"phi2": np.array(phi2), "abs_mean": np.array(mag), "corr": np.array(corr)}

    def free_propagator_zero(self) -> float:
        """Exact ``<phi^2>`` of the free field: ``(1/V) sum_k 1/(m^2 + khat^2)``."""
        k = [2 * np.pi * np.fft.fftfreq(self.L) for _ in range(self.dim)]
        grids = np.meshgrid(*k, indexing="ij")
        khat2 = sum(4 * np.sin(g / 2) ** 2 for g in grids)
        return float(np.mean(1.0 / (self.m2 + khat2)))


class U1Lattice2D:
    """2-D compact U(1) lattice gauge theory ``S = -beta sum_P cos(theta_P)`` on an ``L x L`` periodic lattice.

    The average plaquette is exactly ``I_1(beta)/I_0(beta)`` (infinite volume; exact on the torus up to
    exponentially small corrections), a stringent test of the update. Metropolis on link angles."""

    def __init__(self, L: int, beta: float, seed: Optional[int] = None) -> None:
        self.L, self.beta = int(L), float(beta)
        self.rng = np.random.default_rng(seed)
        self.theta = self.rng.uniform(-np.pi, np.pi, size=(2, L, L))     # theta[mu, x, y]
        self.delta = 1.0

    def plaquette_angles(self) -> np.ndarray:
        t = self.theta
        return t[0] + np.roll(t[1], -1, axis=0) - np.roll(t[0], -1, axis=1) - t[1]

    def average_plaquette(self) -> float:
        return float(np.mean(np.cos(self.plaquette_angles())))

    def sweep(self) -> float:
        L, t, acc = self.L, self.theta, 0
        for mu in (0, 1):
            for parity in (0, 1):
                xs, ys = np.indices((L, L))
                mask = ((xs + ys) % 2) == parity
                new = t[mu] + self.rng.uniform(-self.delta, self.delta, size=(L, L))
                old_t = t[mu].copy()
                dS = self._local_dS(mu, new - old_t)
                ok = mask & ((dS <= 0) | (self.rng.random((L, L)) < np.exp(-np.clip(dS, 0, 700))))
                t[mu] = np.where(ok, new, old_t)
                acc += ok.sum() / mask.sum() / 4
        self.delta = float(np.clip(self.delta * np.exp(acc - 0.4), 0.05, np.pi))
        return acc

    def _local_dS(self, mu: int, d: np.ndarray) -> np.ndarray:
        """Change in ``S`` if every link ``theta[mu]`` were shifted by ``d`` (used only where it is accepted).
        Plaquette ``P(x,y) = t0(x,y) + t1(x+1,y) - t0(x,y+1) - t1(x,y)``: link ``t0(x,y)`` enters ``P(x,y)`` with + and
        ``P(x,y-1)`` with -; link ``t1(x,y)`` enters ``P(x,y)`` with - and ``P(x-1,y)`` with +."""
        P = self.plaquette_angles()
        if mu == 0:
            Pa, Pb, sa, sb = P, np.roll(P, 1, axis=1), +1, -1
        else:
            Pa, Pb, sa, sb = P, np.roll(P, 1, axis=0), -1, +1
        return -self.beta * (np.cos(Pa + sa * d) - np.cos(Pa) + np.cos(Pb + sb * d) - np.cos(Pb))

    def run(self, n_therm: int = 300, n_meas: int = 1000) -> np.ndarray:
        for _ in range(n_therm):
            self.sweep()
        out = np.empty(n_meas)
        for k in range(n_meas):
            self.sweep()
            out[k] = self.average_plaquette()
        return out

__all__ = [
    "ALPHA", "minkowski_dot", "invariant_mass", "boost_matrix", "boost", "mandelstam", "two_body_momentum",
    "threshold_energy", "compton_wavelength_shift", "two_body_phase_space", "rambo", "dalitz_boundary",
    "three_body_dalitz_density", "rutherford", "klein_nishina", "klein_nishina_total", "sigma_ee_mumu",
    "breit_wigner", "relativistic_breit_wigner", "gamma_matrices", "slash", "dirac_trace",
    "ee_to_mumu_spin_summed", "ScalarPhi4Lattice", "U1Lattice2D",
]