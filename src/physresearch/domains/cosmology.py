"""Cosmology and astrophysics.

* :class:`FRW`: Friedmann background (matter, radiation, curvature, dark energy with ``w0, wa``): ``H(z)``,
  distances, age, linear growth factor and rate (ODE).
* :func:`free_streaming_hierarchy`: the collisionless Boltzmann (Legendre multipole) hierarchy for a
  massless species in Fourier space; the exact solution is ``Theta_l = j_l(k tau)``.
* Stellar structure: :func:`lane_emden` (polytropes), :func:`polytrope_mass_radius`, and a relativistic
  :func:`tov_solve` (Tolman-Oppenheimer-Volkoff) for polytropic or tabulated equations of state.
* Geodesics: :class:`Geodesics` integrates null and timelike geodesics of any metric given as a function
  (Hamiltonian form, finite-difference gradients); :func:`schwarzschild_metric`, :func:`kerr_metric` provide
  Boyer-Lindquist metrics, plus closed forms (:func:`schwarzschild_isco`, :func:`kerr_isco`,
  :func:`light_deflection_weak`, :func:`perihelion_shift`).
NumPy/SciPy only. ``G = c = 1`` for stars and geodesics; ``c`` in km/s for the FRW distances.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np
from scipy import integrate, special

C_KMS = 299792.458


# --------------------------------------------------------------------------------- FRW
@dataclass
class FRW:
    """Friedmann-Lemaitre-Robertson-Walker background.

    ``E(z)^2 = Om (1+z)^3 + Or (1+z)^4 + Ok (1+z)^2 + Ode (1+z)^{3(1+w0+wa)} exp(-3 wa z/(1+z))``.
    ``Ok`` is fixed by ``1 - Om - Or - Ode`` when ``flat=False``; with ``flat=True`` dark energy fills the rest.
    ``H0`` in km/s/Mpc; distances in Mpc.
    """

    H0: float = 70.0
    Om: float = 0.3
    Or: float = 0.0
    Ode: Optional[float] = None
    w0: float = -1.0
    wa: float = 0.0
    flat: bool = True

    def __post_init__(self) -> None:
        if self.flat or self.Ode is None:
            self.Ode = 1.0 - self.Om - self.Or
        self.Ok = 1.0 - self.Om - self.Or - self.Ode

    def E(self, z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, float)
        a = 1.0 + z
        de = self.Ode * a ** (3 * (1 + self.w0 + self.wa)) * np.exp(-3 * self.wa * z / a)
        return np.sqrt(self.Om * a ** 3 + self.Or * a ** 4 + self.Ok * a ** 2 + de)

    def H(self, z: np.ndarray) -> np.ndarray:
        return self.H0 * self.E(z)

    def comoving_distance(self, z: float) -> float:
        return float(C_KMS / self.H0 * integrate.quad(lambda x: 1.0 / self.E(x), 0.0, z, epsabs=1e-12, epsrel=1e-12)[0])

    def transverse_comoving_distance(self, z: float) -> float:
        dc = self.comoving_distance(z)
        dh = C_KMS / self.H0
        if abs(self.Ok) < 1e-12:
            return dc
        s = np.sqrt(abs(self.Ok))
        return float(dh / s * (np.sinh(s * dc / dh) if self.Ok > 0 else np.sin(s * dc / dh)))

    def luminosity_distance(self, z: float) -> float:
        return (1 + z) * self.transverse_comoving_distance(z)

    def angular_diameter_distance(self, z: float) -> float:
        return self.transverse_comoving_distance(z) / (1 + z)

    def age(self, z: float = 0.0) -> float:
        """Age in Gyr at redshift ``z``."""
        t = integrate.quad(lambda x: 1.0 / ((1 + x) * self.E(x)), z, np.inf, epsabs=1e-12, epsrel=1e-12)[0]
        return float(t * 977.792221673 / self.H0)

    def lookback_time(self, z: float) -> float:
        return self.age(0.0) - self.age(z)

    def Omega_m(self, z: np.ndarray) -> np.ndarray:
        return self.Om * (1 + np.asarray(z, float)) ** 3 / self.E(z) ** 2

    def growth(self, z_eval: Sequence[float], z_start: float = 1000.0) -> Dict[str, np.ndarray]:
        """Linear growth factor ``D`` (normalised to 1 at ``z = 0``) and rate ``f = dlnD/dlna`` from
        ``D'' + (2 + dlnH/dlna) D' = 1.5 Om(a) D`` in ``ln a`` (valid for smooth dark energy)."""
        def dlnH(a: float) -> float:
            h = 1e-5
            return (np.log(self.E(1 / (a * np.exp(h)) - 1)) - np.log(self.E(1 / (a * np.exp(-h)) - 1))) / (2 * h)

        def rhs(x: float, y: np.ndarray) -> np.ndarray:
            a = np.exp(x)
            z = 1 / a - 1
            return [y[1], -(2 + dlnH(a)) * y[1] + 1.5 * float(self.Omega_m(z)) * y[0]]

        a0 = 1 / (1 + z_start)
        sol = integrate.solve_ivp(rhs, [np.log(a0), 0.0], [a0, a0], dense_output=True, rtol=1e-10, atol=1e-14)
        D1 = sol.sol(0.0)[0]
        xs = np.log(1 / (1 + np.asarray(z_eval, float)))
        y = sol.sol(xs)
        return {"D": y[0] / D1, "f": y[1] / y[0]}


# ------------------------------------------------------------------------------ Boltzmann hierarchy
def free_streaming_hierarchy(k: float, taus: Sequence[float], l_max: int = 60) -> np.ndarray:
    """Legendre multipoles of a collisionless massless species with ``Theta_0(0) = 1`` and the rest zero:
    ``d Theta_l / d tau = k/(2l+1) [ l Theta_{l-1} - (l+1) Theta_{l+1} ]``. Returns ``(n_tau, l_max + 1)``.
    Truncated with the standard closure ``Theta_{lmax+1} = (2 l+1)/(k tau) Theta_l - Theta_{l-1}``."""
    taus = np.asarray(taus, float)

    def rhs(tau: float, th: np.ndarray) -> np.ndarray:
        d = np.empty_like(th)
        for l in range(l_max + 1):
            lo = th[l - 1] if l > 0 else 0.0
            if l < l_max:
                hi = th[l + 1]
            else:
                hi = (2 * l + 1) / (k * tau) * th[l] - th[l - 1] if tau > 0 else 0.0
            d[l] = k / (2 * l + 1) * (l * lo - (l + 1) * hi)
        return d

    y0 = np.zeros(l_max + 1)
    y0[0] = 1.0
    sol = integrate.solve_ivp(rhs, [0.0, taus[-1]], y0, t_eval=taus, method="DOP853", rtol=1e-11, atol=1e-13)
    return sol.y.T


# ------------------------------------------------------------------------------ stars
def lane_emden(n: float, xi_max: float = 50.0, h: float = 1e-4) -> Dict[str, float]:
    """Solve ``theta'' + 2 theta'/xi + theta^n = 0`` from the centre to the first zero ``xi_1``.

    Returns ``xi1``, ``mass_factor = -xi1^2 theta'(xi1)`` and the central-to-mean density ratio
    ``rho_c / rho_mean = xi1^3 / (3 mass_factor)`` (all dimensionless)."""
    def rhs(x: float, y: np.ndarray) -> list:
        th = max(y[0], 0.0)
        return [y[1], -2 * y[1] / x - th ** n]

    x0 = h
    y0 = [1 - x0 ** 2 / 6 + n * x0 ** 4 / 120, -x0 / 3 + n * x0 ** 3 / 30]
    ev = lambda x, y: y[0]
    ev.terminal, ev.direction = True, -1
    sol = integrate.solve_ivp(rhs, [x0, xi_max], y0, events=ev, rtol=1e-12, atol=1e-14, method="DOP853")
    if sol.t_events[0].size == 0:
        return {"xi1": np.inf, "mass_factor": np.nan, "density_ratio": np.nan}
    xi1 = float(sol.t_events[0][0])
    dth = float(sol.y_events[0][0][1])
    mf = -xi1 ** 2 * dth
    return {"xi1": xi1, "mass_factor": float(mf), "density_ratio": float(xi1 ** 3 / (3 * mf))}


def polytrope_mass_radius(n: float, K: float, rho_c: float, G: float = 1.0) -> Tuple[float, float]:
    """Newtonian polytrope ``P = K rho^{1+1/n}``: radius and mass from Lane-Emden scaling."""
    le = lane_emden(n)
    a = np.sqrt((n + 1) * K * rho_c ** (1.0 / n - 1) / (4 * np.pi * G))
    R = a * le["xi1"]
    M = 4 * np.pi * a ** 3 * rho_c * le["mass_factor"]
    return float(R), float(M)


def tov_solve(eos_p_of_rho: Callable[[float], float], eos_rho_of_p: Callable[[float], float], rho_c: float,
              dr: float = 1e-3, p_min_frac: float = 1e-12) -> Dict[str, float]:
    """Tolman-Oppenheimer-Volkoff structure of a static star (``G = c = 1``).

    ``eos_*`` give pressure as a function of *total energy density* and its inverse. Integrates outwards until
    the pressure falls below ``p_min_frac * P_c``. Returns ``R``, ``M`` (gravitational mass), and the
    compactness ``M/R``. The energy density ``rho`` in the TOV equations is the total energy density."""
    pc = eos_p_of_rho(rho_c)

    def rhs(r: float, y: np.ndarray) -> list:
        m, p = y
        p = max(p, 0.0)
        rho = eos_rho_of_p(p)
        dp = -(rho + p) * (m + 4 * np.pi * r ** 3 * p) / (r * (r - 2 * m))
        return [4 * np.pi * r ** 2 * rho, dp]

    ev = lambda r, y: y[1] - p_min_frac * pc
    ev.terminal, ev.direction = True, -1
    r0 = dr
    y0 = [4.0 / 3.0 * np.pi * r0 ** 3 * rho_c, pc]
    sol = integrate.solve_ivp(rhs, [r0, 1e6], y0, events=ev, rtol=1e-10, atol=1e-16, method="DOP853")
    R = float(sol.t_events[0][0]) if sol.t_events[0].size else float(sol.t[-1])
    M = float(sol.y_events[0][0][0]) if sol.t_events[0].size else float(sol.y[0, -1])
    return {"R": R, "M": M, "compactness": M / R}


# ------------------------------------------------------------------------------ geodesics
def schwarzschild_metric(M: float = 1.0) -> Callable[[np.ndarray], np.ndarray]:
    """Lower-index metric in ``(t, r, theta, phi)`` as a function of points (N, 4) or one point (4,)."""
    def g(x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(x)
        r, th = x[:, 1], x[:, 2]
        f = 1 - 2 * M / r
        out = np.zeros((len(x), 4, 4))
        out[:, 0, 0] = -f; out[:, 1, 1] = 1 / f; out[:, 2, 2] = r ** 2; out[:, 3, 3] = r ** 2 * np.sin(th) ** 2
        return out
    return g


def kerr_metric(M: float = 1.0, a: float = 0.0) -> Callable[[np.ndarray], np.ndarray]:
    """Kerr metric in Boyer-Lindquist ``(t, r, theta, phi)``."""
    def g(x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(x)
        r, th = x[:, 1], x[:, 2]
        s, c = np.sin(th), np.cos(th)
        Sig = r ** 2 + a ** 2 * c ** 2
        Del = r ** 2 - 2 * M * r + a ** 2
        out = np.zeros((len(x), 4, 4))
        out[:, 0, 0] = -(1 - 2 * M * r / Sig)
        out[:, 0, 3] = out[:, 3, 0] = -2 * M * a * r * s ** 2 / Sig
        out[:, 1, 1] = Sig / Del
        out[:, 2, 2] = Sig
        out[:, 3, 3] = (r ** 2 + a ** 2 + 2 * M * a ** 2 * r * s ** 2 / Sig) * s ** 2
        return out
    return g


class Geodesics:
    """Geodesics of a metric in Hamiltonian form ``H = 1/2 g^{mu nu}(x) p_mu p_nu`` (``H = -1/2`` timelike unit mass,
    ``0`` null). The state is ``(x^mu, p_mu)``; ``dx/dlambda = g^{-1} p``, ``dp_mu/dlambda = -1/2 d_mu g^{ab} p_a p_b``
    with the gradient of the inverse metric from 4th-order central differences of ``metric_fn``.
    Conserved momenta along Killing directions (``p_t = -E``, ``p_phi = L``) appear in the diagnostics.
    """

    def __init__(self, metric_fn: Callable[[np.ndarray], np.ndarray], step: float = 1e-4) -> None:
        self.metric, self.h = metric_fn, step

    def _ginv(self, x: np.ndarray) -> np.ndarray:
        return np.linalg.inv(self.metric(np.asarray(x, float))[0])

    def _dginv(self, x: np.ndarray) -> np.ndarray:
        d = np.zeros((4, 4, 4))
        for mu in range(4):
            e = np.zeros(4); e[mu] = self.h
            d[mu] = (-self._ginv(x + 2 * e) + 8 * self._ginv(x + e) - 8 * self._ginv(x - e) + self._ginv(x - 2 * e)) / (12 * self.h)
        return d

    def hamiltonian(self, x: np.ndarray, p: np.ndarray) -> float:
        return float(0.5 * p @ self._ginv(x) @ p)

    def rhs(self, lam: float, y: np.ndarray) -> np.ndarray:
        x, p = y[:4], y[4:]
        gi = self._ginv(x)
        dgi = self._dginv(x)
        return np.concatenate([gi @ p, -0.5 * np.einsum("mab,a,b->m", dgi, p, p)])

    def momentum_from_velocity(self, x: np.ndarray, v_spatial: np.ndarray, null: bool = True) -> np.ndarray:
        """Covariant momentum ``p_mu`` for a given spatial coordinate velocity direction ``dx^i/dlambda``,
        solving the normalisation ``g_{mu nu} u^mu u^nu = 0`` (null) or ``-1`` (timelike) for ``u^t``."""
        g = self.metric(np.asarray(x, float))[0]
        u = np.zeros(4); u[1:] = v_spatial
        a = g[0, 0]; b = 2 * sum(g[0, i] * u[i] for i in (1, 2, 3))
        c = sum(g[i, j] * u[i] * u[j] for i in (1, 2, 3) for j in (1, 2, 3)) + (0.0 if null else 1.0)
        disc = np.sqrt(b * b - 4 * a * c)
        ut = max((-b + disc) / (2 * a), (-b - disc) / (2 * a))
        u[0] = ut
        return g @ u

    def integrate(self, x0: Sequence[float], p0: Sequence[float], lam_max: float, n_out: int = 2000,
                  rtol: float = 1e-11, atol: float = 1e-13, events: Optional[Sequence[Callable]] = None
                  ) -> Dict[str, np.ndarray]:
        y0 = np.concatenate([np.asarray(x0, float), np.asarray(p0, float)])
        lam = np.linspace(0, lam_max, n_out)
        sol = integrate.solve_ivp(self.rhs, [0, lam_max], y0, t_eval=lam, method="DOP853", rtol=rtol, atol=atol,
                                  events=events)
        x, p = sol.y[:4].T, sol.y[4:].T
        H = np.array([self.hamiltonian(xi, pi) for xi, pi in zip(x, p)])
        return {"lambda": sol.t, "x": x, "p": p, "H": H, "E": -p[:, 0], "L": p[:, 3], "solution": sol}


# ------------------------------------------------------------------------------ closed forms
def schwarzschild_photon_sphere(M: float = 1.0) -> float:
    return 3.0 * M


def schwarzschild_isco(M: float = 1.0) -> float:
    return 6.0 * M


def kerr_isco(a: float, M: float = 1.0, prograde: bool = True) -> float:
    """ISCO radius of a Kerr black hole (Bardeen-Press-Teukolsky), ``|a| < M``."""
    chi = a / M
    z1 = 1 + (1 - chi ** 2) ** (1 / 3) * ((1 + chi) ** (1 / 3) + (1 - chi) ** (1 / 3))
    z2 = np.sqrt(3 * chi ** 2 + z1 ** 2)
    sgn = 1.0 if prograde else -1.0
    return float(M * (3 + z2 - sgn * np.sqrt((3 - z1) * (3 + z1 + 2 * z2))))


def light_deflection_weak(b: float, M: float = 1.0) -> float:
    """Leading-order deflection ``4 M / b`` of light passing at impact parameter ``b >> M``."""
    return 4.0 * M / b


def perihelion_shift(a: float, e: float, M: float = 1.0) -> float:
    """Per-orbit perihelion advance ``6 pi M / (a (1 - e^2))`` (weak field)."""
    return 6.0 * np.pi * M / (a * (1 - e ** 2))

__all__ = [
    "C_KMS", "FRW", "free_streaming_hierarchy", "lane_emden", "polytrope_mass_radius", "tov_solve",
    "Geodesics", "schwarzschild_metric", "kerr_metric", "schwarzschild_isco", "kerr_isco",
    "light_deflection_weak", "perihelion_shift", "schwarzschild_photon_sphere",
]