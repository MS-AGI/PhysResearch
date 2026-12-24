"""N-body and particle methods.

* Symplectic integrators for separable ``H = T(p) + V(q)``: :func:`velocity_verlet`,
  :func:`yoshida4`, :func:`forest_ruth`, :func:`integrate` (generic driver with recording).
* Gravity: :func:`gravity_accel`, :func:`gravity_energy`, :func:`kepler_orbit` (exact two-body
  solution via Kepler's equation) and :func:`circular_restricted_3body` helpers for celestial mechanics.
* Molecular dynamics: Lennard-Jones fluid in a periodic box (minimum image, cell-list free O(N^2)
  vectorised forces), Langevin/Andersen-style temperature control, radial distribution function.
* Particle-in-cell: 1-D periodic electrostatic PIC (:class:`PIC1D`) with cloud-in-cell weighting
  and an FFT Poisson solve, for plasma oscillations, two-stream and Landau-damping studies.
NumPy/SciPy only. Units are whatever the force law uses (G = 1, epsilon = sigma = 1, ...).
"""
from __future__ import annotations

from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import brentq

Accel = Callable[[np.ndarray], np.ndarray]


# --------------------------------------------------------------------- integrators
def velocity_verlet(q: np.ndarray, p: np.ndarray, accel: Accel, dt: float, mass: float | np.ndarray = 1.0
                    ) -> Tuple[np.ndarray, np.ndarray]:
    """One kick-drift-kick step (2nd order, time reversible, symplectic). ``accel(q)`` is force/mass."""
    p = p + 0.5 * dt * accel(q)
    q = q + dt * p
    p = p + 0.5 * dt * accel(q)
    return q, p


def _composition(q, p, accel, dt, coeffs):
    for c in coeffs:
        q, p = velocity_verlet(q, p, accel, c * dt)
    return q, p


_W1 = 1.0 / (2.0 - 2.0 ** (1.0 / 3.0))
_YOSHIDA = (_W1, 1.0 - 2.0 * _W1, _W1)
_THETA = 1.0 / (2.0 - 2.0 ** (1.0 / 3.0))


def yoshida4(q, p, accel: Accel, dt: float):
    """4th-order Yoshida triple-jump composition of velocity Verlet."""
    return _composition(q, p, accel, dt, _YOSHIDA)


def forest_ruth(q, p, accel: Accel, dt: float):
    """4th-order Forest-Ruth (position-first) symplectic scheme."""
    th = _THETA
    q = q + 0.5 * th * dt * p
    p = p + th * dt * accel(q)
    q = q + 0.5 * (1 - th) * dt * p
    p = p + (1 - 2 * th) * dt * accel(q)
    q = q + 0.5 * (1 - th) * dt * p
    p = p + th * dt * accel(q)
    q = q + 0.5 * th * dt * p
    return q, p


_SCHEMES = {"verlet": velocity_verlet, "yoshida4": yoshida4, "forest_ruth": forest_ruth}


def integrate(q0, p0, accel: Accel, dt: float, n_steps: int, scheme: str = "verlet", record_every: int = 1
              ) -> Dict[str, np.ndarray]:
    """Run a symplectic scheme; returns ``{"t", "q", "p"}`` sampled every ``record_every`` steps."""
    step = _SCHEMES[scheme]
    q, p = np.array(q0, float), np.array(p0, float)
    ts, qs, ps = [0.0], [q.copy()], [p.copy()]
    for k in range(1, n_steps + 1):
        q, p = step(q, p, accel, dt)
        if k % record_every == 0:
            ts.append(k * dt); qs.append(q.copy()); ps.append(p.copy())
    return {"t": np.array(ts), "q": np.array(qs), "p": np.array(ps)}


# ------------------------------------------------------------------------- gravity
def gravity_accel(masses: np.ndarray, G: float = 1.0, softening: float = 0.0) -> Accel:
    """Acceleration function for point masses: ``a_i = G sum_j m_j (r_j - r_i)/(|r|^2+eps^2)^{3/2}``."""
    m = np.asarray(masses, float)

    def acc(q: np.ndarray) -> np.ndarray:
        d = q[None, :, :] - q[:, None, :]
        r2 = np.sum(d ** 2, axis=-1) + softening ** 2
        np.fill_diagonal(r2, 1.0)
        w = G * m[None, :] / r2 ** 1.5
        np.fill_diagonal(w, 0.0)
        return np.einsum("ij,ijk->ik", w, d)
    return acc


def gravity_energy(q: np.ndarray, v: np.ndarray, masses: np.ndarray, G: float = 1.0, softening: float = 0.0
                   ) -> float:
    """Total (kinetic + potential) energy; ``v`` is velocity (momentum / mass)."""
    m = np.asarray(masses, float)
    ke = 0.5 * np.sum(m[:, None] * v ** 2)
    d = np.linalg.norm(q[:, None, :] - q[None, :, :], axis=-1)
    iu = np.triu_indices(len(m), 1)
    pe = -G * np.sum((m[:, None] * m[None, :])[iu] / np.sqrt(d[iu] ** 2 + softening ** 2))
    return float(ke + pe)


def kepler_orbit(t: np.ndarray, a: float, e: float, mu: float = 1.0, M0: float = 0.0, omega: float = 0.0
                 ) -> Tuple[np.ndarray, np.ndarray]:
    """Exact bound two-body orbit (relative coordinate) in the plane: ``(r, v)`` arrays of shape (n, 2).

    Solves Kepler's equation ``E - e sin E = M`` for each time; perihelion on the +x axis rotated by ``omega``."""
    if not 0 <= e < 1:
        raise ValueError("bound orbit requires 0 <= e < 1")
    t = np.asarray(t, float)
    n = np.sqrt(mu / a ** 3)
    M = np.mod(M0 + n * t, 2 * np.pi)
    E = np.array([brentq(lambda x: x - e * np.sin(x) - m, 0.0, 2 * np.pi, xtol=1e-14) for m in M])
    x, y = a * (np.cos(E) - e), a * np.sqrt(1 - e ** 2) * np.sin(E)
    fac = n * a / (1 - e * np.cos(E))
    vx, vy = -fac * np.sin(E), fac * np.sqrt(1 - e ** 2) * np.cos(E)
    c, s = np.cos(omega), np.sin(omega)
    R = np.array([[c, -s], [s, c]])
    return np.stack([x, y], 1) @ R.T, np.stack([vx, vy], 1) @ R.T


def circular_restricted_3body_accel(mu: float) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """Rotating-frame acceleration of a test particle (planar CR3BP, unit separation and angular rate).

    Primaries at ``(-mu, 0)`` (mass 1-mu) and ``(1-mu, 0)`` (mass mu). Returns ``f(q, v)`` (2-D arrays)
    including Coriolis terms; use with a non-symplectic integrator such as ``scipy.integrate.solve_ivp``.
    The Jacobi constant ``C = 2 Omega - v^2`` is the conserved check."""
    def f(q: np.ndarray, v: np.ndarray) -> np.ndarray:
        x, y = q[..., 0], q[..., 1]
        r1 = np.sqrt((x + mu) ** 2 + y ** 2)
        r2 = np.sqrt((x - 1 + mu) ** 2 + y ** 2)
        ax = x + 2 * v[..., 1] - (1 - mu) * (x + mu) / r1 ** 3 - mu * (x - 1 + mu) / r2 ** 3
        ay = y - 2 * v[..., 0] - (1 - mu) * y / r1 ** 3 - mu * y / r2 ** 3
        return np.stack([ax, ay], axis=-1)
    return f


def lagrange_points(mu: float) -> np.ndarray:
    """The five Lagrange points ``L1..L5`` of the planar CR3BP, shape (5, 2)."""
    dOmega = lambda x: x - (1 - mu) * (x + mu) / abs(x + mu) ** 3 - mu * (x - 1 + mu) / abs(x - 1 + mu) ** 3
    eps = 1e-9
    L1 = brentq(dOmega, -mu + 1e-6 if False else 1 - mu - 1 + eps + 1e-3 if False else -mu + eps + 1e-3, 1 - mu - 1e-6) \
        if False else brentq(dOmega, -mu + 1e-3, 1 - mu - 1e-3)
    L2 = brentq(dOmega, 1 - mu + 1e-6, 2.0)
    L3 = brentq(dOmega, -2.0, -mu - 1e-6)
    s3 = np.sqrt(3) / 2
    return np.array([[L1, 0], [L2, 0], [L3, 0], [0.5 - mu, s3], [0.5 - mu, -s3]])


# ----------------------------------------------------------------- molecular dynamics
class LennardJonesMD:
    """Lennard-Jones fluid ``U = 4 eps [(sigma/r)^12 - (sigma/r)^6]`` in a periodic cubic (or square) box.

    Units: epsilon = sigma = mass = k_B = 1. Truncated at ``rc`` and shifted so ``U(rc) = 0``
    (energy is continuous; a tail correction is available through :meth:`tail_pressure_correction`).
    """

    def __init__(self, n_particles: int, density: float, temperature: float = 1.0, dim: int = 3,
                 rc: float = 2.5, seed: Optional[int] = None) -> None:
        self.N, self.dim, self.rc = int(n_particles), dim, rc
        self.L = (self.N / density) ** (1.0 / dim)
        self.rng = np.random.default_rng(seed)
        m = int(np.ceil(self.N ** (1.0 / dim)))
        grid = np.stack(np.meshgrid(*[np.arange(m)] * dim, indexing="ij"), -1).reshape(-1, dim)[: self.N]
        self.q = (grid + 0.5) * (self.L / m)
        self.v = self.rng.normal(size=(self.N, dim))
        self.v -= self.v.mean(axis=0)
        self.v *= np.sqrt(temperature * dim * (self.N - 1) / np.sum(self.v ** 2))   # d (N-1) dof: zero net momentum
        self._shift = 4.0 * (rc ** -12 - rc ** -6)
        self.forces()

    def forces(self) -> np.ndarray:
        d = self.q[:, None, :] - self.q[None, :, :]
        d -= self.L * np.round(d / self.L)
        r2 = np.sum(d ** 2, axis=-1)
        np.fill_diagonal(r2, 1.0)
        mask = r2 < self.rc ** 2
        np.fill_diagonal(mask, False)
        inv2 = np.where(mask, 1.0 / r2, 0.0)
        inv6 = inv2 ** 3
        self._pe = float(0.5 * np.sum(np.where(mask, 4 * (inv6 ** 2 - inv6) - self._shift, 0.0)))
        coef = 24.0 * inv2 * (2 * inv6 ** 2 - inv6)
        self._virial = float(0.5 * np.sum(coef * r2))
        self.f = np.einsum("ij,ijk->ik", coef, d)
        return self.f

    def step(self, dt: float, thermostat: Optional[Tuple[float, float]] = None) -> None:
        """Velocity Verlet; ``thermostat=(T, gamma)`` adds a Langevin (BAOAB-style O) velocity refresh."""
        self.v += 0.5 * dt * self.f
        self.q = np.mod(self.q + dt * self.v, self.L)
        self.forces()
        self.v += 0.5 * dt * self.f
        if thermostat is not None:
            T, gamma = thermostat
            c1 = np.exp(-gamma * dt)
            self.v = c1 * self.v + np.sqrt((1 - c1 ** 2) * T) * self.rng.normal(size=self.v.shape)

    def kinetic_energy(self) -> float:
        return float(0.5 * np.sum(self.v ** 2))

    def potential_energy(self) -> float:
        return self._pe

    def total_energy(self) -> float:
        return self.kinetic_energy() + self._pe

    def temperature(self) -> float:
        return 2.0 * self.kinetic_energy() / (self.dim * (self.N - 1))

    def pressure(self) -> float:
        """Virial pressure ``rho T + W/(d V)`` (no tail correction)."""
        V = self.L ** self.dim
        return float(self.N / V * self.temperature() + self._virial / (self.dim * V))

    def tail_pressure_correction(self, density: float) -> float:
        """3-D analytic tail correction to the pressure for a truncated LJ potential."""
        if self.dim != 3:
            raise ValueError("tail correction implemented for 3-D only")
        rc = self.rc
        return float(16.0 / 3.0 * np.pi * density ** 2 * (2.0 / 3.0 * rc ** -9 - rc ** -3))

    def run(self, n_steps: int, dt: float = 0.004, thermostat: Optional[Tuple[float, float]] = None,
            sample_every: int = 10) -> Dict[str, np.ndarray]:
        keys = ("ke", "pe", "etot", "T", "P")
        out = {k: [] for k in keys}
        for k in range(n_steps):
            self.step(dt, thermostat)
            if (k + 1) % sample_every == 0:
                out["ke"].append(self.kinetic_energy()); out["pe"].append(self._pe)
                out["etot"].append(self.total_energy()); out["T"].append(self.temperature())
                out["P"].append(self.pressure())
        return {k: np.array(v) for k, v in out.items()}


def radial_distribution(q: np.ndarray, L: float, n_bins: int = 100, r_max: Optional[float] = None
                        ) -> Tuple[np.ndarray, np.ndarray]:
    """g(r) of a periodic configuration (2-D or 3-D), normalised to the ideal gas."""
    N, dim = q.shape
    r_max = r_max or L / 2
    d = q[:, None, :] - q[None, :, :]
    d -= L * np.round(d / L)
    r = np.linalg.norm(d, axis=-1)[np.triu_indices(N, 1)]
    h, edges = np.histogram(r, bins=n_bins, range=(0, r_max))
    mid = 0.5 * (edges[1:] + edges[:-1])
    shell = (np.pi * (edges[1:] ** 2 - edges[:-1] ** 2) if dim == 2
             else 4.0 / 3.0 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3))
    return mid, 2.0 * h / (N * (N / L ** dim) * shell)


# ------------------------------------------------------------------------------- PIC
class PIC1D:
    """1-D periodic electrostatic particle-in-cell code in normalised units.

    Electrons (charge ``-1``, mass ``1``) of mean density ``n0`` move against a fixed neutralising
    ion background, so ``omega_p = sqrt(n0) = 1`` for ``n0 = 1``. Cloud-in-cell charge deposition,
    FFT Poisson solver, leapfrog push. ``q_over_m`` and ``n0`` can be changed to rescale.
    """

    def __init__(self, L: float, n_cells: int, n_particles: int, n0: float = 1.0, seed: Optional[int] = None) -> None:
        self.L, self.nc, self.Np, self.n0 = float(L), int(n_cells), int(n_particles), float(n0)
        self.dx = self.L / self.nc
        self.weight = self.n0 * self.L / self.Np          # physical particles per macro particle
        self.rng = np.random.default_rng(seed)
        self.x = np.zeros(self.Np)
        self.v = np.zeros(self.Np)
        self.k = 2 * np.pi * np.fft.rfftfreq(self.nc, d=self.dx)
        self.t = 0.0

    def init_quiet_start(self, amplitude: float = 0.0, mode: int = 1, vth: float = 0.0, drift: float = 0.0) -> None:
        """Uniform (quiet) positions with an optional ``cos(k x)`` density/position perturbation and a thermal
        velocity spread (deterministic quantiles, so noise stays small)."""
        self.x = (np.arange(self.Np) + 0.5) * self.L / self.Np
        k = 2 * np.pi * mode / self.L
        if amplitude:
            self.x = self.x - amplitude / k * np.sin(k * self.x)   # first-order Zeldovich displacement
        self.x = np.mod(self.x, self.L)
        if vth > 0:
            from scipy.special import ndtri
            u = (np.arange(self.Np) + 0.5) / self.Np
            self.v = vth * ndtri(self.rng.permutation(u))
        self.v += drift

    def deposit(self) -> np.ndarray:
        """Electron number density on the grid (cloud-in-cell)."""
        s = self.x / self.dx
        i = np.floor(s).astype(int)
        f = s - i
        rho = np.zeros(self.nc)
        np.add.at(rho, i % self.nc, 1 - f)
        np.add.at(rho, (i + 1) % self.nc, f)
        return rho * self.weight / self.dx

    def field(self) -> np.ndarray:
        """Electric field on the grid from ``dE/dx = n0 - n_e`` (ion background minus electrons)."""
        rho = self.n0 - self.deposit()
        rk = np.fft.rfft(rho)
        Ek = np.zeros_like(rk)
        Ek[1:] = rk[1:] / (1j * self.k[1:])
        return np.fft.irfft(Ek, n=self.nc)

    def _gather(self, E: np.ndarray) -> np.ndarray:
        s = self.x / self.dx
        i = np.floor(s).astype(int)
        f = s - i
        return E[i % self.nc] * (1 - f) + E[(i + 1) % self.nc] * f

    def step(self, dt: float) -> np.ndarray:
        E = self.field()
        self.v += -dt * self._gather(E)          # electron charge/mass = -1
        self.x = np.mod(self.x + dt * self.v, self.L)
        self.t += dt
        return E

    def energies(self) -> Tuple[float, float]:
        E = self.field()
        return float(0.5 * self.weight * np.sum(self.v ** 2)), float(0.5 * np.sum(E ** 2) * self.dx)

    def run(self, dt: float, n_steps: int, mode: int = 1) -> Dict[str, np.ndarray]:
        """Evolve ``n_steps``. Returns ``t``, time-centred ``kinetic`` energy, ``field`` energy and ``E_mode``:
        the signed amplitude of Fourier ``mode`` of E projected on its phase at the first step (so a standing
        oscillation appears as ``A cos(omega t)`` and its frequency can be fitted), plus the complex amplitude
        ``E_complex = 2 hat E_mode / n_cells``."""
        t, ke_half, fe, em = [], [], [], []
        E0 = self.field()
        self.v += 0.5 * dt * self._gather(E0)            # stagger velocity back half a step
        ke_prev = 0.5 * self.weight * np.sum(self.v ** 2)
        for _ in range(n_steps):
            E = self.step(dt)                            # E at time t_n (positions), v moves to n+1/2
            t.append(self.t - dt); fe.append(0.5 * np.sum(E ** 2) * self.dx)
            ke_new = 0.5 * self.weight * np.sum(self.v ** 2)
            ke_half.append(0.5 * (ke_prev + ke_new)); ke_prev = ke_new
            em.append(2 * np.fft.rfft(E)[mode] / self.nc)
        c = np.array(em)
        ref = c[np.argmax(np.abs(c) > 0.5 * np.abs(c).max())]
        signed = np.real(c * np.conj(ref)) / max(abs(ref), 1e-300)
        return {"t": np.array(t), "kinetic": np.array(ke_half), "field": np.array(fe),
                "E_mode": signed, "E_complex": c}

__all__ = [
    "velocity_verlet", "yoshida4", "forest_ruth", "integrate",
    "gravity_accel", "gravity_energy", "kepler_orbit", "circular_restricted_3body_accel", "lagrange_points",
    "LennardJonesMD", "radial_distribution", "PIC1D",
]