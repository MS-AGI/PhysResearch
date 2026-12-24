"""Fluids, MHD, kinetic plasma and turbulence.

* :class:`Euler1D`: finite-volume compressible Euler (MUSCL-Hancock-type reconstruction + HLLC) and the exact
  Riemann solution :func:`exact_riemann` (Sod shock tube and friends).
* :class:`MHD1D`: 1-D ideal MHD (HLL fluxes, piecewise-linear reconstruction, SSP-RK2), the 7 conserved variables
  ``(rho, rho u, rho v, rho w, By, Bz, E)`` with constant ``Bx`` (so ``div B = 0`` exactly); characteristic speeds provided.
* :class:`VlasovPoisson1D`: 1D-1V electrostatic Vlasov-Poisson by Cheng-Knorr semi-Lagrangian splitting (spectral in x,
  cubic-spline in v); Landau damping and two-stream benchmarks; :func:`landau_damping_rate`.
* :class:`NavierStokes2D`: periodic pseudo-spectral vorticity solver (2/3 dealiasing, RK4 with integrating factor)
  with :func:`energy_spectrum`, :func:`structure_function`, enstrophy and energy diagnostics.
* :class:`RHD1D`: special-relativistic hydrodynamics (ideal gas, HLL) with conserved-to-primitive recovery.
  Relativistic MHD is *not* implemented here.
NumPy/SciPy only.
"""
from __future__ import annotations

from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np
from scipy import optimize
from scipy.interpolate import CubicSpline

__all__ = [
    "Euler1D", "exact_riemann", "MHD1D", "mhd_wave_speeds", "VlasovPoisson1D", "landau_damping_rate",
    "NavierStokes2D", "energy_spectrum", "structure_function", "RHD1D",
]


def _minmod(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.where(a * b > 0, np.where(np.abs(a) < np.abs(b), a, b), 0.0)


def _slopes(U: np.ndarray) -> np.ndarray:
    d = U[:, 1:] - U[:, :-1]
    s = np.zeros_like(U)
    s[:, 1:-1] = _minmod(d[:, :-1], d[:, 1:])
    return s


# ---------------------------------------------------------------------------------------- Euler
class Euler1D:
    """Compressible Euler equations in 1-D on ``[x0, x1]`` with ``n`` cells, ideal gas with ratio ``gamma``.

    Boundary conditions ``"outflow"`` (zero gradient), ``"periodic"`` or ``"reflect"``. Conserved variables
    ``(rho, rho u, E)``; primitives ``(rho, u, p)``.
    """

    def __init__(self, x0: float, x1: float, n: int, gamma: float = 1.4, bc: str = "outflow") -> None:
        self.gamma, self.n, self.bc = gamma, n, bc
        self.dx = (x1 - x0) / n
        self.x = x0 + (np.arange(n) + 0.5) * self.dx
        self.U = np.zeros((3, n))
        self.t = 0.0

    def set_primitive(self, rho: np.ndarray, u: np.ndarray, p: np.ndarray) -> None:
        self.U = np.array([rho, rho * u, p / (self.gamma - 1) + 0.5 * rho * u ** 2], float)
        self.t = 0.0

    def primitive(self, U: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        U = self.U if U is None else U
        rho = U[0]; u = U[1] / rho
        return rho, u, (self.gamma - 1) * (U[2] - 0.5 * rho * u ** 2)

    def _flux(self, U: np.ndarray) -> np.ndarray:
        rho, u, p = self.primitive(U)
        return np.array([U[1], U[1] * u + p, (U[2] + p) * u])

    def _pad(self, U: np.ndarray, g: int = 2) -> np.ndarray:
        if self.bc == "periodic":
            return np.concatenate([U[:, -g:], U, U[:, :g]], axis=1)
        L = np.repeat(U[:, :1], g, axis=1); R = np.repeat(U[:, -1:], g, axis=1)
        if self.bc == "reflect":
            L = U[:, :g][:, ::-1].copy(); R = U[:, -g:][:, ::-1].copy()
            L[1] *= -1; R[1] *= -1
        return np.concatenate([L, U, R], axis=1)

    def _hllc(self, UL: np.ndarray, UR: np.ndarray) -> np.ndarray:
        g = self.gamma
        rl, ul, pl = self.primitive(UL); rr, ur, pr = self.primitive(UR)
        cl, cr = np.sqrt(g * pl / rl), np.sqrt(g * pr / rr)
        SL = np.minimum(ul - cl, ur - cr); SR = np.maximum(ul + cl, ur + cr)
        SM = (pr - pl + rl * ul * (SL - ul) - rr * ur * (SR - ur)) / (rl * (SL - ul) - rr * (SR - ur))
        FL, FR = self._flux(UL), self._flux(UR)

        def star(U, r, u, p, S):
            f = r * (S - u) / (S - SM)
            return np.array([f, f * SM, f * (U[2] / r + (SM - u) * (SM + p / (r * (S - u))))])
        UsL, UsR = star(UL, rl, ul, pl, SL), star(UR, rr, ur, pr, SR)
        return np.where(SL >= 0, FL, np.where(SM >= 0, FL + SL * (UsL - UL), np.where(SR > 0, FR + SR * (UsR - UR), FR)))

    def _rhs(self, U: np.ndarray) -> np.ndarray:
        P = self._pad(U, 2)
        s = _slopes(P)
        UL = (P + 0.5 * s)[:, 1:-2]        # left state at interface i+1/2 (from cell i), i = 1..n
        UR = (P - 0.5 * s)[:, 2:-1]
        F = self._hllc(UL, UR)
        return -(F[:, 1:] - F[:, :-1]) / self.dx

    def max_dt(self, cfl: float = 0.4) -> float:
        rho, u, p = self.primitive()
        return cfl * self.dx / float(np.max(np.abs(u) + np.sqrt(self.gamma * p / rho)))

    def step(self, dt: float) -> None:
        U1 = self.U + dt * self._rhs(self.U)
        self.U = 0.5 * (self.U + U1 + dt * self._rhs(U1))
        self.t += dt

    def run(self, t_end: float, cfl: float = 0.4) -> None:
        while self.t < t_end - 1e-14:
            self.step(min(self.max_dt(cfl), t_end - self.t))

    def totals(self) -> np.ndarray:
        """Integrated mass, momentum and energy."""
        return self.U.sum(axis=1) * self.dx


def exact_riemann(left: Tuple[float, float, float], right: Tuple[float, float, float], x: np.ndarray, t: float,
                  x0: float = 0.0, gamma: float = 1.4) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact solution ``(rho, u, p)`` of the Euler Riemann problem (Toro, ch. 4) at positions ``x`` and time ``t``.
    ``left`` and ``right`` are ``(rho, u, p)`` states with the diaphragm at ``x0``."""
    g = gamma
    rl, ul, pl = left; rr, ur, pr = right
    cl, cr = np.sqrt(g * pl / rl), np.sqrt(g * pr / rr)

    def f(p: float, r: float, pk: float, ck: float) -> float:
        if p > pk:
            A = 2 / ((g + 1) * r); B = (g - 1) / (g + 1) * pk
            return (p - pk) * np.sqrt(A / (p + B))
        return 2 * ck / (g - 1) * ((p / pk) ** ((g - 1) / (2 * g)) - 1)

    ps = optimize.brentq(lambda p: f(p, rl, pl, cl) + f(p, rr, pr, cr) + ur - ul, 1e-12, 10 * (pl + pr) + 10)
    us = 0.5 * (ul + ur) + 0.5 * (f(ps, rr, pr, cr) - f(ps, rl, pl, cl))
    xi = (np.asarray(x, float) - x0) / max(t, 1e-300)
    rho = np.empty_like(xi); u = np.empty_like(xi); p = np.empty_like(xi)
    for i, s in enumerate(xi):
        if s <= us:                                   # left of contact
            if ps > pl:                               # left shock
                SL = ul - cl * np.sqrt((g + 1) / (2 * g) * ps / pl + (g - 1) / (2 * g))
                if s <= SL:
                    rho[i], u[i], p[i] = rl, ul, pl
                else:
                    rho[i] = rl * ((ps / pl + (g - 1) / (g + 1)) / ((g - 1) / (g + 1) * ps / pl + 1))
                    u[i], p[i] = us, ps
            else:                                     # left rarefaction
                csl = cl * (ps / pl) ** ((g - 1) / (2 * g))
                head, tail = ul - cl, us - csl
                if s <= head:
                    rho[i], u[i], p[i] = rl, ul, pl
                elif s >= tail:
                    rho[i], u[i], p[i] = rl * (ps / pl) ** (1 / g), us, ps
                else:
                    u[i] = 2 / (g + 1) * (cl + (g - 1) / 2 * ul + s)
                    c = 2 / (g + 1) * (cl + (g - 1) / 2 * (ul - s))
                    rho[i] = rl * (c / cl) ** (2 / (g - 1)); p[i] = pl * (c / cl) ** (2 * g / (g - 1))
        else:                                         # right of contact
            if ps > pr:
                SR = ur + cr * np.sqrt((g + 1) / (2 * g) * ps / pr + (g - 1) / (2 * g))
                if s >= SR:
                    rho[i], u[i], p[i] = rr, ur, pr
                else:
                    rho[i] = rr * ((ps / pr + (g - 1) / (g + 1)) / ((g - 1) / (g + 1) * ps / pr + 1))
                    u[i], p[i] = us, ps
            else:
                csr = cr * (ps / pr) ** ((g - 1) / (2 * g))
                head, tail = ur + cr, us + csr
                if s >= head:
                    rho[i], u[i], p[i] = rr, ur, pr
                elif s <= tail:
                    rho[i], u[i], p[i] = rr * (ps / pr) ** (1 / g), us, ps
                else:
                    u[i] = 2 / (g + 1) * (-cr + (g - 1) / 2 * ur + s)
                    c = 2 / (g + 1) * (cr - (g - 1) / 2 * (ur - s))
                    rho[i] = rr * (c / cr) ** (2 / (g - 1)); p[i] = pr * (c / cr) ** (2 * g / (g - 1))
    return rho, u, p


# ---------------------------------------------------------------------------------------- MHD
def mhd_wave_speeds(rho: float, p: float, Bx: float, By: float, Bz: float, gamma: float = 5 / 3
                    ) -> Dict[str, float]:
    """Alfven, slow and fast magnetosonic speeds along ``x`` (units where the magnetic pressure is ``B^2/2``)."""
    a2 = gamma * p / rho
    b2 = (Bx ** 2 + By ** 2 + Bz ** 2) / rho
    bx2 = Bx ** 2 / rho
    disc = np.sqrt(max((a2 + b2) ** 2 - 4 * a2 * bx2, 0.0))
    return {"alfven": float(np.sqrt(bx2)), "fast": float(np.sqrt(0.5 * (a2 + b2 + disc))),
            "slow": float(np.sqrt(max(0.5 * (a2 + b2 - disc), 0.0)))}


class MHD1D:
    """Ideal MHD in 1-D, variables ``U = (rho, mx, my, mz, By, Bz, E)`` with constant ``Bx`` (units: ``B^2/2`` pressure).

    HLL fluxes with Davis wave-speed estimates from the fast magnetosonic speed, MUSCL reconstruction and SSP-RK2.
    Total energy ``E = p/(g-1) + rho v^2/2 + B^2/2`` (conserved; ``div B = 0`` is exact in 1-D).
    """

    def __init__(self, x0: float, x1: float, n: int, Bx: float, gamma: float = 5 / 3, bc: str = "outflow") -> None:
        self.gamma, self.Bx, self.n, self.bc = gamma, Bx, n, bc
        self.dx = (x1 - x0) / n
        self.x = x0 + (np.arange(n) + 0.5) * self.dx
        self.U = np.zeros((7, n))
        self.t = 0.0

    def set_primitive(self, rho, u, v, w, By, Bz, p) -> None:
        rho, u, v, w, By, Bz, p = (np.asarray(a, float) * np.ones(self.n) for a in (rho, u, v, w, By, Bz, p))
        E = p / (self.gamma - 1) + 0.5 * rho * (u ** 2 + v ** 2 + w ** 2) + 0.5 * (self.Bx ** 2 + By ** 2 + Bz ** 2)
        self.U = np.array([rho, rho * u, rho * v, rho * w, By, Bz, E])
        self.t = 0.0

    def primitive(self, U: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
        U = self.U if U is None else U
        rho = U[0]; u, v, w = U[1] / rho, U[2] / rho, U[3] / rho
        B2 = self.Bx ** 2 + U[4] ** 2 + U[5] ** 2
        p = (self.gamma - 1) * (U[6] - 0.5 * rho * (u ** 2 + v ** 2 + w ** 2) - 0.5 * B2)
        return {"rho": rho, "u": u, "v": v, "w": w, "By": U[4], "Bz": U[5], "p": p}

    def _flux_speed(self, U: np.ndarray):
        P = self.primitive(U)
        rho, u, v, w, By, Bz, p = (P[k] for k in ("rho", "u", "v", "w", "By", "Bz", "p"))
        Bx = self.Bx
        pt = p + 0.5 * (Bx ** 2 + By ** 2 + Bz ** 2)
        vB = Bx * u + By * v + Bz * w
        F = np.array([rho * u, rho * u * u + pt - Bx ** 2, rho * u * v - Bx * By, rho * u * w - Bx * Bz,
                      By * u - Bx * v, Bz * u - Bx * w, (U[6] + pt) * u - Bx * vB])
        a2 = self.gamma * p / rho
        b2 = (Bx ** 2 + By ** 2 + Bz ** 2) / rho
        cf = np.sqrt(0.5 * (a2 + b2 + np.sqrt(np.maximum((a2 + b2) ** 2 - 4 * a2 * Bx ** 2 / rho, 0.0))))
        return F, u, cf

    def _pad(self, U: np.ndarray, g: int = 2) -> np.ndarray:
        if self.bc == "periodic":
            return np.concatenate([U[:, -g:], U, U[:, :g]], axis=1)
        return np.concatenate([np.repeat(U[:, :1], g, 1), U, np.repeat(U[:, -1:], g, 1)], axis=1)

    def _rhs(self, U: np.ndarray) -> np.ndarray:
        P = self._pad(U)
        s = _slopes(P)
        UL, UR = (P + 0.5 * s)[:, 1:-2], (P - 0.5 * s)[:, 2:-1]
        FL, uL, cL = self._flux_speed(UL); FR, uR, cR = self._flux_speed(UR)
        SL, SR = np.minimum(uL - cL, uR - cR), np.maximum(uL + cL, uR + cR)
        F = np.where(SL >= 0, FL, np.where(SR <= 0, FR, (SR * FL - SL * FR + SL * SR * (UR - UL)) / (SR - SL)))
        return -(F[:, 1:] - F[:, :-1]) / self.dx

    def max_dt(self, cfl: float = 0.3) -> float:
        _, u, cf = self._flux_speed(self.U)
        return cfl * self.dx / float(np.max(np.abs(u) + cf))

    def step(self, dt: float) -> None:
        U1 = self.U + dt * self._rhs(self.U)
        self.U = 0.5 * (self.U + U1 + dt * self._rhs(U1))
        self.t += dt

    def run(self, t_end: float, cfl: float = 0.3) -> None:
        while self.t < t_end - 1e-14:
            self.step(min(self.max_dt(cfl), t_end - self.t))

    def totals(self) -> np.ndarray:
        return self.U.sum(axis=1) * self.dx


# ---------------------------------------------------------------------------------------- Vlasov
def landau_damping_rate(k: float) -> Tuple[float, float]:
    """Frequency and damping rate of a Langmuir wave in a Maxwellian plasma (``omega_p = v_th = 1`` with
    ``v_th^2 = kT/m``), from the root of the kinetic dispersion relation ``1 + (1/(k^2)) [1 + zeta Z(zeta)] = 0``.
    Returns ``(Re omega, Im omega)`` (Im < 0)."""
    from scipy.special import wofz
    def eps(w: complex) -> complex:
        zeta = w / (np.sqrt(2) * k)
        return 1 + (1 + zeta * 1j * np.sqrt(np.pi) * wofz(zeta)) / k ** 2
    def F(x):
        e = eps(complex(x[0], x[1])); return [e.real, e.imag]
    sol = optimize.root(F, [np.sqrt(1 + 3 * k ** 2), -0.1], tol=1e-13)
    return float(sol.x[0]), float(sol.x[1])


class VlasovPoisson1D:
    """Electrons in a fixed neutralising ion background; normalised ``omega_p = 1``, ``f(x, v)`` with
    ``integral f dv dx / L = 1``. Strang splitting: half advection in x (exact, FFT shift), full acceleration in v
    (cubic-spline shift), half advection in x."""

    def __init__(self, L: float, nx: int, vmax: float, nv: int) -> None:
        self.L, self.nx, self.nv = L, nx, nv
        self.x = np.arange(nx) * L / nx
        self.v = np.linspace(-vmax, vmax, nv)
        self.dx, self.dv = L / nx, self.v[1] - self.v[0]
        self.kx = 2 * np.pi * np.fft.fftfreq(nx, d=self.dx)
        self.f = np.zeros((nx, nv))
        self.t = 0.0

    def set_distribution(self, f: np.ndarray) -> None:
        self.f = np.array(f, float)

    def density(self) -> np.ndarray:
        return self.f.sum(axis=1) * self.dv

    def field(self) -> np.ndarray:
        """``E`` from ``dE/dx = 1 - n_e`` (ion background minus electron density)."""
        rho = 1.0 - self.density()
        rk = np.fft.fft(rho)
        Ek = np.zeros_like(rk)
        nz = self.kx != 0
        Ek[nz] = rk[nz] / (1j * self.kx[nz])
        return np.fft.ifft(Ek).real

    def _advect_x(self, dt: float) -> None:
        fk = np.fft.fft(self.f, axis=0)
        self.f = np.fft.ifft(fk * np.exp(-1j * self.kx[:, None] * self.v[None, :] * dt), axis=0).real

    def _accel_v(self, dt: float) -> None:
        E = self.field()
        for i in range(self.nx):
            shift = -(-E[i]) * dt          # electron: dv/dt = -E  ->  f(v) <- f(v + E dt)
            cs = CubicSpline(self.v, self.f[i], bc_type="natural", extrapolate=True)
            vq = np.clip(self.v - (-E[i]) * dt, self.v[0], self.v[-1])
            self.f[i] = cs(vq)

    def step(self, dt: float) -> None:
        self._advect_x(0.5 * dt); self._accel_v(dt); self._advect_x(0.5 * dt)
        self.t += dt

    def electric_energy(self) -> float:
        return float(0.5 * np.sum(self.field() ** 2) * self.dx)

    def run(self, dt: float, n_steps: int, mode: int = 1) -> Dict[str, np.ndarray]:
        t, W, Em = [self.t], [self.electric_energy()], [2 * np.abs(np.fft.fft(self.field())[mode]) / self.nx]
        for _ in range(n_steps):
            self.step(dt)
            t.append(self.t); W.append(self.electric_energy()); Em.append(2 * np.abs(np.fft.fft(self.field())[mode]) / self.nx)
        return {"t": np.array(t), "field_energy": np.array(W), "E_mode": np.array(Em)}

    def total_energy(self) -> float:
        ke = 0.5 * np.sum(self.f * self.v[None, :] ** 2) * self.dx * self.dv
        return float(ke + self.electric_energy())

    def particles(self) -> float:
        return float(self.f.sum() * self.dx * self.dv)


# ---------------------------------------------------------------------------------------- turbulence
class NavierStokes2D:
    """Incompressible 2-D Navier-Stokes ``d omega/dt + u . grad omega = nu lap omega + forcing`` on a periodic
    ``[0, 2 pi)^2`` grid, pseudo-spectral with 2/3 dealiasing and RK4 with the viscous integrating factor. Optional
    linear drag ``mu`` and a forcing field ``f`` (vorticity source)."""

    def __init__(self, n: int, nu: float = 1e-3, mu: float = 0.0, forcing: Optional[np.ndarray] = None) -> None:
        self.n, self.nu, self.mu = n, nu, mu
        x = 2 * np.pi * np.arange(n) / n
        self.X, self.Y = np.meshgrid(x, x, indexing="ij")
        k = np.fft.fftfreq(n, 1.0 / n)
        self.kx, self.ky = np.meshgrid(k, k, indexing="ij")
        self.k2 = self.kx ** 2 + self.ky ** 2
        self.k2i = np.where(self.k2 > 0, 1.0 / np.where(self.k2 > 0, self.k2, 1.0), 0.0)
        self.mask = (np.abs(self.kx) < n / 3) & (np.abs(self.ky) < n / 3)
        self.forcing_h = None if forcing is None else np.fft.fft2(forcing)
        self.wh = np.zeros((n, n), complex)
        self.t = 0.0

    def set_vorticity(self, w: np.ndarray) -> None:
        self.wh = np.fft.fft2(w) * self.mask
        self.t = 0.0

    def vorticity(self) -> np.ndarray:
        return np.fft.ifft2(self.wh).real

    def velocity(self) -> Tuple[np.ndarray, np.ndarray]:
        psih = self.wh * self.k2i                       # lap psi = -omega  ->  psi_h = omega_h / k^2
        return np.fft.ifft2(1j * self.ky * psih).real, np.fft.ifft2(-1j * self.kx * psih).real

    def _nonlinear(self, wh: np.ndarray) -> np.ndarray:
        psih = wh * self.k2i
        u = np.fft.ifft2(1j * self.ky * psih).real; v = np.fft.ifft2(-1j * self.kx * psih).real
        wx = np.fft.ifft2(1j * self.kx * wh).real; wy = np.fft.ifft2(1j * self.ky * wh).real
        N = -np.fft.fft2(u * wx + v * wy) * self.mask
        if self.forcing_h is not None:
            N = N + self.forcing_h
        return N

    def step(self, dt: float) -> None:
        L = -(self.nu * self.k2 + self.mu)
        E, E2 = np.exp(L * dt), np.exp(L * dt / 2)
        w = self.wh
        k1 = self._nonlinear(w)
        k2 = self._nonlinear(E2 * (w + 0.5 * dt * k1))
        k3 = self._nonlinear(E2 * w + 0.5 * dt * k2)
        k4 = self._nonlinear(E * w + dt * E2 * k3)
        self.wh = (E * w + dt / 6 * (E * k1 + 2 * E2 * (k2 + k3) + k4)) * self.mask
        self.t += dt

    def cfl_dt(self, cfl: float = 0.5) -> float:
        u, v = self.velocity()
        return cfl * (2 * np.pi / self.n) / max(float(np.abs(u).max() + np.abs(v).max()), 1e-12)

    def run(self, t_end: float, dt: Optional[float] = None, cfl: float = 0.5) -> None:
        while self.t < t_end - 1e-14:
            h = dt if dt is not None else self.cfl_dt(cfl)
            self.step(min(h, t_end - self.t))

    def energy(self) -> float:
        u, v = self.velocity()
        return float(0.5 * np.mean(u ** 2 + v ** 2))

    def enstrophy(self) -> float:
        return float(0.5 * np.mean(self.vorticity() ** 2))


def energy_spectrum(u: np.ndarray, v: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Shell-averaged kinetic-energy spectrum ``E(k)`` of a periodic 2-D velocity field on ``[0, 2 pi)^2``
    (``sum E(k) dk = <u^2 + v^2>/2``). Returns integer shells ``k`` and ``E(k)``."""
    n = u.shape[0]
    uh, vh = np.fft.fft2(u) / n ** 2, np.fft.fft2(v) / n ** 2
    e = 0.5 * (np.abs(uh) ** 2 + np.abs(vh) ** 2)
    k = np.fft.fftfreq(n, 1.0 / n)
    kk = np.rint(np.sqrt(k[:, None] ** 2 + k[None, :] ** 2)).astype(int)
    E = np.bincount(kk.ravel(), weights=e.ravel())
    return np.arange(len(E)), E


def structure_function(field: np.ndarray, orders: Sequence[int] = (2,), max_sep: Optional[int] = None, axis: int = 0
                       ) -> Dict[int, np.ndarray]:
    """Longitudinal structure functions ``S_p(r) = <|f(x + r) - f(x)|^p>`` for separations ``r = 1..max_sep`` grid
    cells along ``axis`` (periodic)."""
    n = field.shape[axis]
    max_sep = max_sep or n // 2
    return {p: np.array([np.mean(np.abs(np.roll(field, -r, axis=axis) - field) ** p) for r in range(1, max_sep + 1)])
            for p in orders}


# ---------------------------------------------------------------------------------------- relativistic hydro
class RHD1D:
    """Special-relativistic hydrodynamics (``c = 1``, ideal gas ``p = (gamma - 1) rho eps``) with HLL fluxes.

    Conserved ``D = rho W``, ``S = rho h W^2 v``, ``tau = rho h W^2 - p - D``; primitive recovery by solving for the
    pressure (Newton/brentq)."""

    def __init__(self, x0: float, x1: float, n: int, gamma: float = 5 / 3, bc: str = "outflow") -> None:
        self.gamma, self.n, self.bc = gamma, n, bc
        self.dx = (x1 - x0) / n
        self.x = x0 + (np.arange(n) + 0.5) * self.dx
        self.U = np.zeros((3, n)); self.t = 0.0
        self.p_guess = None

    def set_primitive(self, rho, v, p) -> None:
        rho, v, p = (np.asarray(a, float) * np.ones(self.n) for a in (rho, v, p))
        W = 1 / np.sqrt(1 - v ** 2); h = 1 + self.gamma / (self.gamma - 1) * p / rho
        D = rho * W
        self.U = np.array([D, rho * h * W ** 2 * v, rho * h * W ** 2 - p - D]); self.t = 0.0

    def primitive(self, U: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        U = self.U if U is None else U
        D, S, tau = U
        g = self.gamma
        p = np.maximum((g - 1) * tau, 1e-14) if self.p_guess is None or self.p_guess.shape != D.shape else self.p_guess.copy()
        for _ in range(60):
            v = S / (tau + D + p)
            W = 1 / np.sqrt(np.maximum(1 - v ** 2, 1e-14))
            rho = D / W
            eps = (tau + D * (1 - W) + p * (1 - W ** 2)) / (D * W)
            pnew = (g - 1) * rho * eps
            fval = pnew - p
            if np.max(np.abs(fval)) < 1e-12 * max(1.0, float(np.max(np.abs(p)))):
                p = pnew; break
            # secant-damped fixed-point step
            p = np.maximum(0.5 * (p + pnew), 1e-14)
        v = S / (tau + D + p); W = 1 / np.sqrt(1 - v ** 2)
        return D / W, v, p

    def _flux_speeds(self, U: np.ndarray):
        rho, v, p = self.primitive(U)
        D, S, tau = U
        F = np.array([D * v, S * v + p, (tau + p) * v])
        cs = np.sqrt(self.gamma * p / (rho + self.gamma / (self.gamma - 1) * p))
        lm = (v - cs) / (1 - v * cs); lp = (v + cs) / (1 + v * cs)
        return F, lm, lp

    def _pad(self, U: np.ndarray, g: int = 2) -> np.ndarray:
        if self.bc == "periodic":
            return np.concatenate([U[:, -g:], U, U[:, :g]], axis=1)
        return np.concatenate([np.repeat(U[:, :1], g, 1), U, np.repeat(U[:, -1:], g, 1)], axis=1)

    def _rhs(self, U: np.ndarray) -> np.ndarray:
        P = self._pad(U); s = _slopes(P)
        UL, UR = (P + 0.5 * s)[:, 1:-2], (P - 0.5 * s)[:, 2:-1]
        FL, lmL, lpL = self._flux_speeds(UL); FR, lmR, lpR = self._flux_speeds(UR)
        SL, SR = np.minimum(lmL, lmR), np.maximum(lpL, lpR)
        SL, SR = np.minimum(SL, 0.0), np.maximum(SR, 0.0)
        F = np.where(SL >= 0, FL, np.where(SR <= 0, FR, (SR * FL - SL * FR + SL * SR * (UR - UL)) / (SR - SL)))
        return -(F[:, 1:] - F[:, :-1]) / self.dx

    def step(self, dt: float) -> None:
        U1 = self.U + dt * self._rhs(self.U)
        self.U = 0.5 * (self.U + U1 + dt * self._rhs(U1)); self.t += dt

    def run(self, t_end: float, cfl: float = 0.4) -> None:
        while self.t < t_end - 1e-14:
            self.step(min(cfl * self.dx, t_end - self.t))      # signal speeds < 1 = c

    def totals(self) -> np.ndarray:
        return self.U.sum(axis=1) * self.dx

__all__ = [
    "Euler1D", "exact_riemann", "MHD1D", "mhd_wave_speeds", "VlasovPoisson1D", "landau_damping_rate",
    "NavierStokes2D", "energy_spectrum", "structure_function", "RHD1D",
]