"""Condensed-matter physics: band structure, topology and periodic media.

* :class:`TightBinding`: general Bloch Hamiltonian ``H(k)`` from lattice vectors, orbitals and hoppings; band
  paths, density of states, band-gap utilities.
* Ready-made models: :func:`chain_1d`, :func:`ssh_chain`, :func:`graphene`, :func:`haldane_model`, :func:`qwz_model`.
* Topology: :func:`berry_curvature_fhs`, :func:`chern_number` (Fukui-Hatsugai-Suzuki lattice method), :func:`zak_phase`,
  :func:`winding_number_1d` for chiral chains.
* Periodic potentials: :func:`kronig_penney_bands` (exact transcendental condition) and
  :func:`plane_wave_bands_1d` (Schrodinger eq. for any periodic potential), with
  :func:`photonic_crystal_bands_1d` for layered dielectrics (Maxwell plane-wave expansion, TE/TM at normal incidence).
NumPy/SciPy only. Energies in units of the hopping/``hbar^2/2m``, lengths in the lattice constant unless stated.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import linalg as sla


class TightBinding:
    """Bloch Hamiltonian ``H(k)_{ab} = sum_R t_{ab}(R) exp(i k . (R + r_b - r_a))`` (periodic gauge with orbital positions).

    Parameters
    ----------
    lattice : (d, d) array, rows are primitive vectors ``a_i``.
    positions : (n_orb, d) orbital positions in Cartesian coordinates.
    hoppings : iterable of ``(a, b, R, t)``: amplitude ``t`` for ``<a, 0| H |b, R>`` where ``R`` is the integer
        lattice translation of orbital ``b``. The Hermitian conjugate is added automatically (give each bond once).
    onsite : optional array of on-site energies (length ``n_orb``).
    """

    def __init__(self, lattice: np.ndarray, positions: np.ndarray, hoppings: Sequence[Tuple[int, int, Sequence[int], complex]],
                 onsite: Optional[Sequence[float]] = None) -> None:
        self.A = np.atleast_2d(np.asarray(lattice, float))
        self.d = self.A.shape[0]
        self.pos = np.atleast_2d(np.asarray(positions, float))
        self.n = len(self.pos)
        self.hop = [(int(a), int(b), np.asarray(R, int), complex(t)) for a, b, R, t in hoppings]
        self.onsite = np.zeros(self.n) if onsite is None else np.asarray(onsite, float)
        self.B = 2 * np.pi * np.linalg.inv(self.A).T         # rows: reciprocal vectors

    def hamiltonian(self, k: np.ndarray) -> np.ndarray:
        """``H(k)`` for a Cartesian wave vector."""
        k = np.asarray(k, float)
        H = np.diag(self.onsite).astype(complex)
        for a, b, R, t in self.hop:
            dr = R @ self.A + self.pos[b] - self.pos[a]
            ph = t * np.exp(1j * (k @ dr))
            H[a, b] += ph
            H[b, a] += np.conj(ph)
        return H

    def frac_to_k(self, kfrac: Sequence[float]) -> np.ndarray:
        return np.asarray(kfrac, float) @ self.B

    def bands(self, kpoints: np.ndarray, fractional: bool = True) -> np.ndarray:
        ks = [self.frac_to_k(k) if fractional else np.asarray(k) for k in np.atleast_2d(kpoints)]
        return np.array([np.linalg.eigvalsh(self.hamiltonian(k)) for k in ks])

    def path(self, nodes: Sequence[Sequence[float]], n_per_segment: int = 50) -> Tuple[np.ndarray, np.ndarray]:
        """Fractional k-points along a polyline through ``nodes`` and the cumulative path length."""
        nodes = [np.asarray(x, float) for x in nodes]
        pts, s = [], []
        acc = 0.0
        for i in range(len(nodes) - 1):
            seg = np.linspace(0, 1, n_per_segment, endpoint=(i == len(nodes) - 2))
            for u in seg:
                pts.append(nodes[i] + u * (nodes[i + 1] - nodes[i]))
            L = np.linalg.norm(self.frac_to_k(nodes[i + 1]) - self.frac_to_k(nodes[i]))
            s.extend(acc + seg * L)
            acc += L
        return np.array(pts), np.array(s)

    def density_of_states(self, energies: np.ndarray, nk: int = 64, eta: float = 0.05) -> np.ndarray:
        """DOS per cell on a uniform Gamma-centred k-grid with Gaussian broadening ``eta``."""
        grids = np.meshgrid(*[np.arange(nk) / nk] * self.d, indexing="ij")
        kf = np.stack([g.ravel() for g in grids], -1)
        ev = self.bands(kf).ravel()
        E = np.asarray(energies)[:, None]
        return np.sum(np.exp(-0.5 * ((E - ev[None, :]) / eta) ** 2), axis=1) / (eta * np.sqrt(2 * np.pi) * len(kf))

    def gap(self, nk: int = 64) -> float:
        """Global gap between the lowest ``n/2`` and highest ``n/2`` bands (half filling), negative if bands overlap."""
        grids = np.meshgrid(*[np.arange(nk) / nk] * self.d, indexing="ij")
        ev = self.bands(np.stack([g.ravel() for g in grids], -1))
        h = self.n // 2
        return float(ev[:, h].min() - ev[:, h - 1].max())


# -------------------------------------------------------------------------------------- models
def chain_1d(t: float = 1.0, eps: float = 0.0) -> TightBinding:
    """Monatomic chain, ``E(k) = eps - 2 t cos k``."""
    return TightBinding(np.array([[1.0]]), np.array([[0.0]]), [(0, 0, [1], -t)], [eps])


def ssh_chain(v: float, w: float) -> TightBinding:
    """Su-Schrieffer-Heeger chain with intracell hopping ``v`` and intercell hopping ``w`` (winding 1 if ``w > v``)."""
    return TightBinding(np.array([[1.0]]), np.array([[0.0], [0.5]]), [(0, 1, [0], v), (1, 0, [1], w)])


def graphene(t: float = 1.0, a: float = 1.0) -> TightBinding:
    """Nearest-neighbour graphene (``a`` = lattice constant); Dirac points at fractional ``(1/3, 2/3)`` and ``(2/3, 1/3)``."""
    a1 = a * np.array([1.0, 0.0]); a2 = a * np.array([0.5, np.sqrt(3) / 2])
    d = a / np.sqrt(3)
    pos = np.array([[0.0, 0.0], [0.5 * a, d / 2]])            # B atom at (a1+a2)/3 -> (0.5a, a/(2 sqrt3))
    return TightBinding(np.array([a1, a2]), pos, [(0, 1, [0, 0], -t), (0, 1, [-1, 0], -t), (0, 1, [0, -1], -t)])


def haldane_model(t1: float = 1.0, t2: float = 0.1, phi: float = np.pi / 2, M: float = 0.0) -> TightBinding:
    """Haldane model on the honeycomb lattice (complex second-neighbour hopping ``t2 exp(+- i phi)``, sublattice mass ``M``).
    Topological (Chern = +-1) for ``|M| < 3 sqrt(3) t2 |sin phi|``."""
    mod = graphene(t1)
    A, pos = mod.A, mod.pos
    hop = list(mod.hop)
    # next-nearest neighbours: same sublattice, along a1, a2 and a2 - a1, with sign +phi for A, -phi for B
    for sub, sgn in ((0, +1), (1, -1)):
        for R in ([1, 0], [0, -1], [-1, 1]):
            hop.append((sub, sub, R, t2 * np.exp(1j * sgn * phi)))
    return TightBinding(A, pos, hop, [M, -M])


def qwz_model(m: float) -> TightBinding:
    """Qi-Wu-Zhang two-band Chern insulator ``H = sin kx sx + sin ky sy + (m + cos kx + cos ky) sz`` (as a tight-binding
    model on a square lattice). Chern number nonzero for ``0 < |m| < 2``."""
    sx = np.array([[0, 1], [1, 0]], complex); sy = np.array([[0, -1j], [1j, 0]]); sz = np.array([[1, 0], [0, -1]], complex)
    tb = TightBinding(np.eye(2), np.zeros((2, 2)), [], [0, 0])
    tb.qwz_m = m

    def ham(k: np.ndarray) -> np.ndarray:
        return np.sin(k[0]) * sx + np.sin(k[1]) * sy + (m + np.cos(k[0]) + np.cos(k[1])) * sz
    tb.hamiltonian = ham
    return tb


# -------------------------------------------------------------------------------------- topology
def _occupied_projector_states(tb: TightBinding, kfrac: np.ndarray, band: Sequence[int]) -> np.ndarray:
    _, v = np.linalg.eigh(tb.hamiltonian(tb.frac_to_k(kfrac)))
    return v[:, list(band)]


def berry_curvature_fhs(tb: TightBinding, nk: int = 40, bands: Sequence[int] = (0,)) -> Tuple[np.ndarray, float]:
    """Berry flux per plaquette of the (multiplet of) ``bands`` on an ``nk x nk`` grid of the 2-D Brillouin zone and the Chern number
    (Fukui-Hatsugai-Suzuki). Returns ``(F, C)`` with ``F`` the (nk, nk) plaquette flux (Berry curvature times plaquette area)
    and ``C = sum F / (2 pi)`` (an integer to numerical precision, sign set by the orientation of the reciprocal basis)."""
    if tb.d != 2:
        raise ValueError("2-D lattices only")
    states = np.empty((nk, nk), dtype=object)
    for i in range(nk):
        for j in range(nk):
            states[i, j] = _occupied_projector_states(tb, np.array([i / nk, j / nk]), bands)
    def link(a: np.ndarray, b: np.ndarray) -> complex:
        det = np.linalg.det(a.conj().T @ b)
        return det / abs(det)
    F = np.empty((nk, nk))
    for i in range(nk):
        for j in range(nk):
            u00, u10 = states[i, j], states[(i + 1) % nk, j]
            u11, u01 = states[(i + 1) % nk, (j + 1) % nk], states[i, (j + 1) % nk]
            F[i, j] = -np.angle(link(u00, u10) * link(u10, u11) * link(u11, u01) * link(u01, u00))
    return F, float(F.sum() / (2 * np.pi))


def chern_number(tb: TightBinding, nk: int = 40, bands: Sequence[int] = (0,)) -> int:
    """Integer Chern number of the chosen bands (see :func:`berry_curvature_fhs`; use ``nk`` large enough to resolve the gap)."""
    return int(np.rint(berry_curvature_fhs(tb, nk, bands)[1]))


def zak_phase(tb: TightBinding, band: int = 0, nk: int = 200, origin: float = 0.0) -> float:
    """Zak (Berry) phase of a band of a 1-D lattice over the Brillouin zone, mod ``2 pi`` in ``(-pi, pi]``.
    The Zak phase depends on where the unit cell is cut: ``origin`` is the position (same units as the orbital
    positions) of the cell's reference point, subtracted as ``-2 pi origin / a``. For an inversion-symmetric
    chain put ``origin`` at the inversion centre to get the quantised values ``0`` or ``pi``."""
    if tb.d != 1:
        raise ValueError("1-D lattices only")
    ks = np.arange(nk) / nk
    us = []
    for kf in ks:
        k = tb.frac_to_k(np.array([kf]))
        # remove orbital phase so that the periodic-in-k gauge holds: u_k(G) = exp(-iG r) u_k
        _, v = np.linalg.eigh(tb.hamiltonian(k))
        us.append(v[:, band])
    us.append(us[0] * np.exp(-1j * (tb.B[0, 0] * tb.pos[:, 0])))   # u_{k+G} = e^{-iGx} u_k in the position-phase convention
    prod = 1.0 + 0j
    for a, b in zip(us[:-1], us[1:]):
        prod *= np.vdot(a, b) / abs(np.vdot(a, b))
    z = -np.angle(prod) - 2 * np.pi * origin / tb.A[0, 0]
    return float(np.angle(np.exp(1j * z)))


def winding_number_1d(h_offdiag: Callable[[np.ndarray], complex], nk: int = 2000) -> int:
    """Winding number of ``h(k) = <A|H|B>`` around the origin for a chiral (sublattice-symmetric) two-band chain."""
    k = np.linspace(-np.pi, np.pi, nk + 1)
    h = np.array([h_offdiag(x) for x in k])
    dphi = np.diff(np.unwrap(np.angle(h)))
    return int(np.rint(dphi.sum() / (2 * np.pi)))


# -------------------------------------------------------------------------------- periodic media
def kronig_penney_bands(strength: float, n_bands: int = 4, nk: int = 101, a: float = 1.0
                        ) -> Tuple[np.ndarray, np.ndarray]:
    """Dirac-comb Kronig-Penney bands (``hbar^2/2m = 1``, potential ``V = P' sum_n delta(x - n a)``, strength
    ``P = strength``). Allowed energies satisfy ``cos(ka) = cos(qa) + (P a / 2) sin(qa)/(qa)`` with ``E = q^2``.
    Returns ``(k, E)`` with ``E`` shape ``(nk, n_bands)`` on ``k in [0, pi/a]``; solves by root-finding in each band window."""
    from scipy.optimize import brentq
    ks = np.linspace(0, np.pi / a, nk)
    f = lambda qa, kk: np.cos(qa) + 0.5 * strength * np.sin(qa) / qa - np.cos(kk * a)
    E = np.zeros((nk, n_bands))
    for b in range(n_bands):
        lo_q, hi_q = b * np.pi, (b + 1) * np.pi            # each band lives in qa in ((b) pi, (b+1) pi) (repulsive comb)
        for i, kk in enumerate(ks):
            lo = lo_q + 1e-12 if b else 1e-9
            try:
                qa = brentq(lambda x: f(x, kk), lo, hi_q + 1e-12, xtol=1e-14)
            except ValueError:
                qa = hi_q
            E[i, b] = (qa / a) ** 2
    return ks, E


def plane_wave_bands_1d(V_of_x: Callable[[np.ndarray], np.ndarray], a: float = 1.0, n_pw: int = 41, nk: int = 51,
                        n_bands: int = 6) -> Tuple[np.ndarray, np.ndarray]:
    """Bands of ``-psi'' + V(x) psi = E psi`` (``hbar^2/2m = 1``) with ``V`` periodic of period ``a``, plane-wave expansion
    (Fourier coefficients from FFT of ``V`` on a fine grid). Returns ``(k, E)`` for ``k in [0, pi/a]``."""
    N = 8 * n_pw
    x = np.arange(N) * a / N
    Vk = np.fft.fft(V_of_x(x)) / N
    G = 2 * np.pi / a * (np.arange(n_pw) - n_pw // 2)
    idx = (np.arange(n_pw)[:, None] - np.arange(n_pw)[None, :])
    Vm = Vk[idx % N]
    ks = np.linspace(0, np.pi / a, nk)
    E = np.empty((nk, n_bands))
    for i, k in enumerate(ks):
        H = np.diag((k + G) ** 2) + Vm
        E[i] = np.linalg.eigvalsh((H + H.conj().T) / 2)[:n_bands]
    return ks, E


def photonic_crystal_bands_1d(eps_of_x: Callable[[np.ndarray], np.ndarray], a: float = 1.0, n_pw: int = 61,
                              nk: int = 51, n_bands: int = 6, polarization: str = "TE") -> Tuple[np.ndarray, np.ndarray]:
    """Photonic bands ``omega(k) a / (2 pi c)`` of a 1-D layered medium at *normal incidence* by plane-wave expansion.

    Both polarisations reduce at normal incidence to ``-d/dx (1/eps) ...``-type scalar problems: for ``E`` along a transverse axis
    ``-E'' = (omega/c)^2 eps(x) E`` (generalised eigenproblem with Toeplitz ``eps``, ``"TE"``); for ``H`` transverse
    ``-d/dx (1/eps dH/dx) = (omega/c)^2 H`` (``"TM"``, uses the inverse-dielectric Toeplitz matrix directly). Returns normalised
    frequencies ``a omega / (2 pi c)`` for ``k in [0, pi/a]``."""
    N = 8 * n_pw
    x = np.arange(N) * a / N
    eps = eps_of_x(x)
    G = 2 * np.pi / a * (np.arange(n_pw) - n_pw // 2)
    idx = (np.arange(n_pw)[:, None] - np.arange(n_pw)[None, :]) % N
    ks = np.linspace(0, np.pi / a, nk)
    out = np.empty((nk, n_bands))
    if polarization.upper() == "TE":
        Em = np.fft.fft(eps) / N
        Ee = Em[idx]
        for i, k in enumerate(ks):
            w2 = sla.eigh(np.diag((k + G) ** 2), Ee, eigvals_only=True)
            out[i] = np.sqrt(np.abs(w2[:n_bands])) * a / (2 * np.pi)
    else:
        Im = np.fft.fft(1.0 / eps) / N
        Ie = Im[idx]
        for i, k in enumerate(ks):
            kg = k + G
            H = (kg[:, None] * Ie * kg[None, :])
            w2 = np.linalg.eigvalsh((H + H.conj().T) / 2)
            out[i] = np.sqrt(np.abs(w2[:n_bands])) * a / (2 * np.pi)
    return ks, out


__all__ = [
    "TightBinding", "chain_1d", "ssh_chain", "graphene", "haldane_model", "qwz_model",
    "berry_curvature_fhs", "chern_number", "zak_phase", "winding_number_1d",
    "kronig_penney_bands", "plane_wave_bands_1d", "photonic_crystal_bands_1d",
]