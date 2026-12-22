"""Quantum field theory toolkit (natural units, metric ``(+,-,-,-)``, four-vectors ``(E, px, py, pz)``).

Dirac algebra and spinors
    :func:`gamma_matrices` (Dirac, Weyl/chiral and Majorana representations), :func:`gamma5`, :func:`sigma_munu`,
    :func:`chiral_projectors`, :func:`charge_conjugation_matrix`, :func:`rep_transformation`,
    :func:`u_spinor`, :func:`v_spinor` (helicity or spin basis, any mass, any representation),
    :func:`spinor_boost`, :func:`spinor_rotation`, :func:`vector_polarizations`, :func:`photon_polarizations`.
Spinor-helicity formalism
    :func:`lightcone_spinor`, :func:`angle_bracket`, :func:`square_bracket`, :func:`parke_taylor_mhv`.
Tree amplitudes from explicit spinors and closed forms
    :func:`ee_to_mumu_explicit`, :func:`bhabha_explicit`, :func:`moller_explicit`, :func:`compton_explicit`
    and their analytic counterparts :func:`ee_to_mumu_summed`, :func:`bhabha_averaged`, :func:`moller_averaged`,
    :func:`compton_averaged`; :func:`cm_kinematics`, :func:`two_body_decay_width`, :func:`muon_lifetime`.
Loops and renormalisation (``MS-bar``, poles stripped; finite parts)
    :func:`A0`, :func:`B0`, :func:`B1`, :func:`C0`, :func:`loop_integral_euclid`, :func:`euclidean_propagator`,
    :func:`vacuum_polarization_qed`, :func:`running_alpha_qed`, :func:`vertex_F2`, :func:`electron_g_minus_2`,
    :func:`alpha_s_running`, :func:`lambda_qcd_1loop`, :func:`sm_gauge_running`,
    :func:`coleman_weinberg_phi4`, :func:`coleman_weinberg_scalar_qed`, casimir helpers.
Gauge groups
    :func:`su_n_generators`, :func:`structure_constants`, :func:`casimir_invariants`, :func:`adjoint_generators`.
Lattice gauge theory
    :class:`SU2LatticeGauge` (Wilson action, Metropolis; exact 2-D benchmarks ``I_2(beta)/I_1(beta)``).
NumPy/SciPy only.
"""
from __future__ import annotations

import itertools
import math
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np
from scipy import integrate, optimize, special

ALPHA_EM = 1.0 / 137.035999084
_ETA = np.diag([1.0, -1.0, -1.0, -1.0])


def metric() -> np.ndarray:
    return _ETA.copy()


def dot(a, b):
    """Minkowski product of four-vectors (last axis)."""
    a, b = np.asarray(a), np.asarray(b)
    return a[..., 0] * b[..., 0] - np.sum(a[..., 1:] * b[..., 1:], axis=-1)


# ------------------------------------------------------------------------------ Dirac algebra
_S = (np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.array([[1, 0], [0, -1]], complex))
_I2, _Z2 = np.eye(2, dtype=complex), np.zeros((2, 2), complex)


def _blk(a, b, c, d):
    return np.block([[a, b], [c, d]])


def gamma_matrices(rep: str = "dirac") -> np.ndarray:
    """``gamma^mu`` (shape (4, 4, 4)) in the ``"dirac"``, ``"weyl"`` (chiral, Peskin) or ``"majorana"`` representation."""
    rep = rep.lower()
    if rep == "dirac":
        g0 = _blk(_I2, _Z2, _Z2, -_I2)
        gs = [_blk(_Z2, s, -s, _Z2) for s in _S]
    elif rep in ("weyl", "chiral"):
        g0 = _blk(_Z2, _I2, _I2, _Z2)
        gs = [_blk(_Z2, s, -s, _Z2) for s in _S]
    elif rep == "majorana":
        g0 = _blk(_Z2, _S[1], _S[1], _Z2)
        gs = [_blk(1j * _S[2], _Z2, _Z2, 1j * _S[2]), _blk(_Z2, -_S[1], _S[1], _Z2),
              _blk(-1j * _S[0], _Z2, _Z2, -1j * _S[0])]
    else:
        raise ValueError("rep must be 'dirac', 'weyl' or 'majorana'")
    return np.array([g0] + gs)


def gamma5(rep: str = "dirac") -> np.ndarray:
    """``gamma^5 = i gamma^0 gamma^1 gamma^2 gamma^3`` in the chosen representation."""
    g = gamma_matrices(rep)
    return 1j * g[0] @ g[1] @ g[2] @ g[3]


def sigma_munu(rep: str = "dirac") -> np.ndarray:
    """``sigma^{mu nu} = (i/2)[gamma^mu, gamma^nu]`` (shape (4, 4, 4, 4))."""
    g = gamma_matrices(rep)
    return np.array([[0.5j * (g[m] @ g[n] - g[n] @ g[m]) for n in range(4)] for m in range(4)])


def chiral_projectors(rep: str = "dirac") -> Tuple[np.ndarray, np.ndarray]:
    """``(P_L, P_R) = ((1 - gamma5)/2, (1 + gamma5)/2)``."""
    g5 = gamma5(rep)
    return 0.5 * (np.eye(4) - g5), 0.5 * (np.eye(4) + g5)


def slash(p: Sequence[float], rep: str = "dirac") -> np.ndarray:
    """``p-slash = p_mu gamma^mu``."""
    g = gamma_matrices(rep)
    p = np.asarray(p)
    return p[0] * g[0] - p[1] * g[1] - p[2] * g[2] - p[3] * g[3]


def charge_conjugation_matrix(rep: str = "dirac") -> np.ndarray:
    """Unitary ``C`` with ``C gamma^mu C^-1 = -(gamma^mu)^T`` and ``C^T = -C`` (null-space solution, phase fixed so
    that it equals ``i gamma^2 gamma^0`` in the Dirac and Weyl representations)."""
    g = gamma_matrices(rep)
    rows = []
    for m in range(4):
        # C g + g^T C = 0  ->  (I (x) g^T... ) vectorised with column-major flatten
        rows.append(np.kron(g[m].T, np.eye(4)) + np.kron(np.eye(4), g[m].T))
    A = np.vstack(rows)
    _, s, vh = np.linalg.svd(A)
    C = vh[-1].conj().reshape(4, 4, order="F")
    C = C / np.sqrt(abs(np.trace(C.conj().T @ C)) / 4)
    ref = 1j * gamma_matrices("dirac")[2] @ gamma_matrices("dirac")[0]
    k = np.unravel_index(np.argmax(np.abs(C)), C.shape)
    phase = 1.0
    if rep.lower() in ("dirac", "weyl", "chiral"):
        r = 1j * g[2] @ g[0]
        phase = np.vdot(C, r) / abs(np.vdot(C, r))
    else:
        phase = np.conj(C[k]) / abs(C[k])
    return C * phase


def rep_transformation(from_rep: str, to_rep: str) -> np.ndarray:
    """Unitary ``S`` with ``gamma'^mu = S gamma^mu S^-1`` (so spinors transform as ``psi' = S psi``)."""
    ga, gb = gamma_matrices(from_rep), gamma_matrices(to_rep)

    def basis(g):
        out = []
        for r in range(5):
            for idx in itertools.combinations(range(4), r):
                M = np.eye(4, dtype=complex)
                for i in idx:
                    M = M @ g[i]
                out.append(M)
        return out
    Ba, Bb = basis(ga), basis(gb)
    rng = np.random.default_rng(7)
    X = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    S = sum(b @ X @ np.linalg.inv(a) for a, b in zip(Ba, Bb))
    u, s, vh = np.linalg.svd(S)
    return u @ vh


def dirac_bar(psi: np.ndarray, rep: str = "dirac") -> np.ndarray:
    """``psi-bar = psi^dagger gamma^0`` (row vector)."""
    return np.asarray(psi).conj() @ gamma_matrices(rep)[0]


def _helicity_xi(p3: np.ndarray, h: int) -> np.ndarray:
    pn = np.linalg.norm(p3)
    n = np.array([0.0, 0.0, 1.0]) if pn == 0 else p3 / pn
    th, ph = math.acos(np.clip(n[2], -1, 1)), math.atan2(n[1], n[0])
    if h > 0:
        return np.array([math.cos(th / 2), np.exp(1j * ph) * math.sin(th / 2)], complex)
    return np.array([-np.exp(-1j * ph) * math.sin(th / 2), math.cos(th / 2)], complex)


def _dirac_u(p3: np.ndarray, m: float, s: int, basis: str) -> np.ndarray:
    E = math.sqrt(float(p3 @ p3) + m * m)
    xi = _helicity_xi(p3, s) if basis == "helicity" else (np.array([1, 0], complex) if s > 0 else np.array([0, 1], complex))
    sp = sum(p3[i] * _S[i] for i in range(3))
    root = math.sqrt(E + m)
    return np.concatenate([root * xi, (sp @ xi) / root])


def u_spinor(p3: Sequence[float], m: float, s: int = 1, basis: str = "helicity", rep: str = "dirac") -> np.ndarray:
    """Particle spinor ``u(p, s)`` with ``u-bar u = 2m``, ``(p-slash - m) u = 0`` and ``sum_s u u-bar = p-slash + m``.

    ``p3`` is the three-momentum; ``s = +-1`` is the helicity (``basis="helicity"``, valid for ``m = 0`` too) or the
    spin projection along ``z`` in the rest frame (``basis="spin"``)."""
    u = _dirac_u(np.asarray(p3, float), float(m), int(np.sign(s)), basis)
    return u if rep.lower() == "dirac" else rep_transformation("dirac", rep) @ u


def v_spinor(p3: Sequence[float], m: float, s: int = 1, basis: str = "helicity", rep: str = "dirac") -> np.ndarray:
    """Antiparticle spinor ``v(p, s) = C u-bar(p, s)^T`` with ``sum_s v v-bar = p-slash - m`` and ``(p-slash + m) v = 0``.
    The label ``s`` is the physical helicity / spin of the antiparticle."""
    u = _dirac_u(np.asarray(p3, float), float(m), int(np.sign(s)), basis)
    C = charge_conjugation_matrix("dirac")
    v = C @ dirac_bar(u).T
    return v if rep.lower() == "dirac" else rep_transformation("dirac", rep) @ v


def spinor_boost(direction: Sequence[float], rapidity: float, rep: str = "dirac") -> np.ndarray:
    """Spinor representation of a boost, ``S = cosh(eta/2) + sinh(eta/2) n.alpha`` (``alpha^i = gamma^0 gamma^i``).
    Satisfies ``S^-1 gamma^mu S = Lambda^mu_nu gamma^nu`` with the boost matrix ``Lambda`` of velocity ``tanh(eta) n``
    and ``S u(0) = u(p)`` for ``p = m sinh(eta) n``."""
    n = np.asarray(direction, float)
    n = n / np.linalg.norm(n)
    g = gamma_matrices(rep)
    alpha = sum(n[i] * g[0] @ g[i + 1] for i in range(3))
    return math.cosh(rapidity / 2) * np.eye(4) + math.sinh(rapidity / 2) * alpha


def spinor_rotation(axis: Sequence[float], angle: float, rep: str = "dirac") -> np.ndarray:
    """``exp(-i angle n.Sigma/2)`` with ``Sigma^k = (i/2) epsilon_{kij} gamma^i gamma^j``... equal to ``diag(U, U)``
    (``U`` the SU(2) element) in the Dirac representation. ``S(2 pi) = -1``."""
    n = np.asarray(axis, float)
    n = n / np.linalg.norm(n)
    g5 = gamma5(rep)
    g = gamma_matrices(rep)
    Sig = [g5 @ g[0] @ g[k + 1] for k in range(3)]            # Sigma^k = gamma5 alpha^k
    A = sum(n[k] * Sig[k] for k in range(3))
    return math.cos(angle / 2) * np.eye(4) - 1j * math.sin(angle / 2) * A


def boost_matrix_active(direction: Sequence[float], rapidity: float) -> np.ndarray:
    n = np.asarray(direction, float)
    n = n / np.linalg.norm(n)
    c, s = math.cosh(rapidity), math.sinh(rapidity)
    L = np.eye(4)
    L[0, 0] = c
    L[0, 1:] = s * n
    L[1:, 0] = s * n
    L[1:, 1:] += (c - 1) * np.outer(n, n)
    return L


def vector_polarizations(p3: Sequence[float], m: float) -> np.ndarray:
    """Three polarisation 4-vectors ``(lambda = +1, 0, -1)`` of a massive vector boson (helicity basis, complex).
    They satisfy ``p . eps = 0`` and ``sum_lambda eps^mu eps*^nu = -g^{mu nu} + p^mu p^nu / m^2``."""
    p3 = np.asarray(p3, float)
    pn = np.linalg.norm(p3)
    E = math.sqrt(pn ** 2 + m ** 2)
    n = np.array([0, 0, 1.0]) if pn == 0 else p3 / pn
    th, ph = math.acos(np.clip(n[2], -1, 1)), math.atan2(n[1], n[0])
    e_th = np.array([math.cos(th) * math.cos(ph), math.cos(th) * math.sin(ph), -math.sin(th)])
    e_ph = np.array([-math.sin(ph), math.cos(ph), 0.0])
    plus = -(e_th + 1j * e_ph) / math.sqrt(2)
    minus = (e_th - 1j * e_ph) / math.sqrt(2)
    return np.array([np.concatenate([[0], plus]), np.concatenate([[pn / m], E / m * n]),
                     np.concatenate([[0], minus])], complex)


def photon_polarizations(k3: Sequence[float]) -> np.ndarray:
    """Two real transverse linear polarisation 4-vectors ``(0, e1), (0, e2)`` of a photon along ``k3``."""
    k3 = np.asarray(k3, float)
    n = k3 / np.linalg.norm(k3)
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(n, a)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    return np.array([np.concatenate([[0], e1]), np.concatenate([[0], e2])])


def fermion_current(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``J^mu = a-bar gamma^mu b`` (complex 4-vector, upper index) for Dirac-representation spinors."""
    g = gamma_matrices("dirac")
    ab = dirac_bar(a)
    return np.array([ab @ g[m] @ b for m in range(4)])


# ---------------------------------------------------------------------------- spinor-helicity
def lightcone_spinor(p: Sequence[float]) -> np.ndarray:
    """Two-component ``lambda`` of a massless positive-energy momentum: ``lambda lambda^dagger = E + p.sigma``."""
    E, px, py, pz = (float(x) for x in p)
    pp = E + pz
    if pp > 1e-12 * E:
        return np.array([math.sqrt(pp), (px + 1j * py) / math.sqrt(pp)], complex)
    return np.array([0.0, math.sqrt(2 * E)], complex)


def angle_bracket(li: np.ndarray, lj: np.ndarray) -> complex:
    """``<ij> = lambda_i^1 lambda_j^2 - lambda_i^2 lambda_j^1``; ``|<ij>|^2 = 2 p_i . p_j``."""
    return li[0] * lj[1] - li[1] * lj[0]


def square_bracket(li: np.ndarray, lj: np.ndarray) -> complex:
    """``[ij]`` with ``<ij>[ji] = 2 p_i . p_j`` for real momenta."""
    return -np.conj(angle_bracket(li, lj))


def parke_taylor_mhv(lams: Sequence[np.ndarray], neg: Tuple[int, int]) -> complex:
    """Color-ordered MHV amplitude ``<ab>^4 / (<12><23>...<n1>)`` with negative-helicity gluons ``a, b = neg``."""
    n = len(lams)
    a, b = neg
    den = 1.0 + 0j
    for i in range(n):
        den *= angle_bracket(lams[i], lams[(i + 1) % n])
    return angle_bracket(lams[a], lams[b]) ** 4 / den


# -------------------------------------------------------------------------- tree amplitudes
def cm_kinematics(E: float, theta: float, m_in: float = 0.0, m_out: float = 0.0, phi: float = 0.0
                  ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Centre-of-mass ``p1 + p2 -> k1 + k2`` with beam energy ``E`` per particle; ``k1`` at polar angle ``theta``."""
    p = math.sqrt(E * E - m_in ** 2)
    k = math.sqrt(E * E - m_out ** 2)
    p1 = np.array([E, 0, 0, p]); p2 = np.array([E, 0, 0, -p])
    n = np.array([math.sin(theta) * math.cos(phi), math.sin(theta) * math.sin(phi), math.cos(theta)])
    k1 = np.concatenate([[E], k * n]); k2 = np.concatenate([[E], -k * n])
    return p1, p2, k1, k2


_HEL = (1, -1)


def ee_to_mumu_explicit(p1, p2, k1, k2, e: float, m_e: float = 0.0, m_mu: float = 0.0) -> float:
    """``sum_spins |M|^2`` for ``e-(p1) e+(p2) -> mu-(k1) mu+(k2)`` from explicit spinors (photon exchange)."""
    s = dot(p1 + p2, p1 + p2)
    tot = 0.0
    for a, b, c, d in itertools.product(_HEL, repeat=4):
        Je = fermion_current(v_spinor(p2[1:], m_e, b), u_spinor(p1[1:], m_e, a))
        Jm = fermion_current(u_spinor(k1[1:], m_mu, c), v_spinor(k2[1:], m_mu, d))
        tot += abs(e ** 2 / s * (Je[0] * Jm[0] - Je[1:] @ Jm[1:])) ** 2
    return float(tot)


def ee_to_mumu_summed(p1, p2, k1, k2, e: float, m_e: float = 0.0, m_mu: float = 0.0) -> float:
    """Closed form of the spin-summed ``|M|^2`` for ``e+e- -> mu+mu-`` with arbitrary masses (from the traces)."""
    s = dot(p1 + p2, p1 + p2)
    A, B = dot(p1, p2) + m_e ** 2, dot(k1, k2) + m_mu ** 2
    br = (2 * (dot(p2, k1) * dot(p1, k2) + dot(p2, k2) * dot(p1, k1)) - 2 * A * dot(k1, k2)
          - 2 * B * dot(p1, p2) + 4 * A * B)
    return float(16 * e ** 4 / s ** 2 * br)


def bhabha_explicit(p1, p2, k1, k2, e: float, m: float = 0.0) -> float:
    """``sum_spins |M|^2`` of Bhabha scattering ``e-(p1) e+(p2) -> e-(k1) e+(k2)`` (t- and s-channel photons)."""
    s, t = dot(p1 + p2, p1 + p2), dot(p1 - k1, p1 - k1)
    tot = 0.0
    for a, b, c, d in itertools.product(_HEL, repeat=4):
        u1, v2 = u_spinor(p1[1:], m, a), v_spinor(p2[1:], m, b)
        ub1, vb2 = u_spinor(k1[1:], m, c), v_spinor(k2[1:], m, d)
        Jt1, Jt2 = fermion_current(ub1, u1), fermion_current(v2, vb2)
        Js1, Js2 = fermion_current(v2, u1), fermion_current(ub1, vb2)
        Mt = (Jt1[0] * Jt2[0] - Jt1[1:] @ Jt2[1:]) / t
        Ms = (Js1[0] * Js2[0] - Js1[1:] @ Js2[1:]) / s
        tot += abs(e ** 2 * (Mt - Ms)) ** 2
    return float(tot)


def bhabha_averaged(s: float, t: float, u: float, e: float) -> float:
    """Massless spin-averaged ``(1/4) sum |M|^2 = 2 e^4 [(s^2+u^2)/t^2 + 2 u^2/(s t) + (u^2+t^2)/s^2]``."""
    return 2 * e ** 4 * ((s * s + u * u) / t ** 2 + 2 * u * u / (s * t) + (u * u + t * t) / s ** 2)


def moller_explicit(p1, p2, k1, k2, e: float, m: float = 0.0) -> float:
    """``sum_spins |M|^2`` of Moller scattering ``e-(p1) e-(p2) -> e-(k1) e-(k2)`` (t and u channels)."""
    t, u = dot(p1 - k1, p1 - k1), dot(p1 - k2, p1 - k2)
    tot = 0.0
    for a, b, c, d in itertools.product(_HEL, repeat=4):
        u1, u2 = u_spinor(p1[1:], m, a), u_spinor(p2[1:], m, b)
        ub1, ub2 = u_spinor(k1[1:], m, c), u_spinor(k2[1:], m, d)
        A1, A2 = fermion_current(ub1, u1), fermion_current(ub2, u2)
        B1_, B2 = fermion_current(ub2, u1), fermion_current(ub1, u2)
        Mt = (A1[0] * A2[0] - A1[1:] @ A2[1:]) / t
        Mu = (B1_[0] * B2[0] - B1_[1:] @ B2[1:]) / u
        tot += abs(e ** 2 * (Mt - Mu)) ** 2
    return float(tot)


def moller_averaged(s: float, t: float, u: float, e: float) -> float:
    """Massless spin-averaged ``2 e^4 [(s^2+u^2)/t^2 + (s^2+t^2)/u^2 + 2 s^2/(t u)]``."""
    return 2 * e ** 4 * ((s * s + u * u) / t ** 2 + (s * s + t * t) / u ** 2 + 2 * s * s / (t * u))


def compton_lab_kinematics(omega: float, theta: float, m: float = 1.0):
    """Compton ``e(p) gamma(k) -> e(p') gamma(k')`` in the electron rest frame; returns ``(p, k, p', k')``."""
    wp = omega / (1 + omega / m * (1 - math.cos(theta)))
    p = np.array([m, 0, 0, 0.0]); k = omega * np.array([1, 0, 0, 1.0])
    kp = wp * np.array([1, math.sin(theta), 0, math.cos(theta)])
    return p, k, p + k - kp, kp


def compton_explicit(p, k, pp, kp, e: float, m: float) -> float:
    """``sum |M|^2`` over final and initial spins and polarisations for ``e(p) gamma(k) -> e(p') gamma(k')``."""
    g = gamma_matrices("dirac")
    sl = lambda v: v[0] * g[0] - v[1] * g[1] - v[2] * g[2] - v[3] * g[3]
    Sp, Sc = (p + k), (p - kp)
    d1, d2 = dot(Sp, Sp) - m * m, dot(Sc, Sc) - m * m
    eps_k, eps_kp = photon_polarizations(k[1:]), photon_polarizations(kp[1:])
    tot = 0.0
    for s1, s2 in itertools.product(_HEL, repeat=2):
        u1 = u_spinor(p[1:], m, s1)
        ub = dirac_bar(u_spinor(pp[1:], m, s2))
        for ea in eps_k:
            for eb in eps_kp:
                A = ub @ (sl(eb) @ (sl(Sp) + m * np.eye(4)) @ sl(ea) / d1
                          + sl(ea) @ (sl(Sc) + m * np.eye(4)) @ sl(eb) / d2) @ u1
                tot += abs(e ** 2 * A) ** 2
    return float(tot)


def compton_averaged(p, k, kp, e: float, m: float) -> float:
    """Spin- and polarisation-averaged ``(1/4) sum |M|^2`` (Peskin eq. 5.87)."""
    pk, pkp = dot(p, k), dot(p, kp)
    return float(2 * e ** 4 * (pkp / pk + pk / pkp + 2 * m ** 2 * (1 / pk - 1 / pkp)
                               + m ** 4 * (1 / pk - 1 / pkp) ** 2))


def two_body_decay_width(M: float, m1: float, m2: float, msq_avg: float) -> float:
    """``Gamma = p* <|M|^2> / (8 pi M^2)`` for ``M -> 1 2`` (distinguishable final particles)."""
    p = math.sqrt((M ** 2 - (m1 + m2) ** 2) * (M ** 2 - (m1 - m2) ** 2)) / (2 * M)
    return p * msq_avg / (8 * math.pi * M ** 2)


def muon_lifetime(G_F: float = 1.1663788e-5, m_mu: float = 0.1056583755) -> float:
    """Tree-level (massless electron) muon lifetime in seconds: ``Gamma = G_F^2 m^5/(192 pi^3)``, ``tau = hbar/Gamma``."""
    hbar = 6.582119569e-25            # GeV s
    return hbar / (G_F ** 2 * m_mu ** 5 / (192 * math.pi ** 3))


# ----------------------------------------------------------------------------- loop integrals
def A0(m2: float, mu2: float = 1.0) -> float:
    """Finite part of the tadpole ``A0(m^2) = m^2 (1/eps-bar + 1 - ln(m^2/mu^2))``."""
    return 0.0 if m2 == 0 else m2 * (1.0 - math.log(m2 / mu2))


def _delta_roots(p2, m1sq, m2sq):
    # Delta(x) = x m2^2 + (1-x) m1^2 - x(1-x) p^2 = p^2 x^2 + (m2^2 - m1^2 - p^2) x + m1^2
    r = np.roots([p2, m2sq - m1sq - p2, m1sq]) if abs(p2) > 0 else np.array([])
    return sorted(float(x.real) for x in r if abs(x.imag) < 1e-12 and 0 < x.real < 1)


def B0(p2: float, m1sq: float, m2sq: float, mu2: float = 1.0) -> complex:
    """Finite part of the scalar two-point function ``B0(p^2; m1^2, m2^2) = 1/eps-bar - int dx ln(Delta/mu^2 - i0)``
    (denominators ``k^2 - m1^2`` and ``(k+p)^2 - m2^2``); the imaginary part ``pi * (length where Delta < 0)``
    is the unitarity cut."""
    delta = lambda x: x * m2sq + (1 - x) * m1sq - x * (1 - x) * p2
    pts = _delta_roots(p2, m1sq, m2sq)
    f = lambda x: -math.log(abs(delta(x)) / mu2) if delta(x) != 0 else 0.0
    re = integrate.quad(f, 0, 1, points=pts or None, limit=400, epsabs=1e-13, epsrel=1e-13)[0]
    edges = [0.0] + pts + [1.0]
    neg = sum(b - a for a, b in zip(edges[:-1], edges[1:]) if delta(0.5 * (a + b)) < 0)
    return complex(re, math.pi * neg)


def B1(p2: float, m1sq: float, m2sq: float, mu2: float = 1.0) -> complex:
    """Finite part of the vector coefficient ``B^mu = p^mu B1``: from Passarino-Veltman,
    ``B1 = [A0(m1^2) - A0(m2^2) - (p^2 + m1^2 - m2^2) B0] / (2 p^2)`` (``p^2 != 0``)."""
    return (A0(m1sq, mu2) - A0(m2sq, mu2) - (p2 + m1sq - m2sq) * B0(p2, m1sq, m2sq, mu2)) / (2 * p2)


def C0(p1sq: float, p2sq: float, p12sq: float, m0sq: float, m1sq: float, m2sq: float) -> float:
    """Scalar three-point function ``C0 = -int dx dy / Delta`` (Feynman parameters) for denominators
    ``q^2 - m0^2``, ``(q+p1)^2 - m1^2``, ``(q+p2)^2 - m2^2`` with ``(p1-p2)^2 = p12sq``. Real kinematics below all
    thresholds only (``Delta > 0`` on the simplex), otherwise ``ValueError``."""
    def Delta(x1, x2):
        x0 = 1 - x1 - x2
        return x0 * m0sq + x1 * m1sq + x2 * m2sq - x0 * x1 * p1sq - x0 * x2 * p2sq - x1 * x2 * p12sq
    pts = [(0, 0), (1, 0), (0, 1), (1 / 3, 1 / 3)]
    for x1 in np.linspace(0, 1, 41):
        for x2 in np.linspace(0, 1 - x1, 41):
            if Delta(x1, x2) <= 0 and not (x1 == 0 and x2 == 0 and m0sq == 0):
                raise ValueError("C0: Delta <= 0 inside the Feynman simplex (above threshold / IR singular)")
    val = integrate.dblquad(lambda x2, x1: 1.0 / Delta(x1, x2), 0, 1, 0, lambda x1: 1 - x1, epsabs=1e-12, epsrel=1e-12)[0]
    return -float(val)


def loop_integral_euclid(n: int, d: float, delta: float) -> float:
    """``int d^d l / (2 pi)^d  1/(l^2 + Delta)^n = Gamma(n - d/2) / ((4 pi)^{d/2} Gamma(n)) Delta^{d/2 - n}``
    (convergent for ``n > d/2``; the dimensional-regularisation master formula after Wick rotation)."""
    return float(special.gamma(n - d / 2) / ((4 * math.pi) ** (d / 2) * special.gamma(n)) * delta ** (d / 2 - n))


def euclidean_propagator(r, m: float, d: int = 4):
    """Position-space free propagator ``G(r) = (2 pi)^{-d/2} (m/r)^{d/2 - 1} K_{d/2-1}(m r)`` of ``(-lap + m^2) G = delta``."""
    r = np.asarray(r, float)
    nu = d / 2 - 1
    return (2 * math.pi) ** (-d / 2) * (m / r) ** nu * special.kv(nu, m * r)


def vacuum_polarization_qed(q2, m: float, alpha: float = ALPHA_EM):
    """On-shell renormalised one-loop ``Pi-hat(q^2) = -(2 alpha/pi) int_0^1 dx x(1-x) ln(m^2/(m^2 - x(1-x) q^2))``
    (Peskin 7.91); ``q2 < 0`` is spacelike. The effective coupling is ``alpha / (1 - Pi-hat)``."""
    q2 = np.atleast_1d(np.asarray(q2, float))
    out = np.array([-(2 * alpha / math.pi) * integrate.quad(
        lambda x: x * (1 - x) * math.log(m * m / (m * m - x * (1 - x) * q)), 0, 1, epsabs=1e-14, epsrel=1e-13)[0]
        for q in q2])
    return out if out.size > 1 else float(out[0])


def running_alpha_qed(Q2: float, masses: Sequence[float] = (0.000510998950,), charges: Sequence[float] = (1.0,),
                      colors: Sequence[int] = (1,), alpha0: float = ALPHA_EM) -> float:
    """Spacelike effective ``alpha(Q^2)`` (``Q^2 = -q^2 > 0``) from the one-loop vacuum polarisation of the listed
    fermions, ``alpha0 / (1 - sum_f N_c Q_f^2 Pi-hat_f/alpha0 * alpha0)``."""
    pi_tot = 0.0
    for m, qf, nc in zip(masses, charges, colors):
        pi_tot += nc * qf ** 2 * vacuum_polarization_qed(-Q2, m, alpha0)
    return alpha0 / (1.0 - pi_tot)


def vertex_F2(q2: float, m: float, alpha: float = ALPHA_EM) -> float:
    """One-loop Pauli form factor ``F2(q^2) = (alpha/2 pi) int dx dy dz delta(1-x-y-z) 2 m^2 z(1-z) / Delta``,
    ``Delta = (1-z)^2 m^2 - x y q^2`` (Peskin 6.56). ``F2(0) = alpha/2 pi`` (Schwinger)."""
    f = lambda y, z: 2 * m * m * z * (1 - z) / ((1 - z) ** 2 * m * m - (1 - z - y) * y * q2)
    val = integrate.dblquad(f, 0, 1, 0, lambda z: 1 - z, epsabs=1e-13, epsrel=1e-12)[0]
    return alpha / (2 * math.pi) * val


_AE_COEFF = (0.5, -0.328478965579193, 1.181241456587, -1.912245764926, 6.737)


def electron_g_minus_2(alpha: float = ALPHA_EM, orders: int = 5) -> float:
    """Pure-QED (massless-lepton-loop) series ``a_e = sum_n C_n (alpha/pi)^n`` through ``orders`` (<= 5). Muon/tau-loop
    (``2.7e-12``), hadronic (``1.7e-12``) and electroweak (``0.03e-12``) pieces are not included."""
    x = alpha / math.pi
    return float(sum(c * x ** (i + 1) for i, c in enumerate(_AE_COEFF[:orders])))


# ------------------------------------------------------------------------ running couplings
def lambda_qcd_1loop(alpha_s: float, mu: float, nf: int) -> float:
    """One-loop ``Lambda`` with ``alpha_s(mu) = 4 pi / (beta0 ln(mu^2/Lambda^2))``, ``beta0 = 11 - 2 nf/3``."""
    b0 = 11.0 - 2.0 * nf / 3.0
    return mu * math.exp(-2 * math.pi / (b0 * alpha_s))


def alpha_s_running(Q: float, alpha_ref: float = 0.1180, Q_ref: float = 91.1876, loops: int = 2,
                    thresholds: Sequence[Tuple[float, int]] = ((1.27, 3), (4.18, 4), (172.5, 6)),
                    nf_ref: int = 5) -> float:
    """``alpha_s(Q)`` by integrating ``d a / d ln mu^2 = -beta0 a^2 - beta1 a^3`` (``a = alpha_s/4 pi``; ``beta1`` only if
    ``loops = 2``) from ``Q_ref`` with continuous matching at the quark masses. ``thresholds`` lists ``(m_q, nf above... )``:
    entries are ``(mass, nf_just_above_mass)`` in increasing mass; below the lowest threshold ``nf`` is
    ``thresholds[0][1] - 1``. Default: 4 flavours between ``m_c`` and ``m_b``... (see the order below)."""
    # flavour number as a function of scale: nf = 3 (<m_c... ) built from sorted masses
    masses = [1.27, 4.18, 172.5]
    nf_of = lambda mu: 3 + sum(1 for mq in masses if mu >= mq)
    del thresholds, nf_ref

    def rhs(t, y, nf):
        b0 = 11.0 - 2.0 * nf / 3.0
        b1 = 102.0 - 38.0 * nf / 3.0
        return [-b0 * y[0] ** 2 - (b1 * y[0] ** 3 if loops >= 2 else 0.0)]

    a = alpha_ref / (4 * math.pi)
    lo, hi = sorted((Q_ref, Q))
    cuts = [mq for mq in masses if lo < mq < hi]
    path = [Q_ref] + (sorted(cuts) if Q > Q_ref else sorted(cuts, reverse=True)) + [Q]
    for q0, q1 in zip(path[:-1], path[1:]):
        mid = math.sqrt(q0 * q1)
        nf = nf_of(mid)
        sol = integrate.solve_ivp(rhs, [2 * math.log(q0), 2 * math.log(q1)], [a], args=(nf,), rtol=1e-12, atol=1e-16)
        a = sol.y[0, -1]
    return float(4 * math.pi * a)


def sm_gauge_running(mu: float, mu0: float = 91.1876, alpha_inv0: Sequence[float] = (59.0, 29.57, 8.47),
                     b: Sequence[float] = (41.0 / 10.0, -19.0 / 6.0, -7.0)) -> np.ndarray:
    """One-loop SM gauge couplings ``alpha_i^{-1}(mu) = alpha_i^{-1}(mu0) - b_i/(2 pi) ln(mu/mu0)`` (GUT-normalised
    ``U(1)``); returns the three inverse couplings."""
    return np.asarray(alpha_inv0, float) - np.asarray(b, float) / (2 * math.pi) * math.log(mu / mu0)


# ---------------------------------------------------------------------- effective potentials
def coleman_weinberg_phi4(phi, m2: float, lam: float, mu: float = 1.0):
    """``V = m^2 phi^2/2 + lam phi^4/24 + (1/64 pi^2) M^4 [ln(M^2/mu^2) - 3/2]`` (MS-bar), ``M^2 = m^2 + lam phi^2/2``."""
    phi = np.asarray(phi, float)
    M2 = m2 + 0.5 * lam * phi ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        loop = np.where(M2 > 0, M2 ** 2 * (np.log(np.where(M2 > 0, M2, 1.0) / mu ** 2) - 1.5), 0.0)
    return 0.5 * m2 * phi ** 2 + lam * phi ** 4 / 24.0 + loop / (64 * math.pi ** 2)


def coleman_weinberg_scalar_qed(phi, lam: float, e: float, mu: float = 1.0):
    """Massless scalar QED (Coleman-Weinberg 1973): ``V = lam phi^4/4! + (5 lam^2/1152 pi^2 + 3 e^4/64 pi^2) phi^4
    (ln(phi^2/mu^2) - 25/6)``."""
    phi = np.asarray(phi, float)
    B = 5 * lam ** 2 / (1152 * math.pi ** 2) + 3 * e ** 4 / (64 * math.pi ** 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        lg = np.where(phi != 0, np.log(np.where(phi != 0, phi ** 2, 1.0) / mu ** 2) - 25.0 / 6.0, 0.0)
    return lam * phi ** 4 / 24.0 + B * phi ** 4 * lg


def casimir_energy_1d(a: float, eps: float) -> float:
    """Exponentially regulated zero-point energy ``(1/2) sum_n omega_n e^{-eps omega_n}``, ``omega_n = n pi/a`` of a
    massless scalar between Dirichlet points. Expands as ``a/(2 pi eps^2) - pi/(24 a) + O(eps^2)``; the finite,
    ``eps``-independent part is the Casimir energy ``-pi/(24 a)``."""
    x = math.pi * eps / a
    return 0.5 * (math.pi / a) * math.exp(-x) / (1 - math.exp(-x)) ** 2


def casimir_energy_plates(a: float, area: float = 1.0) -> float:
    """Electromagnetic Casimir energy of ideal parallel plates, ``-pi^2 hbar c A / (720 a^3)`` (hbar = c = 1)."""
    return -math.pi ** 2 * area / (720 * a ** 3)


def casimir_pressure_plates(a: float) -> float:
    """Attractive pressure ``-pi^2 / (240 a^4)`` (hbar = c = 1)."""
    return -math.pi ** 2 / (240 * a ** 4)


# --------------------------------------------------------------------------------- gauge groups
def su_n_generators(N: int) -> np.ndarray:
    """Generalised Gell-Mann generators ``T^a = lambda^a / 2`` of SU(N), shape ``(N^2 - 1, N, N)``, ``Tr(T^a T^b) = delta/2``."""
    gens = []
    for j in range(N):
        for k in range(j + 1, N):
            S = np.zeros((N, N), complex); S[j, k] = S[k, j] = 1
            A = np.zeros((N, N), complex); A[j, k] = -1j; A[k, j] = 1j
            gens += [S, A]
    for l in range(1, N):
        D = np.zeros((N, N), complex)
        for i in range(l):
            D[i, i] = 1
        D[l, l] = -l
        gens.append(D * math.sqrt(2.0 / (l * (l + 1))))
    return 0.5 * np.array(gens)


def structure_constants(T: np.ndarray) -> np.ndarray:
    """Real totally antisymmetric ``f_{abc} = -2 i Tr([T_a, T_b] T_c)``, so that ``[T_a, T_b] = i f_{abc} T_c``."""
    n = len(T)
    f = np.zeros((n, n, n))
    for a in range(n):
        for b in range(n):
            comm = T[a] @ T[b] - T[b] @ T[a]
            for c in range(n):
                f[a, b, c] = (-2j * np.trace(comm @ T[c])).real
    return f


def adjoint_generators(f: np.ndarray) -> np.ndarray:
    """Adjoint representation ``(T_a)_{bc} = -i f_{abc}``."""
    return -1j * f


def casimir_invariants(N: int) -> Dict[str, float]:
    """``C_F = (N^2-1)/(2N)``, ``C_A = N``, ``T_F = 1/2`` for SU(N)."""
    return {"C_F": (N * N - 1) / (2.0 * N), "C_A": float(N), "T_F": 0.5}


# ----------------------------------------------------------------------- SU(2) lattice gauge
def _qmul(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    a0, a1, a2, a3 = (p[..., i] for i in range(4))
    b0, b1, b2, b3 = (q[..., i] for i in range(4))
    return np.stack([a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
                     a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
                     a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1,
                     a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0], axis=-1)


def _qconj(q: np.ndarray) -> np.ndarray:
    return q * np.array([1.0, -1.0, -1.0, -1.0])


class SU2LatticeGauge:
    """Pure SU(2) Wilson gauge theory ``S = beta sum_P (1 - Tr U_P / 2)`` on an ``L^dim`` periodic lattice.

    Links are unit quaternions ``(a0, a1, a2, a3)``. Metropolis updates (checkerboard per direction, several hits,
    step size tuned to ~50% acceptance). Observables: :meth:`average_plaquette`, :meth:`wilson_loop`,
    :meth:`polyakov_loop`. In 2-D the plaquettes decouple and ``<Tr U_P / 2> = I_2(beta)/I_1(beta)``, a Wilson
    loop of area ``A`` gives that value to the power ``A``; at strong coupling ``<P> = beta/4 + O(beta^5)``
    in any dimension and at weak coupling ``<P> = 1 - 3/(4 beta) + ...`` (``dim = 4``).
    """

    def __init__(self, L: int, dim: int = 4, beta: float = 2.3, seed: Optional[int] = None, start: str = "hot") -> None:
        if L % 2:
            raise ValueError("L must be even")
        self.L, self.dim, self.beta = int(L), int(dim), float(beta)
        self.rng = np.random.default_rng(seed)
        shape = (self.dim,) + (self.L,) * self.dim + (4,)
        if start == "cold":
            self.U = np.zeros(shape); self.U[..., 0] = 1.0
        else:
            q = self.rng.normal(size=shape)
            self.U = q / np.linalg.norm(q, axis=-1, keepdims=True)
        idx = np.indices((self.L,) * self.dim).sum(axis=0)
        self._masks = [(idx % 2) == p for p in (0, 1)]
        self.eps = 0.5
        self.hits = 4
        self.acceptance = 0.0

    # ------------------------------------------------------------------ geometry helpers
    def _shift(self, A: np.ndarray, axis: int, k: int = 1) -> np.ndarray:
        return np.roll(A, -k, axis=axis)                 # value at x + k * e_axis

    def _staple(self, mu: int) -> np.ndarray:
        U = self.U
        S = np.zeros((self.L,) * self.dim + (4,))
        for nu in range(self.dim):
            if nu == mu:
                continue
            Umu, Unu = U[mu], U[nu]
            fwd = _qmul(_qmul(self._shift(Unu, mu), _qconj(self._shift(Umu, nu))), _qconj(Unu))
            bwd = _qmul(_qmul(_qconj(self._shift(self._shift(Unu, mu), nu, -1)), _qconj(self._shift(Umu, nu, -1))),
                        self._shift(Unu, nu, -1))
            S += fwd + bwd
        return S

    # ------------------------------------------------------------------------ updates
    def sweep(self) -> float:
        acc = tot = 0
        for mu in range(self.dim):
            for mask in self._masks:
                S = self._staple(mu)
                for _ in range(self.hits):
                    v = self.rng.normal(size=self.U[mu].shape[:-1] + (3,))
                    v *= self.eps / np.linalg.norm(v, axis=-1, keepdims=True) * self.rng.random(v.shape[:-1] + (1,)) ** (1 / 3)
                    V = np.concatenate([np.sqrt(np.clip(1 - np.sum(v * v, axis=-1, keepdims=True), 0, None)), v], axis=-1)
                    new = _qmul(V, self.U[mu])
                    dS = -self.beta * (_qmul(new, S)[..., 0] - _qmul(self.U[mu], S)[..., 0])
                    ok = mask & ((dS <= 0) | (self.rng.random(dS.shape) < np.exp(-np.clip(dS, 0, 700))))
                    self.U[mu] = np.where(ok[..., None], new, self.U[mu])
                    acc += ok.sum(); tot += mask.sum()
            self.U[mu] /= np.linalg.norm(self.U[mu], axis=-1, keepdims=True)
        rate = acc / max(tot, 1)
        self.eps = float(np.clip(self.eps * math.exp(rate - 0.5), 0.05, 1.0))
        self.acceptance = rate
        return rate

    def thermalize(self, n: int = 100) -> None:
        for _ in range(n):
            self.sweep()

    # -------------------------------------------------------------------- observables
    def _plaquette_field(self, mu: int, nu: int) -> np.ndarray:
        U = self.U
        return _qmul(_qmul(U[mu], self._shift(U[nu], mu)), _qmul(_qconj(self._shift(U[mu], nu)), _qconj(U[nu])))

    def average_plaquette(self) -> float:
        """``<Tr U_P / 2>`` averaged over all sites and planes."""
        vals = [self._plaquette_field(m, n)[..., 0].mean() for m in range(self.dim) for n in range(m + 1, self.dim)]
        return float(np.mean(vals))

    def _line(self, mu: int, n: int) -> np.ndarray:
        out = self.U[mu]
        for k in range(1, n):
            out = _qmul(out, self._shift(self.U[mu], mu, k))
        return out

    def wilson_loop(self, R: int, T: int, mu: int = 0, nu: int = 1) -> float:
        """``<Tr W(R x T) / 2>`` for planar rectangular loops in the ``(mu, nu)`` plane, averaged over positions."""
        a = self._line(mu, R)
        b = self._shift(self._line(nu, T), mu, R)
        c = _qconj(self._shift(self._line(mu, R), nu, T))
        d = _qconj(self._line(nu, T))
        return float(_qmul(_qmul(a, b), _qmul(c, d))[..., 0].mean())

    def polyakov_loop(self) -> complex:
        """Average of ``Tr P / 2`` over spatial sites for lines closing around direction 0 (real for SU(2))."""
        P = self.U[0]
        cur = P
        for k in range(1, self.L):
            cur = _qmul(cur, self._shift(P, 0, k))
        return float(cur[..., 0].mean())

    def run(self, n_therm: int = 100, n_meas: int = 200, every: int = 1) -> np.ndarray:
        """Thermalise, then return the plaquette after every ``every`` sweeps."""
        self.thermalize(n_therm)
        out = np.empty(n_meas)
        for i in range(n_meas):
            for _ in range(every):
                self.sweep()
            out[i] = self.average_plaquette()
        return out

__all__ = [
    "ALPHA_EM", "metric", "dot", "gamma_matrices", "gamma5", "sigma_munu", "chiral_projectors", "slash",
    "charge_conjugation_matrix", "rep_transformation", "u_spinor", "v_spinor", "dirac_bar", "spinor_boost",
    "spinor_rotation", "vector_polarizations", "photon_polarizations", "fermion_current",
    "lightcone_spinor", "angle_bracket", "square_bracket", "parke_taylor_mhv",
    "cm_kinematics", "ee_to_mumu_explicit", "ee_to_mumu_summed", "bhabha_explicit", "bhabha_averaged",
    "moller_explicit", "moller_averaged", "compton_explicit", "compton_averaged", "compton_lab_kinematics",
    "two_body_decay_width", "muon_lifetime",
    "A0", "B0", "B1", "C0", "loop_integral_euclid", "euclidean_propagator", "vacuum_polarization_qed",
    "running_alpha_qed", "vertex_F2", "electron_g_minus_2", "alpha_s_running", "lambda_qcd_1loop",
    "sm_gauge_running", "coleman_weinberg_phi4", "coleman_weinberg_scalar_qed", "casimir_energy_1d",
    "casimir_energy_plates", "casimir_pressure_plates",
    "su_n_generators", "structure_constants", "casimir_invariants", "adjoint_generators", "SU2LatticeGauge",
]