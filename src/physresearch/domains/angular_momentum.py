"""Angular momentum, rotations and multipole expansions.

Coupling coefficients (exact Racah arithmetic, Condon-Shortley phases)
    :func:`clebsch_gordan`, :func:`wigner_3j`, :func:`wigner_6j`, :func:`wigner_9j`, :func:`racah_w`,
    :func:`gaunt`, :func:`coupling_matrix` (uncoupled -> coupled basis), :func:`recouple_three`
    (``(j1 j2)j12 j3`` <-> ``j1 (j2 j3)j23``), :func:`ls_to_jj` (LS <-> jj transformation via 9j).
Rotations
    :func:`wigner_small_d`, :func:`wigner_D` (``D^j_{m'm}(alpha, beta, gamma) = <jm'| e^{-i alpha Jz} e^{-i beta Jy}
    e^{-i gamma Jz} |jm>``), Euler-angle utilities, SU(2) <-> SO(3) maps and rotation of states and operators.
Harmonics
    :func:`spherical_harmonic`, :func:`real_spherical_harmonic`, :func:`spin_weighted_spherical_harmonic`,
    :func:`solid_harmonic_regular`.
Tensor operators
    :func:`spherical_tensor_from_vector`, :func:`wigner_eckart_element`, :func:`reduced_matrix_element_J`.
Multipole expansion
    :func:`multipole_moments`, :func:`interior_moments`, :func:`multipole_potential`,
    :func:`interior_potential`, :func:`translate_multipole` (exact M2M shift).
Spinors
    :func:`su2_matrix`, :func:`spinor_from_direction`, :func:`bloch_vector`, :func:`spin_coherent_state`,
    :func:`majorana_stars`.

Basis ordering follows :func:`physresearch.domains.quantum.spin_operators`: ``m = j, j-1, ..., -j`` (descending).
Angular momenta may be given as ``0.5``, ``1.5``... (anything within 1e-9 of an integer or half integer).
NumPy/SciPy only.
"""
from __future__ import annotations

import math
from fractions import Fraction
from functools import lru_cache
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy import linalg as sla
from scipy import special


# --------------------------------------------------------------------------------------- helpers
def _twice(j: float, name: str = "j") -> int:
    t = 2.0 * float(j)
    r = int(round(t))
    if abs(t - r) > 1e-9:
        raise ValueError(f"{name} must be an integer or half integer, got {j}")
    return r


def m_values(j: float) -> np.ndarray:
    """``m = j, j-1, ..., -j`` (the basis order used throughout)."""
    tj = _twice(j)
    return (tj - 2 * np.arange(tj + 1)) / 2.0


def _f(two_x: int) -> int:
    """Factorial of ``two_x / 2`` (``two_x`` must be a non-negative even integer)."""
    if two_x < 0 or two_x % 2:
        raise ValueError("internal: factorial argument is not a non-negative integer")
    return math.factorial(two_x // 2)


def _tri_ok(ta: int, tb: int, tc: int) -> bool:
    return (ta + tb + tc) % 2 == 0 and abs(ta - tb) <= tc <= ta + tb


def triangle(j1: float, j2: float, j3: float) -> bool:
    """Triangle condition (including integer total ``j1 + j2 + j3``)."""
    return _tri_ok(_twice(j1), _twice(j2), _twice(j3))


# --------------------------------------------------------------------------------- Clebsch-Gordan
@lru_cache(maxsize=200000)
def _cg(tj1: int, tm1: int, tj2: int, tm2: int, tJ: int, tM: int) -> float:
    if tm1 + tm2 != tM:
        return 0.0
    if not _tri_ok(tj1, tj2, tJ):
        return 0.0
    for tj, tm in ((tj1, tm1), (tj2, tm2), (tJ, tM)):
        if abs(tm) > tj or (tj + tm) % 2:
            return 0.0
    a1 = (tj1 + tj2 - tJ) // 2
    a2 = (tj1 - tm1) // 2
    a3 = (tj2 + tm2) // 2
    a4 = (tJ - tj2 + tm1) // 2
    a5 = (tJ - tj1 - tm2) // 2
    s = Fraction(0)
    for k in range(max(0, -a4, -a5), min(a1, a2, a3) + 1):
        den = (math.factorial(k) * math.factorial(a1 - k) * math.factorial(a2 - k) * math.factorial(a3 - k)
               * math.factorial(a4 + k) * math.factorial(a5 + k))
        s += Fraction((-1) ** k, den)
    rad = Fraction((tJ + 1) * _f(tJ + tj1 - tj2) * _f(tJ - tj1 + tj2) * _f(tj1 + tj2 - tJ),
                   _f(tj1 + tj2 + tJ + 2))
    rad *= (_f(tJ + tM) * _f(tJ - tM) * _f(tj1 - tm1) * _f(tj1 + tm1) * _f(tj2 - tm2) * _f(tj2 + tm2))
    return float(s) * math.sqrt(float(rad))


def clebsch_gordan(j1: float, m1: float, j2: float, m2: float, J: float, M: float) -> float:
    """``<j1 m1; j2 m2 | J M>`` in the Condon-Shortley convention (real, ``<j1 j1; j2 J-j1 | J J> > 0``)."""
    return _cg(_twice(j1), _twice(m1, "m1"), _twice(j2), _twice(m2, "m2"), _twice(J), _twice(M, "M"))


def wigner_3j(j1: float, j2: float, j3: float, m1: float, m2: float, m3: float) -> float:
    """Wigner 3j symbol ``(j1 j2 j3; m1 m2 m3)``."""
    t1, t2, t3 = _twice(j1), _twice(j2), _twice(j3)
    s1, s2, s3 = _twice(m1, "m1"), _twice(m2, "m2"), _twice(m3, "m3")
    if s1 + s2 + s3 != 0:
        return 0.0
    sign = -1.0 if ((t1 - t2 - s3) // 2) % 2 else 1.0
    return sign / math.sqrt(t3 + 1) * _cg(t1, s1, t2, s2, t3, -s3)


# ----------------------------------------------------------------------------------- 6j and 9j
def _delta2(ta: int, tb: int, tc: int) -> Fraction:
    return Fraction(_f(ta + tb - tc) * _f(ta - tb + tc) * _f(-ta + tb + tc), _f(ta + tb + tc + 2))


@lru_cache(maxsize=200000)
def _sixj(t1: int, t2: int, t3: int, t4: int, t5: int, t6: int) -> float:
    triads = ((t1, t2, t3), (t1, t5, t6), (t4, t2, t6), (t4, t5, t3))
    if not all(_tri_ok(*tr) for tr in triads):
        return 0.0
    a = [sum(tr) // 2 for tr in triads]
    b = [(t1 + t2 + t4 + t5) // 2, (t2 + t3 + t5 + t6) // 2, (t3 + t1 + t6 + t4) // 2]
    rad = Fraction(1)
    for tr in triads:
        rad *= _delta2(*tr)
    s = Fraction(0)
    for t in range(max(a), min(b) + 1):
        den = 1
        for x in a:
            den *= math.factorial(t - x)
        for y in b:
            den *= math.factorial(y - t)
        s += Fraction((-1) ** t * math.factorial(t + 1), den)
    return float(s) * math.sqrt(float(rad))


def wigner_6j(j1: float, j2: float, j3: float, j4: float, j5: float, j6: float) -> float:
    """Wigner 6j symbol ``{j1 j2 j3; j4 j5 j6}`` (Racah's single-sum formula, exact rational arithmetic)."""
    return _sixj(*(_twice(x) for x in (j1, j2, j3, j4, j5, j6)))


def racah_w(a: float, b: float, c: float, d: float, e: float, f: float) -> float:
    """Racah ``W(a b c d; e f) = (-1)^{a+b+c+d} {a b e; d c f}``."""
    sign = -1.0 if round(a + b + c + d) % 2 else 1.0
    return sign * wigner_6j(a, b, e, d, c, f)


def wigner_9j(j1: float, j2: float, j3: float, j4: float, j5: float, j6: float, j7: float, j8: float, j9: float
              ) -> float:
    """Wigner 9j symbol, by the standard sum over products of three 6j symbols."""
    t = [_twice(x) for x in (j1, j2, j3, j4, j5, j6, j7, j8, j9)]
    for tr in ((0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8)):
        if not _tri_ok(t[tr[0]], t[tr[1]], t[tr[2]]):
            return 0.0
    lo = max(abs(t[0] - t[8]), abs(t[3] - t[7]), abs(t[1] - t[5]))
    hi = min(t[0] + t[8], t[3] + t[7], t[1] + t[5])
    total = 0.0
    for tx in range(lo, hi + 1, 2):
        sign = -1.0 if tx % 2 else 1.0           # (-1)^{2x}
        total += (sign * (tx + 1) * _sixj(t[0], t[3], t[6], t[7], t[8], tx)
                  * _sixj(t[1], t[4], t[7], t[3], tx, t[5]) * _sixj(t[2], t[5], t[8], tx, t[0], t[1]))
    return float(total)


def gaunt(l1: int, l2: int, l3: int, m1: int, m2: int, m3: int) -> float:
    """Gaunt coefficient ``integral Y_{l1 m1} Y_{l2 m2} Y_{l3 m3} dOmega`` (complex harmonics)."""
    if m1 + m2 + m3 != 0 or (l1 + l2 + l3) % 2:
        return 0.0
    pref = math.sqrt((2 * l1 + 1) * (2 * l2 + 1) * (2 * l3 + 1) / (4 * math.pi))
    return pref * wigner_3j(l1, l2, l3, 0, 0, 0) * wigner_3j(l1, l2, l3, m1, m2, m3)


# --------------------------------------------------------------------------- coupled bases
def spin_matrices(j: float) -> Dict[str, np.ndarray]:
    """``Jx, Jy, Jz, J+, J-`` in the descending-``m`` basis (hbar = 1)."""
    tj = _twice(j)
    m = m_values(j)
    d = tj + 1
    Jp = np.zeros((d, d), complex)
    for k in range(1, d):
        Jp[k - 1, k] = np.sqrt(j * (j + 1) - m[k] * (m[k] + 1))
    Jm = Jp.conj().T
    return {"Jx": 0.5 * (Jp + Jm), "Jy": -0.5j * (Jp - Jm), "Jz": np.diag(m).astype(complex), "J+": Jp, "J-": Jm}


def coupling_matrix(j1: float, j2: float) -> Tuple[np.ndarray, list]:
    """Unitary ``U`` with ``U[:, k] = |J M>`` expressed in the uncoupled basis ``|m1> (x) |m2>`` (descending ``m``).

    Columns are ordered ``J = j1+j2, ..., |j1-j2|`` and, within each ``J``, ``M = J, ..., -J``. Returns
    ``(U, labels)`` with ``labels[k] = (J, M)``. The coupled operator ``U^dagger (J1 . J2) U`` is diagonal."""
    m1s, m2s = m_values(j1), m_values(j2)
    cols, labels = [], []
    Jmax, Jmin = j1 + j2, abs(j1 - j2)
    nJ = int(round(Jmax - Jmin)) + 1
    for k in range(nJ):
        J = Jmax - k
        for M in m_values(J):
            v = np.zeros(len(m1s) * len(m2s))
            for a, m1 in enumerate(m1s):
                for b, m2 in enumerate(m2s):
                    v[a * len(m2s) + b] = clebsch_gordan(j1, m1, j2, m2, J, M)
            cols.append(v)
            labels.append((J, float(M)))
    return np.array(cols).T, labels


def recouple_three(j1: float, j2: float, j3: float, J: float, j12: float, j23: float) -> float:
    """Racah recoupling ``<(j1 j2)j12, j3; J | j1, (j2 j3)j23; J> = (-1)^{j1+j2+j3+J} sqrt((2j12+1)(2j23+1))
    {j1 j2 j12; j3 J j23}``."""
    sign = -1.0 if round(j1 + j2 + j3 + J) % 2 else 1.0
    return sign * math.sqrt((2 * j12 + 1) * (2 * j23 + 1)) * wigner_6j(j1, j2, j12, j3, J, j23)


def ls_to_jj(l1: float, s1: float, l2: float, s2: float, L: float, S: float, j1: float, j2: float, J: float
             ) -> float:
    """``<(l1 l2)L (s1 s2)S; J | (l1 s1)j1 (l2 s2)j2; J> = sqrt((2L+1)(2S+1)(2j1+1)(2j2+1)) {l1 l2 L; s1 s2 S; j1 j2 J}``."""
    return math.sqrt((2 * L + 1) * (2 * S + 1) * (2 * j1 + 1) * (2 * j2 + 1)) * wigner_9j(l1, l2, L, s1, s2, S, j1, j2, J)


# ------------------------------------------------------------------------------ rotations
def rotation_matrix(axis: Sequence[float], angle: float) -> np.ndarray:
    """Active SO(3) rotation by ``angle`` about ``axis`` (Rodrigues)."""
    n = np.asarray(axis, float)
    n = n / np.linalg.norm(n)
    K = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


def rotation_matrix_zyz(alpha: float, beta: float, gamma: float) -> np.ndarray:
    """``R = Rz(alpha) Ry(beta) Rz(gamma)`` (active)."""
    z, y = (0, 0, 1), (0, 1, 0)
    return rotation_matrix(z, alpha) @ rotation_matrix(y, beta) @ rotation_matrix(z, gamma)


def euler_angles_zyz(R: np.ndarray, tol: float = 1e-12) -> Tuple[float, float, float]:
    """Euler angles ``(alpha, beta, gamma)`` with ``R = Rz(alpha) Ry(beta) Rz(gamma)``, ``beta in [0, pi]``.
    At the gimbal poles ``gamma`` is set to zero."""
    R = np.asarray(R, float)
    beta = float(np.arccos(np.clip(R[2, 2], -1.0, 1.0)))
    if math.sin(beta) > tol:
        return (float(np.arctan2(R[1, 2], R[0, 2])), beta, float(np.arctan2(R[2, 1], -R[2, 0])))
    if R[2, 2] > 0:
        return float(np.arctan2(R[1, 0], R[0, 0])), 0.0, 0.0
    return float(np.arctan2(-R[1, 0], -R[0, 0])), math.pi, 0.0


def wigner_small_d_element(j: float, mp: float, m: float, beta):
    """``d^j_{m'm}(beta) = <j m'| exp(-i beta Jy) |j m>`` (Wigner's explicit sum); ``beta`` may be an array."""
    tj, tmp, tm = _twice(j), _twice(mp, "m'"), _twice(m, "m")
    if abs(tmp) > tj or abs(tm) > tj or (tj + tmp) % 2 or (tj + tm) % 2:
        return np.zeros_like(np.asarray(beta, float))
    beta = np.asarray(beta, float)
    c, s = np.cos(beta / 2.0), np.sin(beta / 2.0)
    jpm, jmm = (tj + tmp) // 2, (tj - tmp) // 2
    jpn, jmn = (tj + tm) // 2, (tj - tm) // 2
    pref = math.sqrt(math.factorial(jpm) * math.factorial(jmm) * math.factorial(jpn) * math.factorial(jmn))
    dm = (tmp - tm) // 2                                    # m' - m
    out = np.zeros_like(beta)
    for k in range(max(0, -dm), min(jpn, jmm) + 1):
        den = math.factorial(jpn - k) * math.factorial(k) * math.factorial(dm + k) * math.factorial(jmm - k)
        out = out + (-1) ** (dm + k) * c ** (tj - 2 * k - dm) * s ** (dm + 2 * k) / den
    return pref * out


def wigner_small_d(j: float, beta: float) -> np.ndarray:
    """Matrix ``d^j(beta)`` in the descending-``m`` basis (rows ``m'``, columns ``m``)."""
    ms = m_values(j)
    return np.array([[float(wigner_small_d_element(j, mp, m, beta)) for m in ms] for mp in ms])


def wigner_D(j: float, alpha: float, beta: float, gamma: float) -> np.ndarray:
    """``D^j(alpha, beta, gamma) = exp(-i alpha Jz) exp(-i beta Jy) exp(-i gamma Jz)`` (matrix, descending ``m``).

    Equals the matrix of the active rotation ``Rz(alpha) Ry(beta) Rz(gamma)``; ``D(R1) D(R2) = D(R1 R2)``."""
    ms = m_values(j)
    d = wigner_small_d(j, beta)
    return np.exp(-1j * ms * alpha)[:, None] * d * np.exp(-1j * ms * gamma)[None, :]


def wigner_D_from_matrix(j: float, R: np.ndarray) -> np.ndarray:
    """``D^j`` of the rotation given by an SO(3) matrix ``R``."""
    return wigner_D(j, *euler_angles_zyz(R))


def rotate_state(j: float, psi: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Rotate a spin-``j`` state vector by the active rotation ``R``."""
    return wigner_D_from_matrix(j, R) @ np.asarray(psi, complex)


def rotate_operator(j: float, op: np.ndarray, R: np.ndarray) -> np.ndarray:
    """``D op D^dagger`` for a spin-``j`` operator under the active rotation ``R``."""
    D = wigner_D_from_matrix(j, R)
    return D @ op @ D.conj().T


# --------------------------------------------------------------------------------- harmonics
def spherical_harmonic(l: int, m: int, theta, phi):
    """``Y_l^m(theta, phi)`` with the Condon-Shortley phase (``theta`` polar, ``phi`` azimuth)."""
    if abs(m) > l:
        return np.zeros(np.broadcast(np.asarray(theta), np.asarray(phi)).shape, complex)
    ma = abs(m)
    norm = math.sqrt((2 * l + 1) / (4 * math.pi) * math.factorial(l - ma) / math.factorial(l + ma))
    y = norm * special.lpmv(ma, l, np.cos(theta)) * np.exp(1j * ma * np.asarray(phi))
    return y if m >= 0 else (-1) ** ma * np.conj(y)


def real_spherical_harmonic(l: int, m: int, theta, phi):
    """Real harmonics: ``sqrt(2) (-1)^m Re Y_l^{|m|}`` for ``m > 0``, ``sqrt(2) (-1)^m Im Y_l^{|m|}`` for ``m < 0``,
    ``Y_l^0`` for ``m = 0`` (orthonormal on the sphere)."""
    if m == 0:
        return spherical_harmonic(l, 0, theta, phi).real
    y = spherical_harmonic(l, abs(m), theta, phi)
    return math.sqrt(2) * (-1) ** m * (y.real if m > 0 else y.imag)


def spin_weighted_spherical_harmonic(s: int, l: int, m: int, theta, phi):
    """Spin-weighted harmonic ``_sY_lm = (-1)^s sqrt((2l+1)/4pi) conj(D^l_{m,-s}(phi, theta, 0))``
    (Goldberg et al.); ``s = 0`` gives ``Y_lm``."""
    theta = np.asarray(theta, float)
    d = wigner_small_d_element(l, m, -s, theta)
    return (-1) ** s * math.sqrt((2 * l + 1) / (4 * math.pi)) * np.exp(1j * m * np.asarray(phi)) * d


def solid_harmonic_regular(l: int, m: int, r: np.ndarray) -> np.ndarray:
    """Regular solid harmonic ``R_lm(r) = sqrt(4 pi / (2l+1)) |r|^l Y_lm`` for points ``r`` of shape (..., 3)."""
    r = np.asarray(r, float)
    rad = np.linalg.norm(r, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        theta = np.where(rad > 0, np.arccos(np.clip(r[..., 2] / np.where(rad > 0, rad, 1.0), -1, 1)), 0.0)
    phi = np.arctan2(r[..., 1], r[..., 0])
    rl = np.where(rad > 0, rad ** l, 1.0 if l == 0 else 0.0)
    return math.sqrt(4 * math.pi / (2 * l + 1)) * rl * spherical_harmonic(l, m, theta, phi)


# ------------------------------------------------------------------------- tensor operators
def spherical_tensor_from_vector(Vx, Vy, Vz) -> Dict[int, object]:
    """Rank-1 spherical components ``T^1_{+1} = -(Vx + i Vy)/sqrt2``, ``T^1_0 = Vz``, ``T^1_{-1} = (Vx - i Vy)/sqrt2``."""
    return {1: -(Vx + 1j * Vy) / math.sqrt(2), 0: Vz, -1: (Vx - 1j * Vy) / math.sqrt(2)}


def wigner_eckart_element(jp: float, mp: float, k: int, q: int, j: float, m: float, reduced: float) -> float:
    """``<j' m'| T^k_q |j m> = (-1)^{j'-m'} (j' k j; -m' q m) <j'||T^k||j>`` (Edmonds' convention)."""
    sign = -1.0 if round(jp - mp) % 2 else 1.0
    return sign * wigner_3j(jp, k, j, -mp, q, m) * reduced


def reduced_matrix_element_J(j: float) -> float:
    """``<j||J||j> = sqrt(j (j+1) (2j+1))`` (Edmonds' convention) of the angular-momentum vector operator."""
    return math.sqrt(j * (j + 1) * (2 * j + 1))


# ---------------------------------------------------------------------------- multipoles
def _as_spherical(pos: np.ndarray):
    pos = np.atleast_2d(np.asarray(pos, float))
    r = np.linalg.norm(pos, axis=1)
    theta = np.arccos(np.clip(pos[:, 2] / np.where(r > 0, r, 1.0), -1, 1))
    phi = np.arctan2(pos[:, 1], pos[:, 0])
    return r, theta, phi


def multipole_moments(charges: Sequence[float], positions: np.ndarray, l_max: int) -> Dict[Tuple[int, int], complex]:
    """Exterior multipole moments ``q_lm = sum_i q_i r_i^l Y*_lm(theta_i, phi_i)`` (Gaussian units, origin at 0)."""
    q = np.asarray(charges, float)
    r, th, ph = _as_spherical(positions)
    return {(l, m): complex(np.sum(q * r ** l * np.conj(spherical_harmonic(l, m, th, ph))))
            for l in range(l_max + 1) for m in range(-l, l + 1)}


def interior_moments(charges: Sequence[float], positions: np.ndarray, l_max: int) -> Dict[Tuple[int, int], complex]:
    """Interior moments ``sum_i q_i Y*_lm / r_i^{l+1}`` for sources lying *outside* the evaluation sphere."""
    q = np.asarray(charges, float)
    r, th, ph = _as_spherical(positions)
    return {(l, m): complex(np.sum(q * r ** (-l - 1.0) * np.conj(spherical_harmonic(l, m, th, ph))))
            for l in range(l_max + 1) for m in range(-l, l + 1)}


def multipole_potential(qlm: Dict[Tuple[int, int], complex], point: np.ndarray) -> float:
    """Potential ``sum_lm 4 pi/(2l+1) q_lm Y_lm / r^{l+1}`` of exterior moments at ``point`` (|point| > source radius)."""
    r, th, ph = _as_spherical(point)
    tot = 0.0 + 0.0j
    for (l, m), v in qlm.items():
        tot += 4 * math.pi / (2 * l + 1) * v * spherical_harmonic(l, m, th, ph)[0] / r[0] ** (l + 1)
    return float(tot.real)


def interior_potential(ilm: Dict[Tuple[int, int], complex], point: np.ndarray) -> float:
    """Potential ``sum_lm 4 pi/(2l+1) r^l Y_lm I_lm`` from :func:`interior_moments` (|point| < source radius)."""
    r, th, ph = _as_spherical(point)
    tot = 0.0 + 0.0j
    for (l, m), v in ilm.items():
        tot += 4 * math.pi / (2 * l + 1) * v * r[0] ** l * spherical_harmonic(l, m, th, ph)[0]
    return float(tot.real)


def translate_multipole(qlm: Dict[Tuple[int, int], complex], shift: Sequence[float], l_max: Optional[int] = None
                        ) -> Dict[Tuple[int, int], complex]:
    """Exact translation (M2M): moments about the origin ``O + shift`` from moments about ``O``.

    Uses the addition theorem of regular solid harmonics,
    ``R_lm(r + a) = sum_{l'm'} sqrt(C(l+m, l'+m') C(l-m, l'-m')) R_{l'm'}(a) R_{l-l', m-m'}(r)``,
    which is finite, so the result is exact for moments truncated at ``l_max`` (no new truncation error)."""
    L = max(l for l, _ in qlm) if l_max is None else l_max
    a = -np.asarray(shift, float)                       # r' = r - shift
    Ra = {(l, m): complex(solid_harmonic_regular(l, m, a)) for l in range(L + 1) for m in range(-l, l + 1)}
    out: Dict[Tuple[int, int], complex] = {}
    for l in range(L + 1):
        for m in range(-l, l + 1):
            tot = 0.0 + 0.0j
            for lp in range(l + 1):
                for mp in range(-lp, lp + 1):
                    lq, mq = l - lp, m - mp
                    if abs(mq) > lq or abs(m + l) < abs(mp + lp) and False:
                        continue
                    if abs(mp) > lp or abs(mq) > lq:
                        continue
                    c = math.sqrt(math.comb(l + m, lp + mp) * math.comb(l - m, lp - mp))
                    tot += c * np.conj(Ra[(lp, mp)]) * math.sqrt((2 * l + 1) / (2 * lq + 1)) * qlm[(lq, mq)]
            out[(l, m)] = complex(tot)
    return out


# ------------------------------------------------------------------------------ SU(2) spinors
_SIG = (np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.array([[1, 0], [0, -1]], complex))


def su2_matrix(axis: Sequence[float], angle: float) -> np.ndarray:
    """``exp(-i angle n.sigma/2)``; note ``su2_matrix(n, 2 pi) = -1`` (spinors change sign under a 2 pi rotation)."""
    n = np.asarray(axis, float)
    n = n / np.linalg.norm(n)
    return np.cos(angle / 2) * np.eye(2) - 1j * np.sin(angle / 2) * sum(n[i] * _SIG[i] for i in range(3))


def su2_from_euler(alpha: float, beta: float, gamma: float) -> np.ndarray:
    """``exp(-i alpha sz/2) exp(-i beta sy/2) exp(-i gamma sz/2)``; equals :func:`wigner_D` for ``j = 1/2``."""
    return su2_matrix((0, 0, 1), alpha) @ su2_matrix((0, 1, 0), beta) @ su2_matrix((0, 0, 1), gamma)


def su2_to_rotation(U: np.ndarray) -> np.ndarray:
    """The SO(3) matrix ``R_ij = 1/2 Tr(sigma_i U sigma_j U^dagger)`` of an SU(2) element (2-to-1 cover)."""
    return np.array([[0.5 * np.trace(_SIG[i] @ U @ _SIG[j] @ U.conj().T).real for j in range(3)] for i in range(3)])


def rotation_to_su2(R: np.ndarray) -> np.ndarray:
    """One of the two SU(2) lifts (``+-U``) of an SO(3) rotation."""
    return su2_from_euler(*euler_angles_zyz(R))


def spinor_from_direction(theta: float, phi: float) -> np.ndarray:
    """Spin-1/2 state with ``n.sigma = +1`` for ``n = (sin t cos p, sin t sin p, cos t)``."""
    return np.array([np.cos(theta / 2), np.exp(1j * phi) * np.sin(theta / 2)], complex)


def bloch_vector(chi: np.ndarray) -> np.ndarray:
    """``<sigma>`` of a (normalised) spin-1/2 state."""
    chi = np.asarray(chi, complex)
    chi = chi / np.linalg.norm(chi)
    return np.array([np.vdot(chi, s @ chi).real for s in _SIG])


def spin_coherent_state(j: float, theta: float, phi: float) -> np.ndarray:
    """Spin-``j`` coherent state ``|n, j>`` with ``J . n = j`` (``D^j(phi, theta, 0)|j, j>``)."""
    return wigner_D(j, phi, theta, 0.0)[:, 0]


def majorana_stars(psi: np.ndarray) -> np.ndarray:
    """Majorana representation: the ``2j`` points ``(theta, phi)`` on the sphere whose spin-1/2 product (symmetrised)
    reproduces the spin-``j`` state ``psi`` (descending ``m``). Returns an array of shape (2j, 2); a spin-coherent
    state has all stars at the antipode of its direction."""
    psi = np.asarray(psi, complex)
    tj = len(psi) - 1
    j = tj / 2.0
    ms = m_values(j)
    # Majorana polynomial: sum_m (-1)^{j-m} sqrt(C(2j, j-m)) psi_m z^{j+m}... roots map to stars by stereographic projection
    coeff = np.array([(-1) ** int(round(j - m)) * math.sqrt(math.comb(tj, int(round(j - m)))) * psi[k]
                      for k, m in enumerate(ms)])
    # coeff[k] multiplies z^{j+m} with m descending -> highest power first, exactly numpy.roots ordering
    while len(coeff) > 1 and abs(coeff[0]) < 1e-14:
        coeff = coeff[1:]
    roots = np.roots(coeff) if len(coeff) > 1 else np.array([])
    n_missing = tj - len(roots)
    theta = list(2 * np.arctan(1.0 / np.abs(roots))) if len(roots) else []
    phi = list(np.angle(roots) + np.pi) if len(roots) else []
    # roots at infinity (vanishing leading coefficients) correspond to stars at the north pole of the inverted map
    theta += [math.pi] * n_missing
    phi += [0.0] * n_missing
    return np.array([theta, phi]).T

__all__ = [
    "m_values", "triangle", "clebsch_gordan", "wigner_3j", "wigner_6j", "wigner_9j", "racah_w", "gaunt",
    "coupling_matrix", "recouple_three", "ls_to_jj",
    "spin_matrices", "rotation_matrix", "rotation_matrix_zyz", "euler_angles_zyz", "wigner_small_d_element",
    "wigner_small_d", "wigner_D", "wigner_D_from_matrix", "rotate_state", "rotate_operator",
    "spherical_harmonic", "real_spherical_harmonic", "spin_weighted_spherical_harmonic", "solid_harmonic_regular",
    "spherical_tensor_from_vector", "wigner_eckart_element", "reduced_matrix_element_J",
    "multipole_moments", "interior_moments", "multipole_potential", "interior_potential", "translate_multipole",
    "su2_matrix", "su2_from_euler", "su2_to_rotation", "rotation_to_su2", "spinor_from_direction", "bloch_vector",
    "spin_coherent_state", "majorana_stars",
]
