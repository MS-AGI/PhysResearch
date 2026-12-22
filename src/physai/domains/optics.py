"""Optics and photonics.

* Ray optics: ABCD matrices (:func:`free_space`, :func:`thin_lens`, :func:`interface`, ...), composition,
  resonator stability.
* Gaussian beams: q-parameter propagation, waist, Rayleigh range, mode matching.
* Fourier optics: scalar angular-spectrum propagation (exact for the scalar Helmholtz equation, evanescent
  waves included), Fresnel and Fraunhofer patterns, standard apertures.
* Thin films: transfer-matrix reflectance/transmittance of multilayers at any angle, s and p polarisation,
  complex indices (absorbing layers), Bragg mirror and antireflection helpers.
* Polarisation: Jones vectors/matrices, Stokes vectors and Mueller matrices.
NumPy/SciPy only. Lengths in one consistent unit (e.g. metres or micrometres).
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np

# ------------------------------------------------------------------------------ ray optics
def free_space(d: float) -> np.ndarray:
    return np.array([[1.0, d], [0.0, 1.0]])


def thin_lens(f: float) -> np.ndarray:
    return np.array([[1.0, 0.0], [-1.0 / f, 1.0]])


def flat_interface(n1: float, n2: float) -> np.ndarray:
    """Refraction at a flat interface; ray vector ``(y, theta)`` (reduced-angle form is ``n theta``)."""
    return np.array([[1.0, 0.0], [0.0, n1 / n2]])


def curved_interface(n1: float, n2: float, R: float) -> np.ndarray:
    return np.array([[1.0, 0.0], [-(n2 - n1) / (n2 * R), n1 / n2]])


def compose(*elements: np.ndarray) -> np.ndarray:
    """System matrix for elements listed in the order the light meets them."""
    M = np.eye(2)
    for e in elements:
        M = e @ M
    return M


def resonator_stable(M_round_trip: np.ndarray) -> bool:
    """Stability criterion ``|A + D| / 2 < 1`` for a periodic system / round trip."""
    return bool(abs(np.trace(M_round_trip)) / 2.0 < 1.0)


# ------------------------------------------------------------------------------ Gaussian beams
class GaussianBeam:
    """Fundamental Gaussian beam described by the complex parameter ``q = z + i z_R`` (at the waist ``z = 0``).

    ``wavelength`` is the vacuum wavelength and ``n`` the refractive index of the medium.
    """

    def __init__(self, w0: float, wavelength: float, n: float = 1.0, z: float = 0.0) -> None:
        self.wavelength, self.n = float(wavelength), float(n)
        self.zR = np.pi * w0 ** 2 * n / wavelength
        self.q = complex(z, self.zR)

    @classmethod
    def from_q(cls, q: complex, wavelength: float, n: float = 1.0) -> "GaussianBeam":
        b = cls(1.0, wavelength, n)
        b.zR = float(q.imag)
        b.q = complex(q)
        return b

    def propagate(self, M: np.ndarray) -> "GaussianBeam":
        """Apply an ABCD matrix: ``q' = (A q + B)/(C q + D)`` (the matrix must use geometric angles in the same medium)."""
        q2 = (M[0, 0] * self.q + M[0, 1]) / (M[1, 0] * self.q + M[1, 1])
        return GaussianBeam.from_q(q2, self.wavelength, self.n)

    @property
    def waist_radius(self) -> float:
        return float(np.sqrt(self.zR * self.wavelength / (np.pi * self.n)))

    @property
    def w(self) -> float:
        """1/e^2 intensity radius at the current plane."""
        return float(np.sqrt(-self.wavelength / (np.pi * self.n * (1.0 / self.q).imag)))

    @property
    def R(self) -> float:
        """Radius of curvature of the wavefront (inf at the waist)."""
        inv = (1.0 / self.q).real
        return float(np.inf if abs(inv) < 1e-300 else 1.0 / inv)

    @property
    def divergence(self) -> float:
        """Far-field half-angle ``lambda / (pi n w0)``."""
        return float(self.wavelength / (np.pi * self.n * self.waist_radius))

    def gouy_phase(self) -> float:
        return float(np.arctan2(self.q.real, self.zR))


# ------------------------------------------------------------------------------ Fourier optics
def angular_spectrum_propagate(field: np.ndarray, dx: float, wavelength: float, z: float, n: float = 1.0
                               ) -> np.ndarray:
    """Propagate a sampled complex scalar field (1-D or 2-D, uniform spacing ``dx``) by ``z`` exactly
    in the scalar Helmholtz sense: each plane wave gets ``exp(i kz z)`` with ``kz = sqrt(k^2 - kx^2 - ky^2)``;
    evanescent components decay. Periodic boundaries (pad the input to avoid wrap-around)."""
    f = np.asarray(field, complex)
    k = 2 * np.pi * n / wavelength
    freqs = [2 * np.pi * np.fft.fftfreq(s, d=dx) for s in f.shape]
    grids = np.meshgrid(*freqs, indexing="ij")
    kt2 = sum(g ** 2 for g in grids)
    kz = np.sqrt((k ** 2 - kt2).astype(complex))
    kz = np.where(kz.imag < 0, -kz, kz)
    return np.fft.ifftn(np.fft.fftn(f) * np.exp(1j * kz * z))


def slit(x: np.ndarray, width: float, center: float = 0.0) -> np.ndarray:
    return (np.abs(np.asarray(x) - center) <= width / 2).astype(complex)


def circular_aperture(x: np.ndarray, y: np.ndarray, radius: float) -> np.ndarray:
    X, Y = np.meshgrid(x, y, indexing="ij")
    return (X ** 2 + Y ** 2 <= radius ** 2).astype(complex)


def fraunhofer_pattern(field: np.ndarray, dx: float, wavelength: float, z: float
                       ) -> Tuple[np.ndarray, np.ndarray]:
    """Far-field intensity (normalised to the aperture energy) and observation coordinate(s) at distance
    ``z``: ``I(x') ~ |FT{u}|^2`` evaluated at ``x' = lambda z f``. Returns ``(coordinates, intensity)`` for 1-D
    input (coordinates 1-D) or 2-D input (coordinates for the first axis; intensity 2-D)."""
    u = np.asarray(field, complex)
    F = np.fft.fftshift(np.fft.fftn(u)) * dx ** u.ndim
    coords = [wavelength * z * np.fft.fftshift(np.fft.fftfreq(s, d=dx)) for s in u.shape]
    return coords[0], np.abs(F) ** 2 / (wavelength * z) ** u.ndim


# ------------------------------------------------------------------------------ thin films
def thin_film(wavelength: float, theta_deg: float, n_in: complex, layers: Sequence[Tuple[complex, float]],
              n_out: complex, pol: str = "s") -> Dict[str, float]:
    """Reflectance, transmittance and absorptance of a multilayer by the characteristic-matrix method.

    ``layers`` is a list of ``(refractive_index, thickness)`` from the incident side. ``pol`` is
    ``"s"`` or ``"p"``. Complex indices ``n + i k`` represent absorption (convention ``exp(-i omega t)``).
    Returns ``{"R", "T", "A", "r", "t"}`` (amplitude coefficients included)."""
    # The characteristic matrix below is the e^{+i w t} (n - i k) form; conjugating every index and the
    # outputs gives the e^{-i w t} (n + i k) convention documented above.
    n_in, n_out = np.conj(n_in), np.conj(n_out)
    layers = [(np.conj(n), d) for n, d in layers]
    th0 = np.deg2rad(theta_deg)
    s0 = n_in * np.sin(th0)
    cosz = lambda n: np.sqrt(1 - (s0 / n) ** 2 + 0j)
    c_in, c_out = cosz(n_in), cosz(n_out)
    eta = (lambda n, c: n * c) if pol == "s" else (lambda n, c: n / c)
    M = np.eye(2, dtype=complex)
    for n, d in layers:
        c = cosz(n)
        delta = 2 * np.pi / wavelength * n * d * c
        e = eta(n, c)
        M = M @ np.array([[np.cos(delta), 1j * np.sin(delta) / e], [1j * e * np.sin(delta), np.cos(delta)]])
    e0, es = eta(n_in, c_in), eta(n_out, c_out)
    B, C = M @ np.array([1.0, es])
    r = (e0 * B - C) / (e0 * B + C)
    t = 2 * e0 / (e0 * B + C)
    R = float(abs(r) ** 2)
    T = float((es.real / e0.real) * abs(t) ** 2) if abs(np.imag(n_in)) < 1e-14 else float("nan")
    return {"R": R, "T": T, "A": float(1 - R - T) if T == T else float("nan"),
            "r": complex(np.conj(r)), "t": complex(np.conj(t))}


def bragg_stack(n_high: float, n_low: float, wavelength0: float, pairs: int, n_in: float = 1.0,
                n_out: float = 1.5) -> list:
    """Quarter-wave high/low stack layers (for :func:`thin_film`), ``pairs`` periods, high-index layer first."""
    return [(n_high, wavelength0 / (4 * n_high)), (n_low, wavelength0 / (4 * n_low))] * pairs


def quarter_wave_ar_index(n_in: float, n_sub: float) -> float:
    """Refractive index of an ideal single-layer quarter-wave antireflection coating, ``sqrt(n_in n_sub)``."""
    return float(np.sqrt(n_in * n_sub))


# ------------------------------------------------------------------------------ polarisation
def jones_vector(kind: str = "H") -> np.ndarray:
    """``H, V, D, A`` (linear 0, 90, +45, -45 degrees) and ``R, L`` (circular, ``exp(-i omega t)`` convention)."""
    s = 1 / np.sqrt(2)
    return {"H": np.array([1, 0], complex), "V": np.array([0, 1], complex), "D": np.array([s, s], complex),
            "A": np.array([s, -s], complex), "R": np.array([s, -1j * s]), "L": np.array([s, 1j * s])}[kind.upper()]


def jones_rotator(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]], complex)


def jones_polarizer(theta: float = 0.0) -> np.ndarray:
    """Ideal linear polariser with transmission axis at angle ``theta``."""
    R = jones_rotator(theta)
    return R @ np.diag([1, 0]).astype(complex) @ R.conj().T


def jones_waveplate(retardance: float, theta: float = 0.0) -> np.ndarray:
    """Wave plate of retardance ``delta`` (pi/2: quarter-wave, pi: half-wave) with fast axis at ``theta``."""
    R = jones_rotator(theta)
    return R @ np.diag([np.exp(-0.5j * retardance), np.exp(0.5j * retardance)]) @ R.conj().T


def stokes_from_jones(E: np.ndarray) -> np.ndarray:
    Ex, Ey = E
    return np.array([abs(Ex) ** 2 + abs(Ey) ** 2, abs(Ex) ** 2 - abs(Ey) ** 2,
                     2 * (Ex * np.conj(Ey)).real, -2 * (Ex * np.conj(Ey)).imag])


def mueller_from_jones(J: np.ndarray) -> np.ndarray:
    """Mueller matrix of a non-depolarising element: ``M = A (J kron J*) A^-1``."""
    A = np.array([[1, 0, 0, 1], [1, 0, 0, -1], [0, 1, 1, 0], [0, 1j, -1j, 0]], complex)
    return (A @ np.kron(J, J.conj()) @ np.linalg.inv(A)).real


def mueller_polarizer(theta: float = 0.0) -> np.ndarray:
    c, s = np.cos(2 * theta), np.sin(2 * theta)
    return 0.5 * np.array([[1, c, s, 0], [c, c * c, c * s, 0], [s, c * s, s * s, 0], [0, 0, 0, 0]])


def degree_of_polarization(S: np.ndarray) -> float:
    return float(np.linalg.norm(S[1:]) / S[0])

__all__ = [
    "free_space", "thin_lens", "flat_interface", "curved_interface", "compose", "resonator_stable",
    "GaussianBeam", "angular_spectrum_propagate", "fraunhofer_pattern", "slit", "circular_aperture",
    "thin_film", "bragg_stack", "quarter_wave_ar_index",
    "jones_vector", "jones_polarizer", "jones_waveplate", "jones_rotator", "stokes_from_jones", "mueller_from_jones",
    "mueller_polarizer", "degree_of_polarization",
]