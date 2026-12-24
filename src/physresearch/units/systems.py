"""Unit systems: SI, natural (c = ħ = 1), geometric (c = G = 1), atomic (ħ = m_e = e = 4πε₀ = 1) and Planck.

A :class:`UnitSystem` is defined by the SI size of one system unit of each base dimension.  Systems that set
constants to 1 are solved from those conditions (a log-linear system on the base-dimension scales); a free scale
(e.g. "1 GeV" for natural units, "1 solar mass" for geometric units) fixes the remaining freedom.

>>> nat = natural()                       # energies in GeV
>>> nat.to_system(Quantity(1, "fm"))      # 1 fm in GeV^-1
5.067730...
"""
from __future__ import annotations

import math
from fractions import Fraction
from typing import Dict, Iterable, Mapping, Optional, Sequence, Union

import numpy as np

from . import constants as C
from .dimensions import BASE_NAMES, Dimension, DimensionError, named_dimension
from .quantity import Quantity
from .registry import Unit, as_dimension

__all__ = ["UnitSystem", "SI", "natural", "geometric", "atomic", "planck", "get_unit_system", "UNIT_SYSTEM_NAMES"]


class UnitSystem:
    """Numeric representation of physical quantities in a given system of units."""

    def __init__(self, name: str, scales: Sequence[float], normalised: Sequence[str] = (), description: str = "") -> None:
        if len(scales) != len(BASE_NAMES) or any(not (s > 0 and math.isfinite(s)) for s in scales):
            raise ValueError("scales must be seven positive finite SI sizes (L, M, T, I, Th, N, J)")
        self.name = name
        self.scales = tuple(float(s) for s in scales)
        self.normalised = tuple(normalised)
        self.description = description

    # -- conversion -----------------------------------------------------------------------------------
    def factor(self, dimension: Union[Dimension, str]) -> float:
        """SI value of one system unit of this dimension."""
        dim = as_dimension(dimension)
        if dim.is_dimensionless:
            return 1.0
        # Fast path in double precision.  An intermediate overflow/underflow leaves inf/0 (or a denormal) behind, so
        # such results are recomputed in log space, where nothing can overflow before the final exponentiation.
        with np.errstate(all="ignore"):
            try:
                value = float(math.prod(s ** float(e) for s, e in zip(self.scales, dim.exp)))
            except OverflowError:
                value = math.inf
        if math.isfinite(value) and abs(value) > 1e-290:
            return value
        try:
            return math.exp(self.log_factor(dim))
        except OverflowError:
            return math.inf

    def log_factor(self, dimension: Union[Dimension, str]) -> float:
        """Natural log of :meth:`factor`; finite even where the factor itself exceeds the float range."""
        dim = as_dimension(dimension)
        return math.fsum(float(e) * math.log(s) for s, e in zip(self.scales, dim.exp))

    def to_system(self, quantity: Quantity) -> Union[float, np.ndarray]:
        """Pure number of ``quantity`` in this system."""
        return quantity.si / self.factor(quantity.dimension)

    def from_system(self, value: Union[float, np.ndarray], dimension: Union[Dimension, str]) -> Quantity:
        """SI :class:`Quantity` for a system-number of the given dimension."""
        dim = as_dimension(dimension)
        return Quantity(np.asarray(value, dtype=float) * self.factor(dim), dim)

    def convert(self, value: Union[float, np.ndarray], dimension: Union[Dimension, str], to: "UnitSystem") -> Union[float, np.ndarray]:
        """Re-express a number from this system in system ``to``."""
        dim = as_dimension(dimension)
        return np.asarray(value, dtype=float) * (self.factor(dim) / to.factor(dim))

    def unit_of(self, dimension: Union[Dimension, str]) -> Quantity:
        """What one system unit of ``dimension`` is, in SI."""
        return self.from_system(1.0, dimension)

    # -- constants as numbers in this system --------------------------------------------------------------
    def constant(self, key: str) -> float:
        """Numeric value of a CODATA constant in this system (``1.0`` for normalised constants)."""
        return float(self.to_system(C.get_constant(key)))

    @property
    def c(self) -> float:
        return self.constant("c")

    @property
    def hbar(self) -> float:
        return self.constant("hbar")

    @property
    def G(self) -> float:
        return self.constant("G")

    @property
    def k_B(self) -> float:
        return self.constant("k_B")

    @property
    def eps0(self) -> float:
        return self.constant("eps0")

    @property
    def mu0(self) -> float:
        return self.constant("mu0")

    @property
    def einstein_coupling(self) -> float:
        """``kappa = 8*pi*G/c^4``, the coefficient in ``G_{mu nu} = kappa T_{mu nu}`` (``8*pi`` when c = G = 1)."""
        return 8.0 * math.pi * self.G / self.c ** 4

    def describe(self) -> str:
        lines = [f"UnitSystem {self.name!r}" + (f": {self.description}" if self.description else "")]
        if self.normalised:
            lines.append("  normalised: " + ", ".join(f"{k} = 1" for k in self.normalised))
        for sym, base, s in zip(BASE_NAMES, ("m", "kg", "s", "A", "K", "mol", "cd"), self.scales):
            if s != 1.0:
                lines.append(f"  1 [{sym}] = {s:.10g} {base}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"UnitSystem({self.name!r})"


SI = UnitSystem("si", [1.0] * 7, description="coherent SI units")


def _solve(name: str, normalised: Mapping[str, Quantity], free: Iterable[Quantity] = (), description: str = "") -> UnitSystem:
    rows, rhs = [], []
    for const in normalised.values():
        rows.append([float(x) for x in const.dimension.exp])
        rhs.append(float(const.si))
    for q in free:
        rows.append([float(x) for x in q.dimension.exp])
        rhs.append(float(q.si))
    import mpmath as mp

    A = np.array(rows)
    touched = np.where(np.any(A != 0, axis=0))[0]
    sub = A[:, touched]
    if np.linalg.matrix_rank(sub) < len(touched):
        raise ValueError(f"unit system {name!r} is underdetermined: supply a scale for the remaining freedom "
                         "(e.g. scale=Quantity(1, 'GeV')).")
    # Solve the log-linear conditions in 50-digit arithmetic so that "c = 1" holds to machine precision.
    with mp.workdps(50):
        chosen: list = []
        for i in range(sub.shape[0]):  # greedy independent rows -> square system
            if np.linalg.matrix_rank(sub[chosen + [i]]) > len(chosen):
                chosen.append(i)
            if len(chosen) == len(touched):
                break
        M = mp.matrix(sub[chosen].tolist())
        v = mp.matrix([mp.log(mp.mpf(rhs[i])) for i in chosen])
        x = mp.lu_solve(M, v)
        for i in range(sub.shape[0]):  # the remaining conditions must agree
            lhs = sum(mp.mpf(float(sub[i, j])) * x[j] for j in range(len(touched)))
            if abs(lhs - mp.log(mp.mpf(rhs[i]))) > mp.mpf("1e-9"):
                raise ValueError(f"unit system {name!r} has contradictory normalisation conditions")
        scales = np.zeros(7)
        for j, col in enumerate(touched):
            scales[col] = float(x[j])
        exp_scales = np.ones(7)
        for j, col in enumerate(touched):
            exp_scales[col] = float(mp.e ** x[j])
    return UnitSystem(name, exp_scales, tuple(f"{k}" for k in normalised), description)


def natural(scale: Optional[Quantity] = None, *, electromagnetism: Optional[str] = "heaviside-lorentz", kelvin: bool = True) -> UnitSystem:
    """Natural units ``c = ħ = 1`` (and ``k_B = 1``; Heaviside–Lorentz ``ε₀ = 1`` or Gaussian ``4πε₀ = 1``).

    ``scale`` is the size of the energy unit (default 1 GeV); all quantities become powers of it.
    """
    scale = scale if scale is not None else Quantity(1.0, "GeV")
    norm = {"c": C.c, "hbar": C.hbar}
    if kelvin:
        norm["k_B"] = C.k_B
    if electromagnetism == "heaviside-lorentz":
        norm["eps0"] = C.eps0
    elif electromagnetism == "gaussian":
        norm["4*pi*eps0"] = 4 * math.pi * C.eps0
    elif electromagnetism is not None:
        raise ValueError("electromagnetism must be 'heaviside-lorentz', 'gaussian' or None")
    return _solve("natural", norm, [scale], f"c = ħ = 1, energy unit = {scale}")


def geometric(scale: Optional[Quantity] = None) -> UnitSystem:
    """Geometric units ``c = G = 1``; ``scale`` fixes one unit (default 1 solar mass → length ≈ 1.477 km)."""
    scale = scale if scale is not None else Quantity(1.0, "Msun")
    return _solve("geometric", {"c": C.c, "G": C.G}, [scale], f"c = G = 1, with {scale} as the unit")


def atomic() -> UnitSystem:
    """Hartree atomic units ``ħ = m_e = e = 4πε₀ = k_B = 1`` (so ``c = 1/α``)."""
    return _solve("atomic", {"hbar": C.hbar, "m_e": C.m_e, "e": C.e, "4*pi*eps0": 4 * math.pi * C.eps0, "k_B": C.k_B},
                  (), "Hartree atomic units")


def planck() -> UnitSystem:
    """Planck units ``c = G = ħ = k_B = 1``."""
    return _solve("planck", {"c": C.c, "G": C.G, "hbar": C.hbar, "k_B": C.k_B}, (), "Planck units")


UNIT_SYSTEM_NAMES = ("si", "natural", "geometric", "atomic", "planck")
_CACHE: Dict[str, UnitSystem] = {}


def get_unit_system(spec: Union[str, UnitSystem, None] = None) -> UnitSystem:
    """Resolve ``"si"``, ``"natural"``, ``"geometric"``, ``"atomic"``, ``"planck"`` (or a :class:`UnitSystem`)."""
    if spec is None:
        return SI
    if isinstance(spec, UnitSystem):
        return spec
    key = str(spec).strip().lower()
    if key == "si":
        return SI
    factories = {"natural": natural, "geometric": geometric, "atomic": atomic, "planck": planck}
    if key not in factories:
        raise ValueError(f"unknown unit system {spec!r}; choose from {UNIT_SYSTEM_NAMES}")
    if key not in _CACHE:
        _CACHE[key] = factories[key]()
    return _CACHE[key]