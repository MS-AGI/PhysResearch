"""Physical dimensions as exponent vectors over the seven SI base dimensions.

A :class:`Dimension` is exact (rational exponents), hashable and supports the
algebra dimensional analysis needs: multiplication, division and powers.
"""
from __future__ import annotations

from fractions import Fraction
from typing import Any, Dict, Iterable, Tuple, Union

__all__ = [
    "Dimension", "DimensionError", "DIMENSIONLESS", "BASE_NAMES", "BASE_UNITS",
    "LENGTH", "MASS", "TIME", "CURRENT", "TEMPERATURE", "AMOUNT", "LUMINOUS",
    "NAMED_DIMENSIONS", "named_dimension",
]

BASE_NAMES: Tuple[str, ...] = ("L", "M", "T", "I", "Th", "N", "J")
BASE_UNITS: Tuple[str, ...] = ("m", "kg", "s", "A", "K", "mol", "cd")


class DimensionError(ValueError):
    """Raised when an operation mixes incompatible physical dimensions."""


def _frac(x: Any) -> Fraction:
    if isinstance(x, Fraction):
        return x
    if isinstance(x, int):
        return Fraction(x)
    f = Fraction(float(x)).limit_denominator(1000)
    if abs(float(f) - float(x)) > 1e-9:
        raise DimensionError(f"dimension exponent {x!r} is not a simple rational number")
    return f


class Dimension:
    """Exponents of (length, mass, time, current, temperature, amount, luminous intensity)."""

    __slots__ = ("exp",)

    def __init__(self, L: Any = 0, M: Any = 0, T: Any = 0, I: Any = 0, Th: Any = 0, N: Any = 0, J: Any = 0) -> None:
        object.__setattr__(self, "exp", tuple(_frac(v) for v in (L, M, T, I, Th, N, J)))

    def __setattr__(self, *_: Any) -> None:  # immutable
        raise AttributeError("Dimension is immutable")

    @classmethod
    def from_vector(cls, v: Iterable[Any]) -> "Dimension":
        return cls(*list(v))

    # -- algebra ----------------------------------------------------------
    def __mul__(self, other: "Dimension") -> "Dimension":
        if not isinstance(other, Dimension):
            return NotImplemented
        return Dimension.from_vector(a + b for a, b in zip(self.exp, other.exp))

    def __truediv__(self, other: "Dimension") -> "Dimension":
        if not isinstance(other, Dimension):
            return NotImplemented
        return Dimension.from_vector(a - b for a, b in zip(self.exp, other.exp))

    def __pow__(self, p: Any) -> "Dimension":
        f = _frac(p)
        return Dimension.from_vector(a * f for a in self.exp)

    def inverse(self) -> "Dimension":
        return self ** -1

    # -- comparison / info --------------------------------------------------
    def __eq__(self, other: object) -> bool:
        return isinstance(other, Dimension) and self.exp == other.exp

    def __hash__(self) -> int:
        return hash(self.exp)

    @property
    def is_dimensionless(self) -> bool:
        return all(e == 0 for e in self.exp)

    @property
    def vector(self) -> Tuple[Fraction, ...]:
        return self.exp

    def _fmt(self) -> str:
        parts = []
        for name, e in zip(BASE_NAMES, self.exp):
            if e == 0:
                continue
            parts.append(name if e == 1 else f"{name}^{e}" if e.denominator == 1 else f"{name}^({e})")
        return " ".join(parts) if parts else "1"

    def __str__(self) -> str:
        return self._fmt()

    def __repr__(self) -> str:
        return f"Dimension({self._fmt()})"

    def si_unit_string(self) -> str:
        """The coherent SI unit of this dimension, e.g. ``kg*m^2/s^3``."""
        num, den = [], []
        for u, e in zip(BASE_UNITS, self.exp):
            if e == 0:
                continue
            tgt = num if e > 0 else den
            a = abs(e)
            tgt.append(u if a == 1 else f"{u}^{a}" if a.denominator == 1 else f"{u}^({a})")
        s = "*".join(num) or "1"
        if den:
            s += "/" + ("*".join(den) if len(den) == 1 else "(" + "*".join(den) + ")")
        return s if (num or den) else "dimensionless"


DIMENSIONLESS = Dimension()
LENGTH = Dimension(L=1)
MASS = Dimension(M=1)
TIME = Dimension(T=1)
CURRENT = Dimension(I=1)
TEMPERATURE = Dimension(Th=1)
AMOUNT = Dimension(N=1)
LUMINOUS = Dimension(J=1)


def _d(**kw: Any) -> Dimension:
    return Dimension(**kw)


# Named dimensions usable wherever a dimension is expected: "velocity", "energy", ...
NAMED_DIMENSIONS: Dict[str, Dimension] = {
    "dimensionless": DIMENSIONLESS, "length": LENGTH, "mass": MASS, "time": TIME,
    "current": CURRENT, "temperature": TEMPERATURE, "amount": AMOUNT, "luminous_intensity": LUMINOUS,
    "area": _d(L=2), "volume": _d(L=3), "wavenumber": _d(L=-1), "frequency": _d(T=-1),
    "velocity": _d(L=1, T=-1), "acceleration": _d(L=1, T=-2), "momentum": _d(M=1, L=1, T=-1),
    "force": _d(M=1, L=1, T=-2), "energy": _d(M=1, L=2, T=-2), "work": _d(M=1, L=2, T=-2),
    "power": _d(M=1, L=2, T=-3), "pressure": _d(M=1, L=-1, T=-2), "stress": _d(M=1, L=-1, T=-2),
    "density": _d(M=1, L=-3), "number_density": _d(L=-3),
    "dynamic_viscosity": _d(M=1, L=-1, T=-1), "viscosity": _d(M=1, L=-1, T=-1),
    "kinematic_viscosity": _d(L=2, T=-1), "diffusivity": _d(L=2, T=-1),
    "thermal_diffusivity": _d(L=2, T=-1), "surface_tension": _d(M=1, T=-2),
    "angular_momentum": _d(M=1, L=2, T=-1), "action": _d(M=1, L=2, T=-1),
    "charge": _d(I=1, T=1), "voltage": _d(M=1, L=2, T=-3, I=-1), "potential": _d(M=1, L=2, T=-3, I=-1),
    "electric_field": _d(M=1, L=1, T=-3, I=-1), "magnetic_field": _d(M=1, T=-2, I=-1),
    "capacitance": _d(M=-1, L=-2, T=4, I=2), "resistance": _d(M=1, L=2, T=-3, I=-2),
    "inductance": _d(M=1, L=2, T=-2, I=-2), "permittivity": _d(M=-1, L=-3, T=4, I=2),
    "permeability": _d(M=1, L=1, T=-2, I=-2), "current_density": _d(I=1, L=-2),
    "entropy": _d(M=1, L=2, T=-2, Th=-1), "heat_capacity": _d(M=1, L=2, T=-2, Th=-1),
    "specific_heat": _d(L=2, T=-2, Th=-1), "thermal_conductivity": _d(M=1, L=1, T=-3, Th=-1),
    "heat_transfer_coefficient": _d(M=1, T=-3, Th=-1), "thermal_expansion": _d(Th=-1),
    "gravitational_parameter": _d(L=3, T=-2), "angle": DIMENSIONLESS,
    "newtonian_constant": _d(M=-1, L=3, T=-2),
}


def named_dimension(name: str) -> Dimension:
    key = name.strip().lower().replace(" ", "_").replace("-", "_")
    if key not in NAMED_DIMENSIONS:
        raise KeyError(f"unknown dimension name {name!r}")
    return NAMED_DIMENSIONS[key]