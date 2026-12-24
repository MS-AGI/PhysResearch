
"""Quantities: numbers (or arrays) that carry a unit and refuse to mix incompatible dimensions."""
from __future__ import annotations

import math
from typing import Any, Union

import numpy as np

from .dimensions import DIMENSIONLESS, Dimension, DimensionError
from .registry import Unit, as_unit, parse_unit

__all__ = ["Quantity", "Q"]


def _mag(value: Any) -> Any:
    arr = np.asarray(value, dtype=float)
    return float(arr) if arr.ndim == 0 else arr


class Quantity:
    """A magnitude with a unit.  Addition/comparison need equal dimensions; ``*`` ``/`` ``**`` compose units.

    >>> Quantity(3, "km") + Quantity(500, "m")
    3.5 km
    >>> (Quantity(1, "kg") * Quantity(9.81, "m/s^2")).to("N")
    9.81 N
    """

    __slots__ = ("_mag", "_unit")
    __array_ufunc__ = None  # make ``ndarray * Quantity`` defer to Quantity.__rmul__

    def __init__(self, magnitude: Any, unit: Union[str, Unit, Dimension, "Quantity"] = "1") -> None:
        self._unit = as_unit(unit)
        self._mag = _mag(magnitude)

    # -- accessors ------------------------------------------------------------
    @property
    def magnitude(self) -> Any:
        return self._mag

    @property
    def unit(self) -> Unit:
        return self._unit

    @property
    def dimension(self) -> Dimension:
        return self._unit.dim

    @property
    def dimensionless(self) -> bool:
        return self._unit.dim.is_dimensionless

    @property
    def si(self) -> Any:
        """Magnitude in the coherent SI unit of this dimension."""
        return self._mag * self._unit.scale

    def is_compatible_with(self, other: Any) -> bool:
        return isinstance(other, Quantity) and other.dimension == self.dimension

    # -- conversion -------------------------------------------------------------
    def to(self, unit: Union[str, Unit, Dimension]) -> "Quantity":
        target = as_unit(unit)
        if target.dim != self.dimension:
            raise DimensionError(f"cannot convert {self._unit} [{self.dimension}] to {target} [{target.dim}]")
        return Quantity(self.si / target.scale, target)

    def m_as(self, unit: Union[str, Unit, Dimension]) -> Any:
        """Magnitude expressed in ``unit``."""
        return self.to(unit).magnitude

    def to_si(self) -> "Quantity":
        return Quantity(self.si, Unit(self.dimension, 1.0, self.dimension.si_unit_string() if not self.dimensionless else "1"))

    # -- arithmetic -----------------------------------------------------------------
    def _coerce(self, other: Any, op: str) -> "Quantity":
        if isinstance(other, Quantity):
            if other.dimension != self.dimension:
                raise DimensionError(
                    f"cannot {op} {self} [{self.dimension}] and {other} [{other.dimension}]: incompatible dimensions")
            return other
        if self.dimensionless and isinstance(other, (int, float, np.ndarray, np.generic)):
            return Quantity(other, "1")
        raise DimensionError(f"cannot {op} a quantity with units ({self}) and a bare number {other!r}; "
                             "give the number units")

    def __add__(self, other: Any) -> "Quantity":
        o = self._coerce(other, "add")
        return Quantity(self._mag + o.si / self._unit.scale, self._unit)

    __radd__ = __add__

    def __sub__(self, other: Any) -> "Quantity":
        o = self._coerce(other, "subtract")
        return Quantity(self._mag - o.si / self._unit.scale, self._unit)

    def __rsub__(self, other: Any) -> "Quantity":
        o = self._coerce(other, "subtract")
        return Quantity(o.si / self._unit.scale - self._mag, self._unit)

    def __neg__(self) -> "Quantity":
        return Quantity(-self._mag, self._unit)

    def __pos__(self) -> "Quantity":
        return self

    def __abs__(self) -> "Quantity":
        return Quantity(np.abs(self._mag), self._unit)

    def __mul__(self, other: Any) -> "Quantity":
        if isinstance(other, Quantity):
            return Quantity(self._mag * other._mag, self._unit * other._unit)
        if isinstance(other, Unit):
            return Quantity(self._mag, self._unit * other)
        if isinstance(other, (list, tuple)):
            other = np.asarray(other, dtype=float)
        return Quantity(self._mag * other, self._unit)

    __rmul__ = __mul__

    def __truediv__(self, other: Any) -> "Quantity":
        if isinstance(other, Quantity):
            return Quantity(self._mag / other._mag, self._unit / other._unit)
        if isinstance(other, Unit):
            return Quantity(self._mag, self._unit / other)
        return Quantity(self._mag / other, self._unit)

    def __rtruediv__(self, other: Any) -> "Quantity":
        if isinstance(other, Quantity):
            return other.__truediv__(self)
        return Quantity(other / self._mag, Unit(DIMENSIONLESS, 1.0, "1") / self._unit)

    def __pow__(self, p: Any) -> "Quantity":
        if isinstance(p, Quantity):
            if not p.dimensionless:
                raise DimensionError("exponent must be dimensionless")
            p = p.si
        if not isinstance(p, (int, float)) or isinstance(p, bool):
            raise TypeError("a quantity can only be raised to a plain numeric power")
        return Quantity(self._mag ** p, self._unit ** p)

    def sqrt(self) -> "Quantity":
        return self ** 0.5

    # -- comparison ---------------------------------------------------------------------
    def _cmp_si(self, other: Any, op: str) -> Any:
        if isinstance(other, Quantity):
            if other.dimension != self.dimension:
                raise DimensionError(f"cannot compare {self} [{self.dimension}] with {other} [{other.dimension}]")
            return self.si, other.si
        if self.dimensionless and isinstance(other, (int, float, np.ndarray, np.generic)):
            return self.si, other
        raise DimensionError(f"cannot compare {self} with bare number {other!r}")

    def __eq__(self, other: object) -> Any:
        if not isinstance(other, (Quantity, int, float)):
            return NotImplemented
        try:
            a, b = self._cmp_si(other, "==")
        except DimensionError:
            return False
        return bool(np.all(np.isclose(a, b, rtol=1e-12, atol=0.0)))

    def __lt__(self, other: Any) -> Any:
        a, b = self._cmp_si(other, "<")
        return a < b

    def __le__(self, other: Any) -> Any:
        a, b = self._cmp_si(other, "<=")
        return a <= b

    def __gt__(self, other: Any) -> Any:
        a, b = self._cmp_si(other, ">")
        return a > b

    def __ge__(self, other: Any) -> Any:
        a, b = self._cmp_si(other, ">=")
        return a >= b

    __hash__ = None  # type: ignore[assignment]

    # -- misc ----------------------------------------------------------------------------
    def __float__(self) -> float:
        if not self.dimensionless:
            raise DimensionError(f"only a dimensionless quantity converts to float; {self} has dimension {self.dimension}")
        return float(self.si)

    def __len__(self) -> int:
        if isinstance(self._mag, float):
            raise TypeError("scalar quantity has no len()")
        return len(self._mag)

    def __getitem__(self, idx: Any) -> "Quantity":
        return Quantity(np.asarray(self._mag)[idx], self._unit)

    def __format__(self, spec: str) -> str:
        mag = format(self._mag, spec) if isinstance(self._mag, float) else np.array2string(self._mag)
        return f"{mag} {self._unit}" if str(self._unit) != "1" else mag

    def __str__(self) -> str:
        return format(self, ".12g")

    def __repr__(self) -> str:
        return str(self)


Q = Quantity