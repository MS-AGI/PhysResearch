"""Unit registry: named units with SI scale factors and a small unit-expression parser.

``parse_unit("kg*m^2/s^2")`` returns a :class:`Unit` (dimension + factor to the coherent SI unit).
SI prefixes are accepted on any unit that allows them (``km``, ``GeV``, ``mbar``, ``kpc``).
Temperatures are *differences/absolute kelvin* only: affine scales such as degC are rejected on purpose,
because ``degC`` arithmetic is ambiguous without a convention.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Dict, List, Tuple

from .dimensions import (
    AMOUNT, CURRENT, DIMENSIONLESS, LENGTH, LUMINOUS, MASS, TEMPERATURE, TIME,
    Dimension, DimensionError, named_dimension,
)

__all__ = ["Unit", "UnitError", "parse_unit", "as_unit", "as_dimension", "UNITS", "PREFIXES"]


class UnitError(ValueError):
    """Raised for an unknown or malformed unit expression."""


@dataclass(frozen=True)
class Unit:
    """A unit: its :class:`Dimension` and the factor converting it to the coherent SI unit."""

    dim: Dimension
    scale: float = 1.0
    name: str = ""

    def __post_init__(self) -> None:
        if not (isinstance(self.scale, (int, float)) and math.isfinite(self.scale) and self.scale > 0):
            raise UnitError(f"unit scale must be a positive finite number, got {self.scale!r}")
        if not self.name:
            object.__setattr__(self, "name", self.dim.si_unit_string() if self.scale == 1.0 else f"{self.scale:g}*{self.dim.si_unit_string()}")

    @staticmethod
    def _wrap(name: str) -> str:
        return f"({name})" if any(ch in name for ch in "*/ ^") else name

    def __mul__(self, other: "Unit") -> "Unit":
        if not isinstance(other, Unit):
            return NotImplemented
        a, b = self.name, other.name
        name = b if a == "1" else a if b == "1" else f"{a}*{b}"
        return Unit(self.dim * other.dim, self.scale * other.scale, name)

    def __truediv__(self, other: "Unit") -> "Unit":
        if not isinstance(other, Unit):
            return NotImplemented
        b = other.name
        name = self.name if b == "1" else f"{self.name}/{self._wrap(b)}"
        return Unit(self.dim / other.dim, self.scale / other.scale, name)

    def __pow__(self, p: Any) -> "Unit":
        f = p if isinstance(p, Fraction) else Fraction(p).limit_denominator(1000)
        if self.name == "1" or f == 1:
            name = self.name
        else:
            e = str(f) if f.denominator == 1 else f"({f})"
            name = f"{self._wrap(self.name)}^{e}"
        return Unit(self.dim ** f, self.scale ** float(f), name)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Unit) and self.dim == other.dim and math.isclose(self.scale, other.scale, rel_tol=1e-12)

    def __hash__(self) -> int:
        return hash(self.dim)

    def __str__(self) -> str:
        return self.name

    def __repr__(self) -> str:
        return f"Unit({self.name!r}, dim={self.dim!r}, scale={self.scale:g})"


def _d(**kw: Any) -> Dimension:
    return Dimension(**kw)


_ENERGY = _d(M=1, L=2, T=-2)
UNITS: Dict[str, Tuple[Dimension, float]] = {
    # SI base (the kilogram is the prefixed gram)
    "m": (LENGTH, 1.0), "g": (MASS, 1e-3), "s": (TIME, 1.0), "A": (CURRENT, 1.0),
    "K": (TEMPERATURE, 1.0), "mol": (AMOUNT, 1.0), "cd": (LUMINOUS, 1.0),
    # SI derived
    "Hz": (_d(T=-1), 1.0), "N": (_d(M=1, L=1, T=-2), 1.0), "Pa": (_d(M=1, L=-1, T=-2), 1.0),
    "J": (_ENERGY, 1.0), "W": (_d(M=1, L=2, T=-3), 1.0), "C": (_d(I=1, T=1), 1.0),
    "V": (_d(M=1, L=2, T=-3, I=-1), 1.0), "F": (_d(M=-1, L=-2, T=4, I=2), 1.0),
    "ohm": (_d(M=1, L=2, T=-3, I=-2), 1.0), "S": (_d(M=-1, L=-2, T=3, I=2), 1.0),
    "Wb": (_d(M=1, L=2, T=-2, I=-1), 1.0), "T": (_d(M=1, T=-2, I=-1), 1.0),
    "H": (_d(M=1, L=2, T=-2, I=-2), 1.0), "rad": (DIMENSIONLESS, 1.0), "sr": (DIMENSIONLESS, 1.0),
    # time
    "min": (TIME, 60.0), "h": (TIME, 3600.0), "day": (TIME, 86400.0), "d": (TIME, 86400.0),
    "yr": (TIME, 365.25 * 86400.0),
    # energy / atomic / particle
    "eV": (_ENERGY, 1.602176634e-19), "erg": (_ENERGY, 1e-7), "cal": (_ENERGY, 4.184),
    "u": (MASS, 1.66053906892e-27), "Da": (MASS, 1.66053906892e-27), "barn": (_d(L=2), 1e-28),
    # mechanics / fluids
    "dyn": (_d(M=1, L=1, T=-2), 1e-5), "bar": (_d(M=1, L=-1, T=-2), 1e5),
    "atm": (_d(M=1, L=-1, T=-2), 101325.0), "torr": (_d(M=1, L=-1, T=-2), 101325.0 / 760.0),
    "L": (_d(L=3), 1e-3), "poise": (_d(M=1, L=-1, T=-1), 0.1),
    # length / astronomy / imperial
    "angstrom": (LENGTH, 1e-10), "AU": (LENGTH, 1.495978707e11), "pc": (LENGTH, 3.0856775814913673e16),
    "ly": (LENGTH, 9.4607304725808e15), "in": (LENGTH, 0.0254), "ft": (LENGTH, 0.3048),
    "mi": (LENGTH, 1609.344), "lb": (MASS, 0.45359237), "Msun": (MASS, 1.98847e30),
    "deg": (DIMENSIONLESS, math.pi / 180.0),
}
_ALIASES = {"Ω": "ohm", "Å": "angstrom", "°": "deg", "μ": "u_", "Hz": "Hz"}
_NO_PREFIX = {"min", "h", "d", "day", "yr", "deg", "in", "ft", "mi", "lb", "atm", "Msun", "AU", "cal"}
PREFIXES: Dict[str, float] = {
    "Y": 1e24, "Z": 1e21, "E": 1e18, "P": 1e15, "T": 1e12, "G": 1e9, "M": 1e6, "k": 1e3, "h": 1e2,
    "da": 1e1, "d": 1e-1, "c": 1e-2, "m": 1e-3, "u": 1e-6, "µ": 1e-6, "μ": 1e-6, "n": 1e-9,
    "p": 1e-12, "f": 1e-15, "a": 1e-18, "z": 1e-21, "y": 1e-24,
}


def _lookup(token: str) -> Unit:
    token = _ALIASES.get(token, token)
    if token in UNITS:
        dim, scale = UNITS[token]
        return Unit(dim, scale, token)
    if token in ("degC", "degF", "celsius", "fahrenheit", "°C", "°F"):
        raise UnitError(f"{token!r} is an affine temperature scale and is not supported; use kelvin (K) "
                        "for absolute temperatures and temperature differences.")
    for prefix in sorted(PREFIXES, key=len, reverse=True):
        if token.startswith(prefix) and len(token) > len(prefix):
            rest = token[len(prefix):]
            if rest in UNITS and rest not in _NO_PREFIX:
                dim, scale = UNITS[rest]
                return Unit(dim, scale * PREFIXES[prefix], token)
    raise UnitError(f"unknown unit {token!r}")


_TOKEN = re.compile(r"\s*(\*\*|[*/^()+\-·]|\d+(?:\.\d+)?(?:[eE][-+]?\d+)?|[^\W\d][\w°µμ]*)")


def _tokenise(text: str) -> List[str]:
    out, pos = [], 0
    text = text.strip()
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if not m:
            raise UnitError(f"cannot parse unit expression {text!r} at {text[pos:]!r}")
        out.append(m.group(1))
        pos = m.end()
    return out


class _Parser:
    def __init__(self, tokens: List[str], text: str) -> None:
        self.t, self.i, self.text = tokens, 0, text

    def peek(self) -> str:
        return self.t[self.i] if self.i < len(self.t) else ""

    def next(self) -> str:
        tok = self.peek()
        self.i += 1
        return tok

    def expr(self) -> Unit:
        u = self.term()
        while True:
            tok = self.peek()
            if tok in ("*", "·"):
                self.next()
                u = u * self.term()
            elif tok == "/":
                self.next()
                u = u / self.term()
            elif tok and tok not in (")", "^", "**"):  # implicit multiplication: "kg m"
                u = u * self.term()
            else:
                return u

    def term(self) -> Unit:
        u = self.atom()
        if self.peek() in ("^", "**"):
            self.next()
            u = u ** self.exponent()
        return u

    def atom(self) -> Unit:
        tok = self.next()
        if tok == "(":
            u = self.expr()
            if self.next() != ")":
                raise UnitError(f"unbalanced parentheses in {self.text!r}")
            return u
        if not tok:
            raise UnitError(f"unexpected end of unit expression {self.text!r}")
        if re.fullmatch(r"\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", tok):
            val = float(tok)
            if val == 1.0:
                return Unit(DIMENSIONLESS, 1.0, "1")
            if val <= 0:
                raise UnitError(f"numeric factor in unit expression must be positive: {self.text!r}")
            return Unit(DIMENSIONLESS, val, tok)
        if tok in "*/^)+-":
            raise UnitError(f"unexpected {tok!r} in unit expression {self.text!r}")
        return _lookup(tok)

    def exponent(self) -> Fraction:
        paren = self.peek() == "("
        if paren:
            self.next()
        sign = 1
        if self.peek() in ("-", "+"):
            sign = -1 if self.next() == "-" else 1
        num = self.next()
        if not re.fullmatch(r"\d+(?:\.\d+)?", num or ""):
            raise UnitError(f"bad exponent in unit expression {self.text!r}")
        val = Fraction(num)
        if paren:
            if self.peek() == "/":
                self.next()
                den = self.next()
                if not re.fullmatch(r"\d+(?:\.\d+)?", den or "") or float(den) == 0.0:
                    raise UnitError(f"bad exponent denominator in unit expression {self.text!r}")
                val = val / Fraction(den)
            if self.next() != ")":
                raise UnitError(f"unbalanced parentheses in exponent of {self.text!r}")
        return sign * val


def parse_unit(text: str) -> Unit:
    """Parse e.g. ``"m/s^2"``, ``"kg*m^2/s^2"``, ``"GeV"``, ``"W/(m^2*K)"``; ``"1"`` is dimensionless."""
    if not isinstance(text, str) or not text.strip():
        raise UnitError("unit expression must be a non-empty string")
    p = _Parser(_tokenise(text), text)
    u = p.expr()
    if p.i != len(p.t):
        raise UnitError(f"unexpected trailing text in unit expression {text!r}")
    return Unit(u.dim, u.scale, text.strip())


def as_unit(spec: Any) -> Unit:
    """Coerce a unit expression, named dimension, :class:`Dimension` or :class:`Unit` to a :class:`Unit`."""
    if isinstance(spec, Unit):
        return spec
    if isinstance(spec, Dimension):
        return Unit(spec, 1.0, spec.si_unit_string() if not spec.is_dimensionless else "1")
    if hasattr(spec, "unit") and isinstance(getattr(spec, "unit"), Unit):
        return spec.unit
    if isinstance(spec, str):
        try:
            return parse_unit(spec)
        except UnitError as unit_err:
            try:
                return as_unit(named_dimension(spec))
            except KeyError:
                raise UnitError(f"{spec!r} is neither a unit nor a known dimension name ({unit_err})") from None
    raise UnitError(f"cannot interpret {spec!r} as a unit")


def as_dimension(spec: Any) -> Dimension:
    """Coerce a unit, quantity, unit string, dimension name or number (dimensionless) to a :class:`Dimension`."""
    if isinstance(spec, Dimension):
        return spec
    if isinstance(spec, bool):
        raise DimensionError("a bool is not a dimension")
    if isinstance(spec, (int, float)):
        return DIMENSIONLESS
    return as_unit(spec).dim