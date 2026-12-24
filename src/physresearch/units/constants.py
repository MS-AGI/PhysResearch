"""CODATA 2022 physical constants as :class:`Quantity` objects (with standard uncertainties).

Exact (SI-defining) constants have zero uncertainty.  ``physresearch.units.constants.c`` etc. are
:class:`Constant` instances: they behave as :class:`Quantity` and carry ``.uncertainty``, ``.exact``,
``.symbol`` and ``.name``.  Values do not depend on SciPy; the test-suite cross-checks them against
``scipy.constants``.
"""
from __future__ import annotations

import math
from typing import Dict, List

from .quantity import Quantity
from .registry import Unit, as_unit

__all__ = [
    "Constant", "CODATA_VERSION", "get_constant", "list_constants", "planck_units",
    "c", "h", "hbar", "e", "k_B", "N_A", "G", "alpha", "m_e", "m_p", "m_n", "m_u", "eps0", "mu0", "a0",
    "R_inf", "sigma_SB", "R", "F", "Z0", "mu_B", "r_e", "E_h", "g_n", "atm", "b_Wien", "eV",
    "GM_sun", "R_sun", "L_sun", "GM_earth", "R_earth",
]

CODATA_VERSION = "2022"
_REGISTRY: Dict[str, "Constant"] = {}


class Constant(Quantity):
    """A physical constant: a :class:`Quantity` plus symbol, name, and standard uncertainty."""

    def __init__(self, key: str, name: str, symbol: str, value: float, unit: str,
                 uncertainty: float = 0.0, note: str = "") -> None:
        super().__init__(value, unit)
        self.key, self.name, self.symbol, self.note = key, name, symbol, note
        self._unc = float(uncertainty)

    @property
    def exact(self) -> bool:
        return self._unc == 0.0

    @property
    def uncertainty(self) -> Quantity:
        """Absolute standard uncertainty (same unit as the value)."""
        return Quantity(self._unc, self.unit)

    @property
    def relative_uncertainty(self) -> float:
        return abs(self._unc / self.magnitude) if self.magnitude else 0.0

    def __repr__(self) -> str:
        tail = "(exact)" if self.exact else f"± {self._unc:.2g}"
        return f"{self.symbol} = {self.magnitude:.12g} {self.unit} {tail}"


def _add(key: str, name: str, symbol: str, value: float, unit: str, unc: float = 0.0, note: str = "") -> Constant:
    const = Constant(key, name, symbol, value, unit, unc, note)
    _REGISTRY[key] = const
    return const


# --- SI-defining (exact) ----------------------------------------------------------------------------
c = _add("c", "speed of light in vacuum", "c", 299792458.0, "m/s")
h = _add("h", "Planck constant", "h", 6.62607015e-34, "J*s")
hbar = _add("hbar", "reduced Planck constant", "ħ", 6.62607015e-34 / (2 * math.pi), "J*s")
e = _add("e", "elementary charge", "e", 1.602176634e-19, "C")
k_B = _add("k_B", "Boltzmann constant", "k_B", 1.380649e-23, "J/K")
N_A = _add("N_A", "Avogadro constant", "N_A", 6.02214076e23, "1/mol")
# --- measured -----------------------------------------------------------------------------------------
G = _add("G", "Newtonian constant of gravitation", "G", 6.67430e-11, "m^3/(kg*s^2)", 1.5e-15)
alpha = _add("alpha", "fine-structure constant", "α", 7.2973525643e-3, "1", 1.1e-12)
m_e = _add("m_e", "electron mass", "m_e", 9.1093837139e-31, "kg", 2.8e-40)
m_p = _add("m_p", "proton mass", "m_p", 1.67262192595e-27, "kg", 5.2e-37)
m_n = _add("m_n", "neutron mass", "m_n", 1.67492750056e-27, "kg", 8.5e-37)
m_u = _add("m_u", "atomic mass constant", "m_u", 1.66053906892e-27, "kg", 5.2e-37)
eps0 = _add("eps0", "vacuum electric permittivity", "ε₀", 8.8541878188e-12, "F/m", 1.4e-21)
mu0 = _add("mu0", "vacuum magnetic permeability", "μ₀", 1.25663706127e-6, "N/A^2", 2.0e-16)
a0 = _add("a0", "Bohr radius", "a₀", 5.29177210544e-11, "m", 8.2e-21)
R_inf = _add("R_inf", "Rydberg constant", "R_∞", 10973731.568157, "1/m", 1.2e-5)
Z0 = _add("Z0", "characteristic impedance of vacuum", "Z₀", 376.730313412, "ohm", 5.9e-8)
mu_B = _add("mu_B", "Bohr magneton", "μ_B", 9.2740100657e-24, "J/T", 2.9e-33)
r_e = _add("r_e", "classical electron radius", "r_e", 2.8179403205e-15, "m", 1.3e-24)
E_h = _add("E_h", "Hartree energy", "E_h", 4.3597447222060e-18, "J", 4.8e-30)
# --- derived from the exact constants (still exact) ---------------------------------------------------
sigma_SB = _add("sigma_SB", "Stefan–Boltzmann constant", "σ",
                2 * math.pi ** 5 * 1.380649e-23 ** 4 / (15 * 6.62607015e-34 ** 3 * 299792458.0 ** 2), "W/(m^2*K^4)")
R = _add("R", "molar gas constant", "R", 6.02214076e23 * 1.380649e-23, "J/(mol*K)")
F = _add("F", "Faraday constant", "F", 6.02214076e23 * 1.602176634e-19, "C/mol")
eV = _add("eV", "electron volt", "eV", 1.602176634e-19, "J")
b_Wien = _add("b_Wien", "Wien wavelength displacement constant", "b", 2.897771955185172e-3, "m*K")
# --- conventional / nominal values ------------------------------------------------------------------------
g_n = _add("g_n", "standard acceleration of gravity", "g_n", 9.80665, "m/s^2")
atm = _add("atm", "standard atmosphere", "atm", 101325.0, "Pa")
GM_sun = _add("GM_sun", "nominal solar mass parameter (IAU 2015)", "GM☉", 1.3271244e20, "m^3/s^2")
R_sun = _add("R_sun", "nominal solar radius (IAU 2015)", "R☉", 6.957e8, "m")
L_sun = _add("L_sun", "nominal solar luminosity (IAU 2015)", "L☉", 3.828e26, "W")
GM_earth = _add("GM_earth", "nominal terrestrial mass parameter (IAU 2015)", "GM⊕", 3.986004e14, "m^3/s^2")
R_earth = _add("R_earth", "nominal equatorial Earth radius (IAU 2015)", "R⊕", 6.3781e6, "m")


# Informal names accepted by get_constant (normalised: lower case, "-" and "_" read as spaces).
_ALIASES: Dict[str, str] = {
    "planck": "h", "speed of light": "c", "light speed": "c", "boltzmann": "k_B", "avogadro": "N_A",
    "gravitational constant": "G", "fine structure constant": "alpha", "electron mass": "m_e",
    "proton mass": "m_p", "neutron mass": "m_n", "bohr radius": "a0", "rydberg": "R_inf",
}


def get_constant(key: str) -> Constant:
    """Look a constant up by key (``"hbar"``) or alias (``"planck"``, ``"speed of light"``)."""
    k = key.strip()
    if k in _REGISTRY:
        return _REGISTRY[k]
    low = k.lower().replace("-", " ").replace("_", " ")
    if low in _ALIASES:
        return _REGISTRY[_ALIASES[low]]
    for const in _REGISTRY.values():
        if low in (const.key.lower().replace("_", " "), const.name.lower()):
            return const
    raise KeyError(f"unknown constant {key!r}; available: {', '.join(sorted(_REGISTRY))}")


def list_constants() -> List[Constant]:
    return list(_REGISTRY.values())


def planck_units() -> Dict[str, Quantity]:
    """Planck length, time, mass, temperature and energy."""
    lp = (hbar * G / c ** 3).sqrt()
    mp = (hbar * c / G).sqrt()
    return {
        "length": lp.to("m"), "time": (lp / c).to("s"), "mass": mp.to("kg"),
        "energy": (mp * c ** 2).to("J"), "temperature": (mp * c ** 2 / k_B).to("K"),
    }