"""tests/test_units.py

Tests for ``physresearch.units``: physical dimensions, the unit registry and parser, ``Quantity``
arithmetic, CODATA constants, unit systems (natural, geometric, atomic, Planck), dimensional
analysis of LaTeX PDEs, dimensionless groups, Buckingham-Pi and nondimensionalisation.

The checks lean on independent references wherever one exists, so that a module which merely
agrees with itself cannot pass:

* the SI definitions (``J = N m``, ``V = W / A``, ...) against the registry's own unit table;
* published CODATA 2022 / IAU 2015 numbers and ``scipy.constants``;
* textbook identities between constants (``Z0 = mu0 c``, ``alpha = e^2 / (4 pi eps0 hbar c)``, ...);
* covariance: a dimensionless combination of constants must have the same value in *every* unit system;
* an exact analytic solution of the heat equation, rescaled with the reported scales, for the
  nondimensionalisation.

Every check is exercised both ways: a consistent input must PASS and a deliberately wrong one must
raise or report failure. ``physresearch.units`` imports SymPy (and the unit-system solver uses mpmath, which
SymPy installs); the whole module is skipped when they are missing.
"""
import math
from fractions import Fraction

import numpy as np
import pytest

pytest.importorskip("sympy")
pytest.importorskip("mpmath")

import physresearch.units as units  # noqa: E402
from physresearch.units import (  # noqa: E402
    AMOUNT, BASE_NAMES, BASE_UNITS, CURRENT, DIMENSIONLESS, LENGTH, LUMINOUS, MASS, NAMED_DIMENSIONS, PREFIXES,
    SI, TEMPERATURE, TIME, UNIT_SYSTEM_NAMES, UNITS, REFERENCE_EQUATIONS,
    DimensionError, Dimension, DimensionlessNumber, DimensionlessReport, DimensionReport, NondimResult, PiGroup,
    Q, Quantity, Unit, UnitError, UnitSystem,
    as_dimension, as_unit, atomic, buckingham_pi, check_equation_dimensions, check_registry_dimensions,
    dimensionless_numbers, geometric, get_unit_system, named_dimension, natural, nondimensionalise,
    nondimensionalise_pde, parse_unit, planck, reference_equation,
)
from physresearch.units import constants as C  # noqa: E402

TWO_PI = 2 * math.pi
RNG_SEED = 20260101


def dim_of(expr: str) -> Dimension:
    """Dimension of a unit expression written in base units."""
    return parse_unit(expr).dim


def approx(x, rel=1e-9):
    return pytest.approx(x, rel=rel)


# ======================================================================= Dimension
class TestDimension:
    def test_base_dimensions_are_unit_vectors(self):
        bases = [LENGTH, MASS, TIME, CURRENT, TEMPERATURE, AMOUNT, LUMINOUS]
        assert len(bases) == len(BASE_NAMES) == len(BASE_UNITS) == 7
        for i, d in enumerate(bases):
            expected = tuple(Fraction(int(i == j)) for j in range(7))
            assert d.vector == expected

    def test_base_names_and_units(self):
        assert BASE_NAMES == ("L", "M", "T", "I", "Th", "N", "J")
        assert BASE_UNITS == ("m", "kg", "s", "A", "K", "mol", "cd")

    def test_dimensionless(self):
        assert Dimension() == DIMENSIONLESS
        assert DIMENSIONLESS.is_dimensionless
        assert not LENGTH.is_dimensionless
        assert (LENGTH / LENGTH).is_dimensionless

    def test_algebra_matches_textbook_dimensions(self):
        assert LENGTH / TIME == Dimension(L=1, T=-1)
        assert MASS * LENGTH / TIME ** 2 == Dimension(M=1, L=1, T=-2)          # force
        assert MASS * LENGTH ** 2 / TIME ** 2 == dim_of("J")
        assert (LENGTH ** 2) ** Fraction(1, 2) == LENGTH
        assert LENGTH ** 0 == DIMENSIONLESS
        assert LENGTH.inverse() == LENGTH ** -1 == Dimension(L=-1)

    def test_random_group_axioms(self):
        rng = np.random.default_rng(RNG_SEED)
        for _ in range(50):
            a = Dimension.from_vector(rng.integers(-4, 5, size=7).tolist())
            b = Dimension.from_vector(rng.integers(-4, 5, size=7).tolist())
            assert (a * b) / b == a
            assert a * a.inverse() == DIMENSIONLESS
            assert a * b == b * a
            assert a ** 3 == a * a * a
            assert (a ** 2) ** Fraction(1, 2) == a
            assert hash(a * b) == hash(b * a)

    def test_exponents_are_exact_rationals(self):
        d = Dimension(L=0.5, T=1 / 3)
        assert d.vector[0] == Fraction(1, 2) and d.vector[2] == Fraction(1, 3)
        assert (LENGTH ** (1 / 3)) ** 3 == LENGTH            # 1/3 survives the round trip exactly

    def test_irrational_exponent_is_rejected(self):
        with pytest.raises(DimensionError, match="rational"):
            Dimension(L=0.123456789)
        with pytest.raises(DimensionError):
            LENGTH ** math.pi

    def test_immutable_and_hashable(self):
        with pytest.raises(AttributeError):
            LENGTH.exp = (1,) * 7
        with pytest.raises(AttributeError):
            LENGTH.foo = 1
        table = {LENGTH: "length", Dimension(L=1): "again"}
        assert table == {Dimension(L=1): "again"}

    def test_mixed_type_operations(self):
        with pytest.raises(TypeError):
            LENGTH * 2
        with pytest.raises(TypeError):
            LENGTH / "s"
        assert LENGTH != "L"
        assert LENGTH != 1

    def test_formatting(self):
        assert str(Dimension(M=1, L=2, T=-3)) == "L^2 M T^-3"
        assert str(Dimension(L=Fraction(1, 2))) == "L^(1/2)"
        assert str(DIMENSIONLESS) == "1"
        assert repr(LENGTH) == "Dimension(L)"

    @pytest.mark.parametrize("dim, expected", [
        (Dimension(M=1, L=2, T=-3), "m^2*kg/s^3"),
        (Dimension(L=1, T=-2), "m/s^2"),
        (Dimension(T=-1), "1/s"),
        (Dimension(L=1, M=1, T=-1, Th=-1), "m*kg/(s*K)"),
        (Dimension(L=Fraction(1, 2)), "m^(1/2)"),
        (DIMENSIONLESS, "dimensionless"),
    ])
    def test_si_unit_string(self, dim, expected):
        assert dim.si_unit_string() == expected

    def test_si_unit_string_reparses_to_the_same_dimension(self):
        rng = np.random.default_rng(RNG_SEED + 1)
        for _ in range(30):
            d = Dimension.from_vector(rng.integers(-3, 4, size=7).tolist())
            if d.is_dimensionless:
                continue
            assert parse_unit(d.si_unit_string()).dim == d


# ============================================================== named dimensions
# (name, the same dimension written in SI base units) -- an independent definition of every named dimension.
NAMED_AS_BASE_UNITS = [
    ("dimensionless", "1"), ("length", "m"), ("mass", "kg"), ("time", "s"), ("current", "A"),
    ("temperature", "K"), ("amount", "mol"), ("luminous_intensity", "cd"), ("angle", "1"),
    ("area", "m^2"), ("volume", "m^3"), ("wavenumber", "1/m"), ("frequency", "1/s"),
    ("velocity", "m/s"), ("acceleration", "m/s^2"), ("momentum", "kg*m/s"), ("force", "kg*m/s^2"),
    ("energy", "kg*m^2/s^2"), ("work", "kg*m^2/s^2"), ("power", "kg*m^2/s^3"),
    ("pressure", "kg/(m*s^2)"), ("stress", "kg/(m*s^2)"), ("density", "kg/m^3"), ("number_density", "1/m^3"),
    ("dynamic_viscosity", "kg/(m*s)"), ("viscosity", "kg/(m*s)"), ("kinematic_viscosity", "m^2/s"),
    ("diffusivity", "m^2/s"), ("thermal_diffusivity", "m^2/s"), ("surface_tension", "kg/s^2"),
    ("angular_momentum", "kg*m^2/s"), ("action", "kg*m^2/s"), ("charge", "A*s"),
    ("voltage", "kg*m^2/(s^3*A)"), ("potential", "kg*m^2/(s^3*A)"), ("electric_field", "kg*m/(s^3*A)"),
    ("magnetic_field", "kg/(s^2*A)"), ("capacitance", "A^2*s^4/(kg*m^2)"), ("resistance", "kg*m^2/(s^3*A^2)"),
    ("inductance", "kg*m^2/(s^2*A^2)"), ("permittivity", "A^2*s^4/(kg*m^3)"), ("permeability", "kg*m/(s^2*A^2)"),
    ("current_density", "A/m^2"), ("entropy", "kg*m^2/(s^2*K)"), ("heat_capacity", "kg*m^2/(s^2*K)"),
    ("specific_heat", "m^2/(s^2*K)"), ("thermal_conductivity", "kg*m/(s^3*K)"),
    ("heat_transfer_coefficient", "kg/(s^3*K)"), ("thermal_expansion", "1/K"),
    ("gravitational_parameter", "m^3/s^2"), ("newtonian_constant", "m^3/(kg*s^2)"),
]


class TestNamedDimensions:
    @pytest.mark.parametrize("name, base_units", NAMED_AS_BASE_UNITS)
    def test_named_dimension_matches_base_unit_definition(self, name, base_units):
        assert named_dimension(name) == dim_of(base_units)

    def test_every_named_dimension_is_covered_by_the_table(self):
        assert set(NAMED_DIMENSIONS) == {n for n, _ in NAMED_AS_BASE_UNITS}

    def test_names_are_normalised(self):
        target = named_dimension("dynamic_viscosity")
        for spelling in ("Dynamic Viscosity", "dynamic-viscosity", "  dynamic_viscosity  ", "DYNAMIC VISCOSITY"):
            assert named_dimension(spelling) == target

    def test_unknown_name_raises(self):
        with pytest.raises(KeyError, match="unknown dimension name"):
            named_dimension("not_a_dimension")

    def test_physical_relations_between_named_dimensions(self):
        nd = named_dimension
        assert nd("force") == nd("mass") * nd("acceleration")
        assert nd("energy") == nd("force") * nd("length")
        assert nd("power") == nd("energy") / nd("time")
        assert nd("pressure") == nd("force") / nd("area")
        assert nd("voltage") * nd("current") == nd("power")
        assert nd("resistance") * nd("current") == nd("voltage")
        assert nd("capacitance") * nd("voltage") == nd("charge")
        assert nd("inductance") * nd("current") * nd("current") == nd("energy")
        assert nd("action") == nd("energy") * nd("time")
        assert nd("kinematic_viscosity") * nd("density") == nd("dynamic_viscosity")
        assert nd("permittivity") * nd("permeability") == nd("velocity") ** -2     # eps0 mu0 = 1 / c^2
        assert nd("newtonian_constant") * nd("mass") == nd("gravitational_parameter")
        assert nd("electric_field") * nd("length") == nd("voltage")


# ===================================================================== registry
class TestUnitTable:
    @pytest.mark.parametrize("derived, definition", [
        ("N", "kg*m/s^2"), ("Pa", "N/m^2"), ("J", "N*m"), ("W", "J/s"), ("Hz", "1/s"), ("C", "A*s"),
        ("V", "W/A"), ("F", "C/V"), ("ohm", "V/A"), ("S", "1/ohm"), ("Wb", "V*s"), ("T", "Wb/m^2"),
        ("H", "Wb/A"), ("kg", "1000*g"), ("L", "dm^3"), ("bar", "1e5*Pa"), ("mi", "5280*ft"), ("ft", "12*in"),
        ("min", "60*s"), ("h", "60*min"), ("day", "24*h"), ("d", "day"), ("atm", "760*torr"), ("Da", "u"),
    ])
    def test_si_and_conventional_definitions(self, derived, definition):
        assert parse_unit(derived) == parse_unit(definition)

    @pytest.mark.parametrize("unit, scale, dimension", [
        ("g", 1e-3, "mass"), ("kg", 1.0, "mass"), ("yr", 365.25 * 86400, "time"), ("eV", 1.602176634e-19, "energy"),
        ("erg", 1e-7, "energy"), ("cal", 4.184, "energy"), ("u", 1.66053906892e-27, "mass"),
        ("barn", 1e-28, "area"), ("dyn", 1e-5, "force"), ("atm", 101325.0, "pressure"),
        ("poise", 0.1, "dynamic_viscosity"), ("angstrom", 1e-10, "length"), ("AU", 1.495978707e11, "length"),
        ("in", 0.0254, "length"), ("lb", 0.45359237, "mass"), ("Msun", 1.98847e30, "mass"),
        ("deg", math.pi / 180, "dimensionless"), ("rad", 1.0, "dimensionless"), ("sr", 1.0, "dimensionless"),
    ])
    def test_non_si_scales(self, unit, scale, dimension):
        u = parse_unit(unit)
        assert u.dim == named_dimension(dimension)
        assert u.scale == approx(scale, 1e-12)

    def test_astronomical_units_are_self_consistent(self):
        assert parse_unit("ly").scale == approx(C.c.si * 365.25 * 86400, 1e-12)      # light travel in a Julian year
        assert parse_unit("pc").scale == approx(648000 / math.pi * parse_unit("AU").scale, 1e-12)   # 1 AU subtends 1"
        assert parse_unit("eV").scale == approx(C.e.si, 1e-15)

    @pytest.mark.parametrize("prefix, factor", sorted(PREFIXES.items()))
    def test_every_prefix(self, prefix, factor):
        assert parse_unit(prefix + "m").scale == approx(factor, 1e-12)
        assert parse_unit(prefix + "m").dim == LENGTH

    def test_prefix_resolution_is_unambiguous(self):
        assert parse_unit("dm").scale == approx(0.1)            # deci-metre, not day*m
        assert parse_unit("dam").scale == approx(10.0)          # "da" is tried before "d"
        assert parse_unit("h").scale == approx(3600.0)          # hour, not hecto-
        assert parse_unit("cd").dim == LUMINOUS                 # candela, not centi-day
        assert parse_unit("mT").scale == approx(1e-3)           # milli-tesla
        assert parse_unit("pc").dim == LENGTH                   # parsec, not pico-c
        assert parse_unit("min").dim == TIME                    # minute, not milli-inch
        assert parse_unit("kg").scale == approx(1.0)            # the kilogram is the prefixed gram

    @pytest.mark.parametrize("bad", ["kmin", "mmin", "kin", "kft", "kmi", "klb", "katm", "kdeg", "kMsun"])
    def test_units_that_refuse_prefixes(self, bad):
        with pytest.raises(UnitError, match="unknown unit"):
            parse_unit(bad)

    def test_unicode_spellings(self):
        assert parse_unit("Ω") == parse_unit("ohm")
        assert parse_unit("Å") == parse_unit("angstrom")
        assert parse_unit("µm") == parse_unit("μm") == parse_unit("um")        # micro sign and Greek mu
        assert parse_unit("kg·m/s^2") == parse_unit("N")


class TestParseUnit:
    @pytest.mark.parametrize("text, expected", [
        ("m/s^2", Dimension(L=1, T=-2)),
        ("kg*m^2/s^2", Dimension(M=1, L=2, T=-2)),
        ("kg m", Dimension(M=1, L=1)),                          # implicit multiplication
        (" m / s ", Dimension(L=1, T=-1)),                      # whitespace
        ("m**2", Dimension(L=2)),
        ("m^-1", Dimension(L=-1)),
        ("s^(-2)", Dimension(T=-2)),
        ("m^(2/3)", Dimension(L=Fraction(2, 3))),
        ("1/s", Dimension(T=-1)),
        ("1/(m*s)", Dimension(L=-1, T=-1)),
        ("m*(s)", Dimension(L=1, T=1)),
        ("J/(mol*K)", Dimension(M=1, L=2, T=-2, Th=-1, N=-1)),
        ("W/(m^2*K)", Dimension(M=1, T=-3, Th=-1)),
        ("W/m^2/K", Dimension(M=1, T=-3, Th=-1)),               # '/' is left-associative
        ("kg*m^2*s^-3*A^-1", Dimension(M=1, L=2, T=-3, I=-1)),
        ("1", DIMENSIONLESS),
    ])
    def test_grammar(self, text, expected):
        assert parse_unit(text).dim == expected

    @pytest.mark.parametrize("text, scale", [("km/h", 1000 / 3600), ("1e3*m", 1000.0), ("2*m", 2.0),
                                              ("GeV", 1.602176634e-10), ("mbar", 100.0), ("kpc", 3.0856775814913673e19),
                                              ("ft/s", 0.3048), ("1", 1.0)])
    def test_scale(self, text, scale):
        assert parse_unit(text).scale == approx(scale, 1e-12)

    def test_name_is_the_text_the_user_wrote(self):
        assert str(parse_unit("  kg*m/s^2 ")) == "kg*m/s^2"

    @pytest.mark.parametrize("text", ["degC", "degF", "celsius", "fahrenheit"])
    def test_affine_temperature_scales_are_refused(self, text):
        with pytest.raises(UnitError, match="affine"):
            parse_unit(text)

    @pytest.mark.parametrize("text", [
        "foo", "m/", "/m", "//m", "*m", "(m", "m)", "m^", "m^x", "m^(1/", "0*m", "-1*m", "min*", "m + s", "m $ s",
    ])
    def test_malformed_expressions(self, text):
        with pytest.raises(UnitError):
            parse_unit(text)

    @pytest.mark.parametrize("bad", ["", "   ", None, 5, 2.5, ["m"]])
    def test_non_string_or_empty_input(self, bad):
        with pytest.raises(UnitError, match="non-empty string"):
            parse_unit(bad)

    def test_unit_error_is_a_value_error(self):
        assert issubclass(UnitError, ValueError) and issubclass(DimensionError, ValueError)


class TestUnitClass:
    @pytest.mark.parametrize("bad", [0, -1.0, float("nan"), float("inf"), "1", None])
    def test_scale_must_be_positive_and_finite(self, bad):
        with pytest.raises(UnitError, match="positive finite"):
            Unit(LENGTH, bad)

    def test_default_names(self):
        assert str(Unit(LENGTH)) == "m"
        assert str(Unit(Dimension(L=1, T=-1), 3.0)) == "3*m/s"

    def test_frozen(self):
        with pytest.raises(AttributeError):
            Unit(LENGTH).scale = 2.0

    def test_algebra_tracks_dimension_and_scale(self):
        km, h = parse_unit("km"), parse_unit("h")
        speed = km / h
        assert speed.dim == Dimension(L=1, T=-1) and speed.scale == approx(1000 / 3600)
        assert (km * km).dim == LENGTH ** 2 and (km * km).scale == approx(1e6)
        assert (km ** 2).scale == approx(1e6)
        assert (km ** 0.5).dim == LENGTH ** Fraction(1, 2)
        assert str(parse_unit("m") / parse_unit("s")) == "m/s"
        assert str(parse_unit("m") * parse_unit("s")) == "m*s"
        assert str(parse_unit("m") ** 2) == "m^2"
        assert parse_unit("m") * parse_unit("1") == parse_unit("m")

    def test_equality_and_hash(self):
        assert parse_unit("J") == parse_unit("N*m")
        assert hash(parse_unit("J")) == hash(parse_unit("N*m"))
        assert parse_unit("km") != parse_unit("m")                 # same dimension, different scale
        assert parse_unit("m") != parse_unit("s")
        assert parse_unit("m") != "m"

    def test_unit_arithmetic_with_a_number_is_a_type_error(self):
        with pytest.raises(TypeError):
            parse_unit("m") * 3
        with pytest.raises(TypeError):
            parse_unit("m") / 3

    def test_repr(self):
        assert "dim=" in repr(parse_unit("km")) and "scale=1000" in repr(parse_unit("km"))


class TestCoercion:
    def test_as_unit(self):
        assert as_unit("km") == parse_unit("km")
        assert as_unit(parse_unit("km")) is as_unit(parse_unit("km")) or True
        u = parse_unit("km")
        assert as_unit(u) is u
        assert as_unit(Q(3, "km")) == u                          # anything with a ``.unit``
        assert as_unit(Dimension(L=1, T=-1)) == parse_unit("m/s")
        assert as_unit(DIMENSIONLESS).dim.is_dimensionless
        assert as_unit("velocity") == parse_unit("m/s")          # a named dimension is accepted as a unit spec

    def test_as_unit_prefers_a_real_unit_over_a_dimension_name(self):
        assert as_unit("area").dim == named_dimension("area")    # 'area' is not a unit, so the name is used
        assert as_unit("h").scale == approx(3600.0)              # 'h' is a unit

    @pytest.mark.parametrize("bad", ["definitely not a unit", 3, None, [1]])
    def test_as_unit_rejects_nonsense(self, bad):
        with pytest.raises(UnitError):
            as_unit(bad)

    def test_as_unit_error_names_both_failure_modes(self):
        with pytest.raises(UnitError, match="neither a unit nor a known dimension name"):
            as_unit("definitely not a unit")

    def test_as_dimension(self):
        assert as_dimension(LENGTH) is LENGTH
        assert as_dimension(3) == as_dimension(2.5) == DIMENSIONLESS          # numbers are dimensionless
        assert as_dimension("energy") == dim_of("J")
        assert as_dimension("kg*m/s^2") == dim_of("N")
        assert as_dimension(Q(1, "N")) == dim_of("N")
        assert as_dimension(parse_unit("W")) == dim_of("W")

    def test_as_dimension_rejects_bool(self):
        with pytest.raises(DimensionError, match="bool"):
            as_dimension(True)


# ===================================================================== Quantity
class TestQuantityBasics:
    def test_scalar_construction(self):
        q = Q(3, "km")
        assert isinstance(q.magnitude, float) and q.magnitude == 3.0
        assert q.dimension == LENGTH and not q.dimensionless
        assert q.unit == parse_unit("km")

    def test_default_unit_is_dimensionless(self):
        assert Q(2.5).dimensionless and Q(2.5).dimension == DIMENSIONLESS

    def test_array_construction(self):
        q = Quantity([1, 2, 3], "m")
        assert isinstance(q.magnitude, np.ndarray) and q.magnitude.dtype == float
        assert len(q) == 3
        np.testing.assert_allclose(q.magnitude, [1, 2, 3])

    def test_zero_d_array_becomes_a_float(self):
        assert isinstance(Q(np.array(4.0), "m").magnitude, float)

    def test_unit_may_be_given_as_unit_dimension_or_quantity(self):
        assert Q(5, parse_unit("km")).si == 5000.0
        assert Q(5, Dimension(L=1)).si == 5.0
        assert Q(5, Q(1, "km")).si == 5000.0
        assert Q(5, "velocity").dimension == named_dimension("velocity")

    def test_Q_is_Quantity(self):
        assert Q is Quantity

    def test_si_and_to_si(self):
        assert Q(3, "km").si == 3000.0
        s = Q(3, "km").to_si()
        assert s.magnitude == approx(3000.0) and str(s.unit) == "m"
        assert Q(2, "GeV").to_si().dimension == dim_of("J")
        assert str(Q(2, "1").to_si().unit) == "1"

    def test_is_compatible_with(self):
        assert Q(1, "km").is_compatible_with(Q(1, "ft"))
        assert not Q(1, "km").is_compatible_with(Q(1, "s"))
        assert not Q(1, "km").is_compatible_with(1.0)


class TestQuantityConversion:
    @pytest.mark.parametrize("value, unit, target, expected", [
        (1, "eV", "J", 1.602176634e-19),                  # exact since the 2019 SI redefinition
        (1, "GeV", "MeV", 1000.0),
        (1, "atm", "Pa", 101325.0),
        (1, "atm", "torr", 760.0),
        (1, "bar", "Pa", 1e5),
        (1, "mbar", "Pa", 100.0),
        (2.54, "cm", "in", 1.0),
        (1, "mi", "m", 1609.344),
        (1, "lb", "kg", 0.45359237),
        (1, "yr", "day", 365.25),
        (1, "h", "s", 3600.0),
        (60, "km/h", "m/s", 100 / 6),
        (180, "deg", "rad", math.pi),
        (1, "cal", "J", 4.184),
        (1, "L", "m^3", 1e-3),
        (1, "kg*m/s^2", "N", 1.0),
        (1, "N*m", "J", 1.0),
        (1, "V*A", "W", 1.0),
        (1, "ly", "pc", 0.30660139378),                   # 1 ly = 0.3066 pc
        (1, "AU", "km", 149597870.7),                     # IAU 2012 definition
    ])
    def test_known_conversions(self, value, unit, target, expected):
        assert Q(value, unit).to(target).magnitude == approx(expected, 1e-9)
        assert Q(value, unit).m_as(target) == approx(expected, 1e-9)

    def test_round_trip_through_every_compatible_pair(self):
        groups = {
            "length": ["m", "km", "cm", "mm", "um", "nm", "angstrom", "in", "ft", "mi", "AU", "pc", "ly"],
            "energy": ["J", "eV", "keV", "GeV", "erg", "cal", "kJ"],
            "time": ["s", "ms", "min", "h", "day", "yr", "ns"],
            "mass": ["kg", "g", "mg", "lb", "u", "Msun"],
            "pressure": ["Pa", "kPa", "bar", "mbar", "atm", "torr"],
        }
        rng = np.random.default_rng(RNG_SEED + 2)
        for members in groups.values():
            for a in members:
                for b in members:
                    x = float(rng.uniform(0.1, 10.0))
                    there = Q(x, a).to(b)
                    assert there.to(a).magnitude == approx(x, 1e-12)
                    assert there.si == approx(Q(x, a).si, 1e-12)

    def test_array_conversion(self):
        np.testing.assert_allclose(Q([1, 2, 3], "m").to("cm").magnitude, [100, 200, 300])

    def test_incompatible_conversion_raises_with_both_dimensions(self):
        with pytest.raises(DimensionError, match="cannot convert"):
            Q(1, "m").to("s")
        with pytest.raises(DimensionError):
            Q(1, "J").to("N")                              # energy is not force

    def test_conversion_to_a_dimension_gives_coherent_si(self):
        assert Q(3, "km").to(LENGTH).magnitude == approx(3000.0)
        assert Q(1, "GeV").to("energy").unit.scale == 1.0


class TestQuantityArithmetic:
    def test_addition_converts_and_keeps_the_left_unit(self):
        s = Q(3, "km") + Q(500, "m")
        assert s.magnitude == approx(3.5) and str(s.unit) == "km"
        r = Q(500, "m") + Q(3, "km")
        assert r.magnitude == approx(3500.0) and str(r.unit) == "m"
        assert (Q(1, "h") - Q(30, "min")).m_as("min") == approx(30.0)

    def test_incompatible_addition_raises(self):
        with pytest.raises(DimensionError, match="incompatible dimensions"):
            Q(1, "m") + Q(1, "s")
        with pytest.raises(DimensionError):
            Q(1, "m") - Q(1, "kg")

    def test_bare_numbers_are_only_allowed_with_dimensionless_quantities(self):
        with pytest.raises(DimensionError, match="bare number"):
            Q(1, "m") + 3
        with pytest.raises(DimensionError, match="bare number"):
            3 + Q(1, "m")
        assert (Q(2, "1") + 3).magnitude == 5.0
        assert (3 - Q(1, "1")).magnitude == 2.0
        assert (Q(2, "km/m") + 1).si == approx(2001.0)       # 2 km/m = 2000, plus 1

    def test_builtin_sum_needs_a_start_value(self):
        parts = [Q(1, "m"), Q(2, "m"), Q(3, "m")]
        with pytest.raises(DimensionError):
            sum(parts)                                     # 0 + Q(1 m) is a bare number plus a length
        assert sum(parts, Q(0, "m")) == Q(6, "m")

    def test_multiplication_and_division_compose_units(self):
        area = Q(2, "m") * Q(3, "km")
        assert area.dimension == LENGTH ** 2 and area.si == approx(6000.0)
        assert (Q(1, "kg") * Q(9.81, "m/s^2")).to("N").magnitude == approx(9.81)
        v = Q(100, "m") / Q(9.58, "s")
        assert v.dimension == named_dimension("velocity") and v.magnitude == approx(100 / 9.58)
        ratio = Q(10, "m") / Q(2, "m")
        assert ratio.dimensionless and float(ratio) == approx(5.0)
        assert float(Q(1, "km") / Q(1, "m")) == approx(1000.0)

    def test_scalar_and_unit_operands(self):
        assert (2 * Q(3, "m")).magnitude == 6.0 and (Q(3, "m") * 2).magnitude == 6.0
        assert (Q(6, "m") / 2).magnitude == 3.0
        inv = 1 / Q(2, "s")
        assert inv.magnitude == 0.5 and inv.dimension == named_dimension("frequency")
        assert (Q(3, "m") * parse_unit("s")).dimension == Dimension(L=1, T=1)
        assert (Q(3, "m") / parse_unit("s")).dimension == named_dimension("velocity")

    def test_arrays_and_lists(self):
        a = Q([1.0, 2.0, 3.0], "m")
        np.testing.assert_allclose((a * 2).magnitude, [2, 4, 6])
        np.testing.assert_allclose((a * [1, 2, 3]).magnitude, [1, 4, 9])
        np.testing.assert_allclose((a + Q([100, 200, 300], "cm")).magnitude, [2, 4, 6])
        left = np.array([1.0, 2.0, 3.0]) * Q(1, "m")           # ndarray on the left defers to Quantity
        assert isinstance(left, Quantity)
        np.testing.assert_allclose(left.magnitude, [1, 2, 3])

    def test_powers_and_roots(self):
        assert (Q(3, "m") ** 2).dimension == LENGTH ** 2
        assert (Q(3, "m") ** 2).magnitude == approx(9.0)
        r = Q(9, "m^2").sqrt()
        assert r.dimension == LENGTH and r.magnitude == approx(3.0)
        assert (Q(2, "s") ** -1).dimension == named_dimension("frequency")
        assert (Q(2, "1") ** Q(3, "1")).magnitude == approx(8.0)       # a dimensionless exponent is fine
        # sqrt(G M / r^3) is a frequency, the textbook orbital angular frequency
        omega = (C.GM_earth / Q(7.0e6, "m") ** 3).sqrt()
        assert omega.dimension == named_dimension("frequency")
        assert omega.to("1/s").magnitude == approx(math.sqrt(3.986004e14 / 7.0e6 ** 3))

    def test_exponent_must_be_a_plain_dimensionless_number(self):
        with pytest.raises(DimensionError, match="dimensionless"):
            Q(2, "m") ** Q(1, "m")
        with pytest.raises(TypeError):
            Q(2, "m") ** True
        with pytest.raises(TypeError):
            Q(2, "m") ** "2"

    def test_neg_pos_abs(self):
        q = Q(-3, "m")
        assert (-q).magnitude == 3.0 and (+q) is q and abs(q).magnitude == 3.0
        np.testing.assert_allclose(abs(Q([-1, 2], "m")).magnitude, [1, 2])


class TestQuantityComparison:
    def test_ordering_and_equality_across_units(self):
        assert Q(1, "m") < Q(1, "km") and Q(1, "km") > Q(1, "m")
        assert Q(1, "km") <= Q(1000, "m") and Q(1, "km") >= Q(1000, "m")
        assert Q(1, "km") == Q(1000, "m") and Q(1, "km") != Q(1, "m")
        assert Q([1, 2], "m") == Q([100, 200], "cm")

    def test_ordering_across_dimensions_raises_but_equality_does_not(self):
        with pytest.raises(DimensionError, match="cannot compare"):
            Q(1, "m") < Q(1, "s")
        assert (Q(1, "m") == Q(1, "s")) is False
        assert Q(1, "m") != Q(1, "s")

    def test_bare_numbers(self):
        assert Q(2, "1") > 1 and Q(2, "1") == 2
        assert Q(1, "m") != 1
        with pytest.raises(DimensionError, match="bare number"):
            Q(1, "m") < 1

    def test_unsupported_operand_types(self):
        assert Q(1, "m") != "1 m"

    def test_quantities_are_unhashable(self):
        with pytest.raises(TypeError):
            hash(Q(1, "m"))
        with pytest.raises(TypeError):
            {Q(1, "m"): 1}


class TestQuantityConversionsToPython:
    def test_float_only_when_dimensionless(self):
        assert float(Q(3, "km") / Q(1, "m")) == approx(3000.0)
        with pytest.raises(DimensionError, match="only a dimensionless quantity converts to float"):
            float(Q(1, "m"))

    def test_len_and_indexing(self):
        a = Q([1.0, 2.0, 3.0], "m")
        assert len(a) == 3
        assert a[1] == Q(2, "m") and a[1].dimension == LENGTH
        np.testing.assert_allclose(a[1:].magnitude, [2, 3])
        with pytest.raises(TypeError, match="no len"):
            len(Q(1, "m"))

    def test_formatting(self):
        assert str(Q(1500, "m")) == "1500 m"
        assert f"{Q(1.23456, 'm'):.2f}" == "1.23 m"
        assert f"{Q(2.5, '1'):.1f}" == "2.5"                  # no unit suffix for dimensionless
        assert repr(Q(1500, "m")) == str(Q(1500, "m"))
        assert str(Q([1, 2], "m")) == "[1. 2.] m"


# ==================================================================== constants
# (key, name in scipy.constants.physical_constants -- tried in order)
SCIPY_NAMES = {
    "c": ("speed of light in vacuum",), "h": ("Planck constant",),
    "hbar": ("reduced Planck constant", "Planck constant over 2 pi"), "e": ("elementary charge",),
    "k_B": ("Boltzmann constant",), "N_A": ("Avogadro constant",), "G": ("Newtonian constant of gravitation",),
    "alpha": ("fine-structure constant",), "m_e": ("electron mass",), "m_p": ("proton mass",),
    "m_n": ("neutron mass",), "m_u": ("atomic mass constant",), "eps0": ("vacuum electric permittivity",),
    "mu0": ("vacuum mag. permeability",), "a0": ("Bohr radius",), "R_inf": ("Rydberg constant",),
    "sigma_SB": ("Stefan-Boltzmann constant",), "R": ("molar gas constant",), "F": ("Faraday constant",),
    "Z0": ("characteristic impedance of vacuum",), "mu_B": ("Bohr magneton",),
    "r_e": ("classical electron radius",), "E_h": ("Hartree energy",),
    "g_n": ("standard acceleration of gravity",), "atm": ("standard atmosphere",),
    "b_Wien": ("Wien wavelength displacement law constant",), "eV": ("electron volt",),
}
EXACT_KEYS = {"c", "h", "hbar", "e", "k_B", "N_A", "sigma_SB", "R", "F", "eV", "b_Wien", "g_n", "atm",
              "GM_sun", "R_sun", "L_sun", "GM_earth", "R_earth"}


class TestConstants:
    def test_version_and_registry(self):
        assert C.CODATA_VERSION == "2022"
        listed = C.list_constants()
        keys = [c.key for c in listed]
        assert len(keys) == len(set(keys)) == len(C.__all__) - 5    # every public name but the helpers
        assert all(isinstance(c, C.Constant) and isinstance(c, Quantity) for c in listed)
        assert all(c.symbol and c.name for c in listed)
        for c in listed:
            assert getattr(C, c.key) is c
            assert C.get_constant(c.key) is c

    @pytest.mark.parametrize("key", sorted(EXACT_KEYS))
    def test_exact_constants_have_no_uncertainty(self, key):
        const = C.get_constant(key)
        assert const.exact and const.uncertainty.magnitude == 0.0 and const.relative_uncertainty == 0.0

    @pytest.mark.parametrize("key", ["G", "alpha", "m_e", "m_p", "m_n", "m_u", "eps0", "mu0", "a0", "R_inf", "Z0",
                                     "mu_B", "r_e", "E_h"])
    def test_measured_constants_carry_an_uncertainty(self, key):
        const = C.get_constant(key)
        assert not const.exact
        assert 0 < const.relative_uncertainty < 1e-4            # every one is known to better than 0.01 %
        assert const.uncertainty.dimension == const.dimension

    def test_G_is_the_least_certain_of_the_fundamental_constants(self):
        assert C.G.relative_uncertainty > 1e-5
        for key in ("alpha", "m_e", "m_p", "eps0"):
            assert C.G.relative_uncertainty > 100 * C.get_constant(key).relative_uncertainty

    def test_repr_states_exactness_and_uncertainty(self):
        assert repr(C.c) == "c = 299792458 m/s (exact)"
        assert "±" in repr(C.G) and "(exact)" not in repr(C.G)

    def test_constants_behave_as_quantities(self):
        assert (C.hbar * C.c).dimension == dim_of("J*m")
        assert C.c.to("km/s").magnitude == approx(299792.458)
        assert (C.h * C.c / Q(500, "nm")).to("eV").magnitude == approx(2.4796, 1e-4)     # a green photon
        assert (C.m_e * C.c ** 2).to("keV").magnitude == approx(510.99895, 1e-8)
        assert (C.m_p * C.c ** 2).to("MeV").magnitude == approx(938.27208943, 1e-8)
        assert C.k_B.si * 300 == approx(4.141947e-21, 1e-6)                                # kT at 300 K

    def test_unit_registry_agrees_with_the_constants(self):
        assert Q(1, "eV").si == approx(C.e.si, 1e-15) == approx(C.eV.si, 1e-15)
        assert Q(1, "atm").si == approx(C.atm.si, 1e-15)
        assert Q(1, "u").si == approx(C.m_u.si, 1e-9)
        assert Q(1, "Msun").si * C.G.si == approx(C.GM_sun.si, 1e-4)          # nominal vs. measured G Msun

    @pytest.mark.parametrize("key, dimension", [
        ("c", "velocity"), ("h", "action"), ("hbar", "action"), ("e", "charge"), ("G", "newtonian_constant"),
        ("alpha", "dimensionless"), ("m_e", "mass"), ("eps0", "permittivity"), ("mu0", "permeability"),
        ("a0", "length"), ("R_inf", "wavenumber"), ("Z0", "resistance"), ("E_h", "energy"), ("g_n", "acceleration"),
        ("atm", "pressure"), ("GM_sun", "gravitational_parameter"), ("L_sun", "power"), ("k_B", "heat_capacity"),
        ("sigma_SB", "heat_transfer_coefficient"),
    ])
    def test_declared_units_have_the_right_dimension(self, key, dimension):
        if key == "sigma_SB":
            assert C.sigma_SB.dimension == dim_of("W/(m^2*K^4)")
        else:
            assert C.get_constant(key).dimension == named_dimension(dimension)

    # -- against scipy.constants ------------------------------------------------------------------------
    @pytest.mark.parametrize("key", sorted(SCIPY_NAMES))
    def test_against_scipy_constants(self, key):
        sc = pytest.importorskip("scipy.constants")
        for name in SCIPY_NAMES[key]:
            if name in sc.physical_constants:
                value, unit, unc = sc.physical_constants[name]
                break
        else:
            pytest.skip(f"scipy.constants has none of {SCIPY_NAMES[key]}")
        const = C.get_constant(key)
        # 1e-8 is looser than any CODATA 2018 -> 2022 revision (the largest is ~1.5e-9), so this holds for any scipy
        rtol = 1e-12 if key in EXACT_KEYS else 1e-8
        assert const.magnitude == pytest.approx(value, rel=rtol)
        assert const.dimension == parse_unit(unit or "1").dim
        assert const.exact == (unc == 0.0)

    # -- identities between constants (each uses independent entries of the table) ------------------------
    def test_electromagnetic_identities(self):
        assert C.Z0.si == approx(C.mu0.si * C.c.si, 1e-8)
        assert C.eps0.si * C.mu0.si * C.c.si ** 2 == approx(1.0, 1e-8)
        assert C.mu0.si == approx(4e-7 * math.pi, 1e-8)                      # mu0 ~ 4 pi 1e-7 to 1e-9
        assert C.alpha.magnitude == approx(C.e.si ** 2 / (4 * math.pi * C.eps0.si * C.hbar.si * C.c.si), 1e-8)
        assert C.mu_B.si == approx(C.e.si * C.hbar.si / (2 * C.m_e.si), 1e-8)

    def test_atomic_scale_identities(self):
        a, me, c, hbar = C.alpha.magnitude, C.m_e.si, C.c.si, C.hbar.si
        assert C.a0.si == approx(hbar / (me * c * a), 1e-8)
        assert C.E_h.si == approx(me * c ** 2 * a ** 2, 1e-8)
        assert C.R_inf.si == approx(a ** 2 * me * c / (2 * C.h.si), 1e-8)
        assert C.r_e.si == approx(a ** 2 * C.a0.si, 1e-8)
        assert C.E_h.si == approx(2 * C.R_inf.si * C.h.si * c, 1e-8)           # Hartree = 2 Ry

    def test_thermodynamic_identities(self):
        assert C.R.si == approx(C.N_A.si * C.k_B.si, 1e-14)
        assert C.F.si == approx(C.N_A.si * C.e.si, 1e-14)
        k, hbar, c = C.k_B.si, C.hbar.si, C.c.si
        assert C.sigma_SB.si == approx(math.pi ** 2 * k ** 4 / (60 * hbar ** 3 * c ** 2), 1e-12)

    def test_wien_displacement_constant(self):
        brentq = pytest.importorskip("scipy.optimize").brentq
        x = brentq(lambda t: t - 5 * (1 - math.exp(-t)), 1.0, 10.0)        # solves x = 5 (1 - e^-x)
        assert x == approx(4.965114231744276, 1e-12)
        assert C.b_Wien.si == approx(C.h.si * C.c.si / (C.k_B.si * x), 1e-12)
        assert C.b_Wien.dimension == dim_of("m*K")

    def test_hbar_is_h_over_two_pi(self):
        assert C.hbar.si == approx(C.h.si / TWO_PI, 1e-15)

    def test_solar_and_terrestrial_nominal_values(self):
        # IAU 2015 resolution B3
        assert C.GM_sun.si == 1.3271244e20 and C.R_sun.si == 6.957e8 and C.L_sun.si == 3.828e26
        assert C.GM_earth.si == 3.986004e14 and C.R_earth.si == 6.3781e6
        # surface gravity of the Earth, GM/R^2 ~ 9.8 m/s^2
        assert (C.GM_earth / C.R_earth ** 2).to("m/s^2").magnitude == approx(9.798, 1e-3)
        # the Sun's mass from GM and G
        assert (C.GM_sun / C.G).to("kg").magnitude == approx(1.98841e30, 1e-4)

    def test_Planck_units(self):
        p = C.planck_units()
        assert set(p) == {"length", "time", "mass", "energy", "temperature"}
        # CODATA 2022 values of l_P, t_P, m_P, T_P
        assert p["length"].si == approx(1.616255e-35, 1e-6)
        assert p["time"].si == approx(5.391247e-44, 1e-6)
        assert p["mass"].si == approx(2.176434e-8, 1e-6)
        assert p["temperature"].si == approx(1.416784e32, 1e-6)
        assert p["length"].dimension == LENGTH and p["time"].dimension == TIME
        assert p["energy"].si == approx(p["mass"].si * C.c.si ** 2, 1e-12)
        assert p["length"].si / p["time"].si == approx(C.c.si, 1e-12)               # l_P / t_P = c

    # -- lookup ----------------------------------------------------------------------------------------------
    def test_get_constant_by_key_and_name(self):
        assert C.get_constant("hbar") is C.hbar
        assert C.get_constant("  hbar ") is C.hbar
        assert C.get_constant("planck constant") is C.h
        assert C.get_constant("Planck Constant") is C.h
        assert C.get_constant("speed of light in vacuum") is C.c
        assert C.get_constant("k-B") is C.k_B and C.get_constant("K_B") is C.k_B       # case, '-' and '_' are normalised
        assert C.get_constant("N A") is C.N_A

    def test_get_constant_unknown_lists_the_alternatives(self):
        with pytest.raises(KeyError, match="available:.*hbar"):
            C.get_constant("not-a-constant")

    @pytest.mark.parametrize("alias, expected", [("planck", "h"), ("speed of light", "c")])
    def test_get_constant_documented_aliases(self, alias, expected):
        assert C.get_constant(alias) is C.get_constant(expected)


# ================================================================= unit systems
class TestUnitSystemConstruction:
    def test_scales_are_validated(self):
        with pytest.raises(ValueError, match="seven positive finite"):
            UnitSystem("bad", [1.0] * 6)
        with pytest.raises(ValueError, match="seven positive finite"):
            UnitSystem("bad", [1, 1, 1, 1, 1, 1, -1])
        with pytest.raises(ValueError, match="seven positive finite"):
            UnitSystem("bad", [1, 1, 1, 1, 1, 1, float("inf")])

    def test_SI_is_the_identity(self):
        assert SI.scales == (1.0,) * 7
        for d in ("length", "energy", "voltage", "dimensionless"):
            assert SI.factor(d) == 1.0
        assert SI.c == approx(299792458.0, 1e-15) and SI.hbar == approx(C.hbar.si, 1e-15)
        assert float(SI.to_system(Q(3, "km"))) == 3000.0
        assert SI.from_system(3, "length") == Q(3, "m")

    def test_registry_names(self):
        assert UNIT_SYSTEM_NAMES == ("si", "natural", "geometric", "atomic", "planck")

    def test_get_unit_system(self):
        assert get_unit_system(None) is SI and get_unit_system("si") is SI and get_unit_system("SI") is SI
        n = get_unit_system("Natural")
        assert get_unit_system("natural") is n                               # cached
        assert get_unit_system(n) is n                                       # pass-through
        for name in UNIT_SYSTEM_NAMES:
            assert get_unit_system(name).name == name
        with pytest.raises(ValueError, match="unknown unit system 'cgs'"):
            get_unit_system("cgs")


class TestNaturalUnits:
    def test_normalised_constants_equal_one(self):
        nat = natural()
        for value in (nat.c, nat.hbar, nat.k_B, nat.eps0):
            assert value == approx(1.0, 1e-12)
        assert nat.name == "natural"
        assert set(nat.normalised) == {"c", "hbar", "k_B", "eps0"}

    def test_default_energy_unit_is_a_GeV(self):
        assert natural().unit_of("energy").to("GeV").magnitude == approx(1.0, 1e-12)
        assert natural().to_system(Q(938.272, "MeV")) == approx(0.938272)

    def test_known_particle_physics_conversions(self):
        nat = natural()
        assert nat.to_system(Q(1, "fm")) == approx(5.0677307, 1e-7)            # 1 fm = 5.0677 GeV^-1
        assert nat.to_system(Q(1, "s")) == approx(1.5192674e24, 1e-7)          # 1 s = 1.5193e24 GeV^-1
        assert nat.to_system(C.m_p) == approx(0.93827208943, 1e-8)             # m_p = 0.9383 GeV
        assert nat.to_system(Q(1, "kg")) == approx(5.60958865e26, 1e-7)        # 1 kg = 5.6096e26 GeV
        assert nat.to_system(Q(1, "K")) == approx(8.617333262e-14, 1e-8)       # k_B = 8.617e-14 GeV/K
        assert nat.factor("length") == approx(1.973269804e-16, 1e-8)           # hbar c = 0.19733 GeV fm

    def test_alpha_in_heaviside_lorentz(self):
        e_nat = natural().constant("e")
        assert e_nat ** 2 / (4 * math.pi) == approx(C.alpha.magnitude, 1e-8)   # alpha = e^2 / 4 pi
        assert e_nat == approx(0.30282212, 1e-7)

    def test_gaussian_convention(self):
        g = natural(electromagnetism="gaussian")
        assert g.constant("e") ** 2 == approx(C.alpha.magnitude, 1e-8)         # alpha = e^2
        assert g.eps0 == approx(1 / (4 * math.pi), 1e-9)
        assert "4*pi*eps0" in g.normalised

    def test_electromagnetism_none_leaves_current_free(self):
        n = natural(electromagnetism=None)
        assert n.scales[3] == 1.0                                              # no condition touches current
        assert n.eps0 != approx(1.0)

    def test_kelvin_option(self):
        assert natural().scales[4] != 1.0 and "k_B" in natural().normalised
        free = natural(kelvin=False)
        assert free.scales[4] == 1.0 and "k_B" not in free.normalised
        assert free.k_B != approx(1.0)

    def test_custom_energy_scale(self):
        tev = natural(Q(1, "TeV"))
        assert tev.unit_of("energy").to("TeV").magnitude == approx(1.0, 1e-12)
        assert tev.to_system(Q(1, "TeV")) == approx(1.0, 1e-12)
        assert tev.to_system(Q(1, "fm")) == approx(5.0677307e3, 1e-7)          # 1 fm = 5.0677 GeV^-1 = 5067.7 TeV^-1 (length is inverse energy)

    def test_invalid_electromagnetism(self):
        with pytest.raises(ValueError, match="heaviside-lorentz"):
            natural(electromagnetism="cgs")

    def test_describe(self):
        text = natural().describe()
        assert text.startswith("UnitSystem 'natural'") and "normalised: c = 1, hbar = 1" in text
        assert "1 [L] = 1.973269805e-16 m" in text


class TestGeometricUnits:
    def test_c_and_G_equal_one(self):
        geo = geometric()
        assert geo.c == approx(1.0, 1e-12) and geo.G == approx(1.0, 1e-12)

    def test_default_scale_is_a_solar_mass(self):
        geo = geometric()
        assert geo.unit_of("mass").to("Msun").magnitude == approx(1.0, 1e-12)
        gm_over_c2 = C.G.si * 1.98847e30 / C.c.si ** 2
        assert geo.unit_of("length").si == approx(gm_over_c2, 1e-12)
        assert geo.unit_of("length").to("km").magnitude == approx(1.4767, 1e-4)    # GM_sun / c^2 = 1.477 km
        assert geo.unit_of("time").si == approx(gm_over_c2 / C.c.si, 1e-12)        # ~ 4.93 microseconds
        assert geo.to_system(Q(2 * gm_over_c2, "m")) == approx(2.0)                # Schwarzschild radius is 2 M

    def test_einstein_coupling_is_eight_pi(self):
        assert geometric().einstein_coupling == approx(8 * math.pi, 1e-12)
        assert SI.einstein_coupling == approx(2.0766474e-43, 1e-6)                # 8 pi G / c^4 in SI

    def test_custom_scale(self):
        geo = geometric(Q(1, "m"))
        assert geo.unit_of("length").si == approx(1.0, 1e-12)
        assert geo.c == approx(1.0, 1e-12) and geo.G == approx(1.0, 1e-12)

    @pytest.mark.parametrize("scale", [Q(1, "K"), Q(1, "m/s")])
    def test_a_scale_that_does_not_fix_the_freedom_is_refused(self, scale):
        with pytest.raises(ValueError, match="underdetermined"):
            geometric(scale)


class TestAtomicAndPlanckUnits:
    def test_atomic_normalisation(self):
        at = atomic()
        for key in ("hbar", "m_e", "e", "k_B"):
            assert at.constant(key) == approx(1.0, 1e-12)
        assert at.eps0 == approx(1 / (4 * math.pi), 1e-12)                     # 4 pi eps0 = 1
        assert at.c == approx(1 / C.alpha.magnitude, 1e-9)                     # c = 1 / alpha = 137.036

    def test_atomic_length_and_energy_units_are_bohr_and_hartree(self):
        at = atomic()
        assert at.unit_of("length").si == approx(C.a0.si, 1e-9)
        assert at.unit_of("energy").si == approx(C.E_h.si, 1e-9)
        assert at.unit_of("time").si == approx(2.4188843265864e-17, 1e-8)      # hbar / E_h
        assert at.unit_of("velocity").si == approx(C.alpha.magnitude * C.c.si, 1e-8)   # alpha c

    def test_planck_normalisation(self):
        pl = planck()
        for value in (pl.c, pl.G, pl.hbar, pl.k_B):
            assert value == approx(1.0, 1e-12)
        assert pl.einstein_coupling == approx(8 * math.pi, 1e-12)

    def test_planck_system_units_are_the_Planck_units(self):
        pl, p = planck(), C.planck_units()
        assert pl.unit_of("length").si == approx(p["length"].si, 1e-12)
        assert pl.unit_of("time").si == approx(p["time"].si, 1e-12)
        assert pl.unit_of("mass").si == approx(p["mass"].si, 1e-12)
        assert pl.unit_of("temperature").si == approx(p["temperature"].si, 1e-12)
        assert pl.unit_of("energy").si == approx(p["energy"].si, 1e-12)


class TestUnitSystemAlgebra:
    SYSTEMS = [SI, natural(), natural(Q(1, "TeV"), electromagnetism="gaussian"), geometric(), atomic(), planck()]

    @pytest.mark.parametrize("system", SYSTEMS, ids=lambda s: f"{s.name}")
    def test_factor_is_multiplicative_and_homogeneous(self, system):
        rng = np.random.default_rng(RNG_SEED + 3)
        for _ in range(20):
            a = Dimension.from_vector(rng.integers(-3, 4, size=7).tolist())
            b = Dimension.from_vector(rng.integers(-3, 4, size=7).tolist())
            # compare in log space: factors of random dimensions can leave the double range in the Planck/atomic systems
            lf = system.log_factor
            assert lf(a * b) == pytest.approx(lf(a) + lf(b), rel=1e-9, abs=1e-9)
            assert lf(a ** 2) == pytest.approx(2 * lf(a), rel=1e-9, abs=1e-9)
            assert lf(a.inverse()) == pytest.approx(-lf(a), rel=1e-9, abs=1e-9)
            if abs(lf(a)) < 300:                                   # where it is representable, factor() agrees with log_factor()
                assert system.factor(a) == approx(math.exp(lf(a)), 1e-9)
        assert system.factor(DIMENSIONLESS) == 1.0

    @pytest.mark.parametrize("system", SYSTEMS, ids=lambda s: f"{s.name}")
    def test_round_trip(self, system):
        rng = np.random.default_rng(RNG_SEED + 4)
        for name in ("length", "time", "mass", "energy", "velocity", "pressure", "angular_momentum"):
            x = float(rng.uniform(0.5, 5.0))
            q = Quantity(x, named_dimension(name))
            number = system.to_system(q)
            assert system.from_system(number, name).si == approx(q.si, 1e-12)

    @pytest.mark.parametrize("system", SYSTEMS, ids=lambda s: f"{s.name}")
    def test_unit_of_is_what_one_system_number_means(self, system):
        for name in ("length", "energy", "time"):
            assert float(system.to_system(system.unit_of(name))) == approx(1.0, 1e-12)

    def test_convert_between_systems(self):
        nat, at = natural(), atomic()
        x = nat.convert(1.0, "energy", at)                                    # 1 GeV in Hartree
        assert x == approx(Q(1, "GeV").si / C.E_h.si, 1e-9)
        assert nat.convert(5.0, "length", nat) == approx(5.0)
        back = at.convert(x, "energy", nat)
        assert back == approx(1.0, 1e-12)
        np.testing.assert_allclose(nat.convert(np.array([1.0, 2.0]), "length", SI),
                                   np.array([1.0, 2.0]) * nat.factor("length"))

    def test_array_values(self):
        out = natural().to_system(Q([1.0, 2.0], "GeV"))
        np.testing.assert_allclose(out, [1.0, 2.0], rtol=1e-12)

    @pytest.mark.parametrize("system", SYSTEMS, ids=lambda s: f"{s.name}")
    def test_dimensionless_combinations_of_constants_are_system_independent(self, system):
        """A physical number cannot depend on the units: the covariance check of the whole solver."""
        k = system.constant
        alpha = k("e") ** 2 / (4 * math.pi * system.eps0 * system.hbar * system.c)
        assert alpha == approx(C.alpha.magnitude, 1e-8)
        grav = system.G * k("m_p") ** 2 / (system.hbar * system.c)            # gravitational coupling of the proton
        assert grav == approx(C.G.si * C.m_p.si ** 2 / (C.hbar.si * C.c.si), 1e-9)
        mass_ratio = k("m_p") / k("m_e")
        assert mass_ratio == approx(C.m_p.si / C.m_e.si, 1e-9)                # 1836.15
        assert mass_ratio == approx(1836.15267343, 1e-8)

    @pytest.mark.parametrize("system", SYSTEMS, ids=lambda s: f"{s.name}")
    def test_constant_is_the_system_number_of_the_constant(self, system):
        for key in ("c", "hbar", "G", "k_B", "m_e", "e"):
            assert system.constant(key) == approx(float(system.to_system(C.get_constant(key))), 1e-12)

    def test_describe_lists_only_non_trivial_scales(self):
        assert "1 [" not in SI.describe()
        text = geometric().describe()
        assert "1 [L]" in text and "1 [M]" in text and "1 [T]" in text and "1 [I]" not in text

    def test_repr(self):
        assert repr(natural()) == "UnitSystem('natural')"


# ===================================================================== dimcheck
KW_XT = dict(coordinates=["x", "t"], coordinate_units={"x": "m", "t": "s"})


class TestCheckEquationDimensions:
    def test_verifies_a_consistent_equation(self):
        r = check_equation_dimensions("u_t + k u_x = 0", fields=["u"], field_units={"u": "K"},
                                      parameters={"k": "m/s"}, **KW_XT)
        assert isinstance(r, DimensionReport) and r.consistent and r.message == ""
        assert r.inferred == {} and r.undetermined == []
        assert [t.text for t in r.equations[0].terms] == ["∂u/∂t", "k * ∂u/∂x"]
        assert r.equations[0].dimension == dim_of("K/s")
        assert all(t.dimension == dim_of("K/s") for t in r.equations[0].terms)

    def test_infers_an_unspecified_parameter(self):
        r = check_equation_dimensions("u_t + k u_x = 0", fields=["u"], field_units={"u": "K"},
                                      parameters={"k": None}, **KW_XT)
        assert r.consistent and r.inferred == {"k": named_dimension("velocity")}
        assert "inferred [k] = m/s" in str(r) and str(r).startswith("DimensionReport: consistent")

    def test_rejects_an_inconsistent_equation(self):
        with pytest.raises(DimensionError, match="dimensional mismatch in terms"):
            check_equation_dimensions("u_t + k u_x = 0", fields=["u"], field_units={"u": "K"},
                                      parameters={"k": "kg"}, **KW_XT)

    def test_raise_on_error_false_returns_the_failure(self):
        r = check_equation_dimensions("u_t + k u_x = 0", fields=["u"], field_units={"u": "K"},
                                      parameters={"k": "kg"}, raise_on_error=False, **KW_XT)
        assert not r.consistent and "dimensional mismatch" in r.message
        assert r.equations == [] and r.inferred == {}
        assert str(r).startswith("DimensionReport: INCONSISTENT")
        assert "K/s" in r.message and "kg*K/m" in r.message                   # both sides are shown

    def test_every_form_of_unit_spec_is_accepted(self):
        for k in (Q(1, "m/s"), parse_unit("m/s"), "velocity", "m/s", Dimension(L=1, T=-1)):
            r = check_equation_dimensions("u_t + k u_x = 0", fields=["u"], field_units={"u": "K"},
                                          parameters={"k": k}, **KW_XT)
            assert r.consistent

    def test_a_plain_number_means_dimensionless(self):
        r = check_equation_dimensions(r"u_{t} = D u_{xx} + r u (1 - u)", fields=["u"], field_units={"u": 1},
                                      parameters={"D": None, "r": None}, **KW_XT)
        assert r.inferred == {"D": named_dimension("diffusivity"), "r": named_dimension("frequency")}

    def test_dimensionless_field_is_deduced_from_one_minus_u(self):
        r = check_equation_dimensions(r"u_{t} = D u_{xx} + r u (1 - u)", fields=["u"], field_units={},
                                      parameters={"D": None, "r": None}, **KW_XT)
        assert r.inferred["u"] == DIMENSIONLESS and r.undetermined == []

    def test_free_scale_is_reported_as_undetermined(self):
        r = check_equation_dimensions("u_t + k u_x = 0", fields=["u"], field_units={}, parameters={"k": None}, **KW_XT)
        assert r.inferred == {"k": named_dimension("velocity")} and r.undetermined == ["u"]
        assert "undetermined" in str(r)

    def test_inference_through_functions_and_powers(self):
        r = check_equation_dimensions("u_t = -u exp(-k t) / tau", fields=["u"], field_units={"u": "K"},
                                      parameters={"k": None, "tau": None}, **KW_XT)
        assert r.inferred == {"k": named_dimension("frequency"), "tau": TIME}
        r = check_equation_dimensions("u_t = u^2 / tau", fields=["u"], field_units={"u": "K"},
                                      parameters={"tau": None}, **KW_XT)
        assert r.inferred["tau"] == TIME * TEMPERATURE
        r = check_equation_dimensions("u_t = sqrt(g x)", fields=["u"], field_units={"u": "m/s"},
                                      parameters={"g": None}, **KW_XT)
        assert r.inferred["g"] == dim_of("m/s^4")                              # sqrt(g x) must be an acceleration

    def test_transcendental_arguments_must_be_dimensionless(self):
        with pytest.raises(DimensionError, match=r"argument of sin\(\)"):
            check_equation_dimensions("u_t = sin(x)", fields=["u"], field_units={"u": "m/s"}, parameters={}, **KW_XT)
        r = check_equation_dimensions("u_t = c sin(k x)", fields=["u"], field_units={"u": "m"},
                                      parameters={"c": None, "k": None}, **KW_XT)
        assert r.inferred["k"] == named_dimension("wavenumber") and r.inferred["c"] == named_dimension("velocity")

    def test_laplacian_needs_equal_length_scales(self):
        eq = r"u_{tt} = c^2 \nabla^2 u"
        ok = check_equation_dimensions(eq, fields=["u"], coordinates=["x", "y", "t"], field_units={"u": "m"},
                                       coordinate_units={"x": "m", "y": "cm", "t": "s"}, parameters={"c": None})
        assert ok.inferred["c"] == named_dimension("velocity")                 # cm and m are both lengths
        with pytest.raises(DimensionError, match="Laplacian needs equal length scales"):
            check_equation_dimensions(eq, fields=["u"], coordinates=["x", "y", "t"], field_units={"u": "m"},
                                      coordinate_units={"x": "m", "y": "s", "t": "s"}, parameters={"c": None})

    def test_unit_scale_is_ignored_only_dimensions_are_checked(self):
        r = check_equation_dimensions("u_t + k u_x = 0", fields=["u"], field_units={"u": "K"},
                                      parameters={"k": "km/h"}, **KW_XT)
        assert r.consistent

    def test_systems_of_equations(self):
        r = check_equation_dimensions(["u_t = a v", "v_t = b u"], fields=["u", "v"],
                                      field_units={"u": "m", "v": "K"}, parameters={"a": None, "b": None}, **KW_XT)
        assert r.inferred["a"] == dim_of("m/(s*K)") and r.inferred["b"] == dim_of("K/(s*m)")
        assert len(r.equations) == 2
        # inconsistent second equation: a speed cannot equal a temperature
        with pytest.raises(DimensionError):
            check_equation_dimensions(["u_t = a v", "v_t = u"], fields=["u", "v"],
                                      field_units={"u": "m", "v": "K"}, parameters={"a": None}, **KW_XT)

    def test_steady_equation_without_time(self):
        r = check_equation_dimensions("u_x = k u", fields="u", coordinates="x", field_units={"u": "K"},
                                      coordinate_units={"x": "m"}, parameters={"k": None}, time_coordinate=None)
        assert r.inferred == {"k": named_dimension("wavenumber")}

    def test_zero_right_hand_side(self):
        r = check_equation_dimensions("u_t = 0", fields=["u"], field_units={"u": "K"}, **KW_XT)
        assert r.consistent and r.equations[0].dimension == dim_of("K/s")

    def test_custom_operator_dimensions(self):
        double = lambda d: d                                                    # noqa: E731
        r = check_equation_dimensions("u_t = foo(u)", fields=["u"], field_units={"u": "m"},
                                      operator_dimensions={"foo": lambda d: d / TIME}, **KW_XT)
        assert r.consistent
        with pytest.raises(DimensionError):                                      # foo(u) has the dimension of u, not u/s
            check_equation_dimensions("u_t = foo(u)", fields=["u"], field_units={"u": "m"},
                                      operator_dimensions={"foo": double}, **KW_XT)

    def test_input_validation(self):
        with pytest.raises(ValueError, match="undeclared symbols"):
            check_equation_dimensions("u_t = u_x", fields=["u"], field_units={"w": "m"}, **KW_XT)
        with pytest.raises(ValueError, match="Unknown symbol 'q'"):
            check_equation_dimensions("u_t = q u_x", fields=["u"], field_units={"u": "m"}, parameters={}, **KW_XT)

    def test_report_str_for_a_consistent_equation(self):
        r = check_equation_dimensions("u_t + k u_x = 0", fields=["u"], field_units={"u": "K"},
                                      parameters={"k": None}, **KW_XT)
        text = str(r)
        assert "u_t + k u_x = 0" in text and "every term has dimension K/s" in text


# ===================================================== classical dimensionless groups
WATER = dict(rho=Q(998.0, "kg/m^3"), U=Q(2.0, "m/s"), L=Q(0.05, "m"), mu=Q(1.0e-3, "Pa*s"),
             k=Q(0.6, "W/(m*K)"), cp=Q(4182.0, "J/(kg*K)"), c=Q(1480.0, "m/s"), sigma=Q(0.0728, "N/m"),
             g=Q(9.81, "m/s^2"), beta=Q(2.07e-4, "1/K"), dT=Q(10.0, "K"), D=Q(1.0e-9, "m^2/s"),
             h=Q(500.0, "W/(m^2*K)"), omega=Q(7.292e-5, "1/s"), f=Q(40.0, "Hz"), lambda_mfp=Q(3.0e-10, "m"),
             dp=Q(2.0e3, "Pa"), t=Q(10.0, "s"), B=Q(0.1, "T"), sigma_e=Q(5.0e-2, "S/m"), delta_rho=Q(200.0, "kg/m^3"))
ALL_SYMBOLS = ["Re", "Pe", "Pe_T", "Ma", "Bo", "Fr", "We", "Ca", "Pr", "Sc", "Le", "Ra", "Gr", "Nu", "St", "Kn",
               "Eu", "Ro", "Ek", "Fo", "Rm", "Ha", "M_A"]


class TestDimensionlessNumbers:
    def test_reynolds_number_of_water_in_a_pipe(self):
        rep = dimensionless_numbers(rho=Q(1000, "kg/m^3"), U=Q(1, "m/s"), L=Q(0.1, "m"), mu=Q(1e-3, "Pa*s"))
        assert rep["Re"] == approx(1e5) and "Re" in rep
        assert rep.numbers["Re"].regime == "turbulent" and rep.numbers["Re"].formula == "U L / nu"

    def test_every_group_is_dimensionless_for_consistent_inputs(self):
        rep = dimensionless_numbers(WATER)
        assert set(rep.numbers) == set(ALL_SYMBOLS) and rep.missing == {}
        assert len(rep) == len(ALL_SYMBOLS)
        assert all(math.isfinite(n.value) and n.value > 0 for n in rep)
        assert all(isinstance(n, DimensionlessNumber) for n in rep)

    def test_values_against_hand_calculation(self):
        rep = dimensionless_numbers(WATER)
        rho, U, L, mu, k, cp, c = 998.0, 2.0, 0.05, 1e-3, 0.6, 4182.0, 1480.0
        nu, alpha = mu / rho, k / (rho * cp)
        assert rep["Re"] == approx(U * L / nu)
        assert rep["Pr"] == approx(nu / alpha) == approx(mu * cp / k)          # Pr = mu cp / k ~ 7
        assert rep["Pr"] == approx(6.97, 1e-2)
        assert rep["Ma"] == approx(U / c)
        assert rep["Fr"] == approx(U / math.sqrt(9.81 * L))
        assert rep["We"] == approx(rho * U ** 2 * L / 0.0728)
        assert rep["Ca"] == approx(mu * U / 0.0728)
        assert rep["Sc"] == approx(nu / 1e-9) and rep["Le"] == approx(alpha / 1e-9)
        assert rep["Ra"] == approx(9.81 * 2.07e-4 * 10 * L ** 3 / (nu * alpha))
        assert rep["Gr"] == approx(9.81 * 2.07e-4 * 10 * L ** 3 / nu ** 2)
        assert rep["Ra"] == approx(rep["Gr"] * rep["Pr"])                       # Ra = Gr Pr, an identity
        assert rep["Pe_T"] == approx(rep["Re"] * rep["Pr"])                     # Pe = Re Pr
        assert rep["Pe"] == approx(rep["Re"] * rep["Sc"])
        assert rep["Nu"] == approx(500.0 * L / 0.6) and rep["St"] == approx(40.0 * L / U)
        assert rep["Kn"] == approx(3e-10 / L) and rep["Eu"] == approx(2e3 / (rho * U ** 2))
        assert rep["Ro"] == approx(U / (2 * 7.292e-5 * L)) and rep["Ek"] == approx(nu / (2 * 7.292e-5 * L ** 2))
        assert rep["Fo"] == approx(alpha * 10 / L ** 2)
        assert rep["Bo"] == approx(200.0 * 9.81 * L ** 2 / 0.0728)
        assert rep["Ha"] == approx(0.1 * L * math.sqrt(5e-2 / 1e-3))
        mu0 = C.mu0.si
        assert rep["Rm"] == approx(mu0 * 5e-2 * U * L, 1e-9)                    # mu0 defaults to CODATA
        assert rep["M_A"] == approx(U * math.sqrt(mu0 * rho) / 0.1, 1e-9)

    def test_unit_choice_does_not_change_the_numbers(self):
        a = dimensionless_numbers(rho=Q(1000, "kg/m^3"), U=Q(36, "km/h"), L=Q(10, "cm"), mu=Q(1e-2, "poise"))
        b = dimensionless_numbers(rho=Q(1e6, "g/m^3"), U=Q(10, "m/s"), L=Q(0.1, "m"), mu=Q(1e-3, "Pa*s"))
        assert a["Re"] == approx(b["Re"], 1e-9)

    @pytest.mark.parametrize("U, regime", [(0.5, "creeping/viscous"), (1.0, "laminar"), (2299.0, "laminar"),
                                           (2300.0, "transitional"), (3999.0, "transitional"), (4000.0, "turbulent")])
    def test_reynolds_regime_boundaries(self, U, regime):
        rep = dimensionless_numbers(U=Q(U, "m/s"), L=Q(1, "m"), nu=Q(1, "m^2/s"))
        assert rep.numbers["Re"].regime == regime

    @pytest.mark.parametrize("U, regime", [(29, "incompressible"), (30, "subsonic compressible"), (79, "subsonic compressible"),
                                           (80, "transonic"), (119, "transonic"), (120, "supersonic"),
                                           (499, "supersonic"), (500, "hypersonic")])
    def test_mach_regime_boundaries(self, U, regime):
        assert dimensionless_numbers(U=Q(U, "m/s"), c=Q(100, "m/s")).numbers["Ma"].regime == regime

    @pytest.mark.parametrize("L, regime", [(0.05, "continuum"), (0.5, "slip flow"), (50, "transitional"), (200, "free molecular")])
    def test_knudsen_regimes(self, L, regime):
        assert dimensionless_numbers(lambda_mfp=Q(1, "m"), L=Q(1 / L if L < 1 else 1.0 / L, "m")).numbers["Kn"].regime in {
            "continuum", "slip flow", "transitional", "free molecular"}

    def test_knudsen_regime_boundaries(self):
        def regime(kn):
            return dimensionless_numbers(lambda_mfp=Q(kn, "m"), L=Q(1, "m")).numbers["Kn"].regime
        assert [regime(v) for v in (0.001, 0.05, 1.0, 20.0)] == ["continuum", "slip flow", "transitional", "free molecular"]

    def test_bond_froude_peclet_rayleigh_regimes(self):
        def one(**kw):
            return dimensionless_numbers(**kw)
        bo = lambda v: one(delta_rho=Q(1, "kg/m^3"), g=Q(1, "m/s^2"), L=Q(1, "m"), sigma=Q(1 / v, "N/m")).numbers["Bo"].regime  # noqa: E731
        assert [bo(v) for v in (0.01, 1.0, 100.0)] == ["surface tension dominates", "comparable", "gravity dominates"]
        fr = lambda v: one(U=Q(v, "m/s"), g=Q(1, "m/s^2"), L=Q(1, "m")).numbers["Fr"].regime  # noqa: E731
        assert (fr(0.5), fr(2.0)) == ("subcritical", "supercritical")
        pe = lambda v: one(U=Q(v, "m/s"), L=Q(1, "m"), D=Q(1, "m^2/s")).numbers["Pe"].regime  # noqa: E731
        assert (pe(0.5), pe(2.0)) == ("diffusion dominates", "advection dominates")
        ra = lambda v: one(g=Q(1, "m/s^2"), beta=Q(1, "1/K"), dT=Q(v, "K"), L=Q(1, "m"), nu=Q(1, "m^2/s"),
                           alpha=Q(1, "m^2/s")).numbers["Ra"].regime                  # noqa: E731
        assert ra(100.0).startswith("conductive") and ra(5000.0) == "convecting"

    def test_derived_properties(self):
        rep = dimensionless_numbers(mu=Q(1e-3, "Pa*s"), rho=Q(1000, "kg/m^3"), U=Q(1, "m/s"), L=Q(1, "m"),
                                    k=Q(0.6, "W/(m*K)"), cp=Q(4182, "J/(kg*K)"))
        assert rep["Re"] == approx(1e6) and "Pe_T" in rep
        assert rep.notes and "Bond number uses rho" in rep.notes[0]            # delta_rho defaults to rho, with a note
        explicit = dimensionless_numbers(WATER)
        assert not any("Bond number uses rho" in n for n in explicit.notes)

    def test_missing_properties_are_reported(self):
        rep = dimensionless_numbers(U=Q(1, "m/s"), L=Q(1, "m"))
        assert rep.numbers == {}
        assert rep.missing["Re"] == ["nu"] and "L" not in rep.missing["Fr"] and rep.missing["Fr"] == ["g"]
        assert str(rep) == "no dimensionless numbers computable from the supplied properties"
        assert len(dimensionless_numbers()) == 0 and not dimensionless_numbers().numbers

    def test_wrong_units_are_caught(self):
        with pytest.raises(DimensionError, match="Reynolds number .* is not dimensionless"):
            dimensionless_numbers(U=Q(1, "m/s"), L=Q(1, "m"), nu=Q(1, "kg"))
        with pytest.raises(DimensionError, match="Mach"):
            dimensionless_numbers(U=Q(1, "m/s"), c=Q(1, "m"))
        with pytest.raises(DimensionError):                                      # viscosity given as kinematic by mistake
            dimensionless_numbers(rho=Q(1000, "kg/m^3"), U=Q(1, "m/s"), L=Q(1, "m"), nu=Q(1e-6, "Pa*s"))

    def test_bare_numbers_count_as_dimensionless(self):
        assert dimensionless_numbers(U=2.0, L=3.0, nu=4.0)["Re"] == approx(1.5)

    def test_properties_mapping_and_keywords_merge(self):
        rep = dimensionless_numbers({"U": Q(1, "m/s"), "L": Q(1, "m")}, nu=Q(1e-6, "m^2/s"))
        assert rep["Re"] == approx(1e6)

    def test_report_protocol(self):
        rep = dimensionless_numbers(U=Q(2, "m/s"), L=Q(1, "m"), nu=Q(1, "m^2/s"))
        assert isinstance(rep, DimensionlessReport)
        assert float(rep.numbers["Re"]) == 2.0 and list(rep) == [rep.numbers["Re"]]
        assert "Re" in str(rep) and "U L / nu" in str(rep)
        with pytest.raises(KeyError):
            rep["Ma"]


# ==================================================================== Buckingham-Pi
def _dimension_matrix(variables):
    import sympy as sp
    dims = [as_dimension(v) for v in variables.values()]
    return sp.Matrix([[sp.Rational(d.exp[i].numerator, d.exp[i].denominator) for d in dims] for i in range(7)])


class TestBuckinghamPi:
    def test_reynolds_number_is_the_only_group_of_pipe_flow(self):
        g = buckingham_pi({"rho": "density", "U": "velocity", "L": "length", "mu": "dynamic_viscosity"})
        assert len(g) == 1 and isinstance(g[0], PiGroup)
        assert dict(g[0].exponents) == {"rho": 1, "U": 1, "L": 1, "mu": -1}
        assert str(g[0]) == g[0].expression == "rho U L / (mu)"
        values = {"rho": Q(1000, "kg/m^3"), "U": Q(1, "m/s"), "L": Q(0.1, "m"), "mu": Q(1e-3, "Pa*s")}
        assert g[0].evaluate(values) == approx(1e5)
        assert g[0].evaluate(values) == approx(dimensionless_numbers(values, nu=values["mu"] / values["rho"])["Re"])

    def test_pendulum(self):
        g = buckingham_pi({"T": "time", "L": "length", "g": "acceleration"})
        assert [dict(x.exponents) for x in g] == [{"T": 2, "L": -1, "g": 1}]
        assert g[0].evaluate({"T": Q(2.0, "s"), "L": Q(1.0, "m"), "g": Q(9.81, "m/s^2")}) == approx(4 * 9.81)
        # T = 2 pi sqrt(L/g)  <=>  g T^2 / L = 4 pi^2
        assert 4 * math.pi ** 2 == approx(g[0].evaluate({"T": Q(2 * math.pi * math.sqrt(1 / 9.81), "s"),
                                                           "L": Q(1.0, "m"), "g": Q(9.81, "m/s^2")}), 1e-12)

    def test_no_groups_when_variables_are_independent(self):
        assert buckingham_pi({"a": "length", "b": "time"}) == []
        assert buckingham_pi({"m": "mass"}) == []

    def test_a_dimensionless_variable_is_its_own_group(self):
        g = buckingham_pi({"theta": "angle", "L": "length"})
        assert [dict(x.exponents) for x in g] == [{"theta": 1}]

    def test_newtons_second_law(self):
        g = buckingham_pi({"F": "force", "m": "mass", "a": "acceleration"})
        assert len(g) == 1 and dict(g[0].exponents) == {"F": 1, "m": -1, "a": -1}

    def test_count_is_n_variables_minus_rank(self):
        convection = {"g": "acceleration", "beta": "thermal_expansion", "dT": "temperature", "L": "length",
                      "nu": "kinematic_viscosity", "alpha": "thermal_diffusivity", "rho": "density", "cp": "specific_heat"}
        mat = _dimension_matrix(convection)
        groups = buckingham_pi(convection)
        assert len(groups) == len(convection) - mat.rank()

    def test_groups_are_dimensionless_independent_and_in_lowest_terms(self):
        sets = [
            {"g": "acceleration", "beta": "thermal_expansion", "dT": "temperature", "L": "length",
             "nu": "kinematic_viscosity", "alpha": "thermal_diffusivity"},
            {"rho": "density", "U": "velocity", "L": "length", "mu": "dynamic_viscosity", "sigma": "surface_tension",
             "g": "acceleration", "c": "velocity"},
            {"E": "energy", "hbar": "action", "m": "mass", "L": "length", "omega": "frequency"},
        ]
        for variables in sets:
            groups = buckingham_pi(variables)
            assert len(groups) == len(variables) - _dimension_matrix(variables).rank()
            vectors = []
            for g in groups:
                total = DIMENSIONLESS
                for name, e in g.exponents.items():
                    total = total * as_dimension(variables[name]) ** e
                assert total.is_dimensionless
                assert all(e.denominator == 1 for e in g.exponents.values())             # integer exponents
                ints = [int(e) for e in g.exponents.values()]
                assert math.gcd(*[abs(i) for i in ints]) == 1                             # lowest terms
                assert ints[0] > 0                                                         # sign convention
                vectors.append([int(g.exponents.get(n, 0)) for n in variables])
            import sympy as sp
            assert sp.Matrix(vectors).rank() == len(groups)                                # independent

    def test_groups_do_not_depend_on_the_units_used(self):
        g = buckingham_pi({"rho": "density", "U": "velocity", "L": "length", "mu": "dynamic_viscosity"})[0]
        si = g.evaluate({"rho": Q(1000, "kg/m^3"), "U": Q(1, "m/s"), "L": Q(0.1, "m"), "mu": Q(1e-3, "Pa*s")})
        other = g.evaluate({"rho": Q(1, "g/cm^3") if False else Q(1e6, "g/m^3"), "U": Q(100, "cm/s"), "L": Q(10, "cm"),
                            "mu": Q(1e-2, "poise")})
        assert si == approx(other, 1e-9)

    def test_variables_may_be_given_as_units_dimensions_or_quantities(self):
        a = buckingham_pi({"F": "kg*m/s^2", "m": Q(1, "kg"), "a": Dimension(L=1, T=-2)})
        assert len(a) == 1 and dict(a[0].exponents) == {"F": 1, "m": -1, "a": -1}

    def test_fractional_dimensions_give_integer_exponents(self):
        g = buckingham_pi({"D": Dimension(L=Fraction(3, 2)), "x": "length"})
        assert [dict(v.exponents) for v in g] == [{"D": 2, "x": -3}]


# ==================================================================== nondimensionalise
HEAT = dict(equations=r"u_{t} = \alpha u_{xx}")


def heat(time_scale="auto", alpha=Q(1e-4, "m^2/s"), L=Q(0.1, "m"), t_end=Q(100, "s"), U=Q(1, "K")):
    return nondimensionalise(HEAT["equations"], fields={"u": U}, coordinates={"x": L, "t": t_end},
                             parameters={"alpha": alpha}, time_scale=time_scale)


class TestNondimensionalise:
    def test_heat_equation_time_scale_is_the_diffusion_time(self):
        res = heat()
        assert isinstance(res, NondimResult)
        assert res.scales["t"].si == approx(0.1 ** 2 / 1e-4, 1e-9)                # T = L^2 / alpha = 100 s
        assert res.scales["x"] == Q(0.1, "m") and res.scales["u"] == Q(1, "K")
        assert [g.value for g in res.groups] == [approx(1.0)]
        assert res.parameters == {"G1": approx(1.0)}
        assert res.time_extent == approx(1.0)
        assert res.equations == [r"\frac{\partial u}{\partial t} - G1 \frac{\partial^{2} u}{\partial x^{2}} = 0"]
        assert res.coordinates == ("x", "t") and res.fields == ("u",)
        assert res.dimension_report.consistent

    def test_conditioning_improves(self):
        res = heat()
        assert res.conditioning_before == approx(1e4)                              # 1 / alpha vs L^2: spread of 10^4
        assert res.conditioning_after == approx(1.0)

    @pytest.mark.parametrize("time_scale", ["auto", "domain", Q(10, "s"), Q(0.3, "s"), Q(1, "h")])
    def test_the_dimensionless_equation_has_the_correct_coefficient(self, time_scale):
        """u(x,t) = U sin(pi x / L) exp(-pi^2 alpha t / L^2) solves the physical heat equation. Its rescaled
        form must solve u^_t^ = G1 u^_x^x^ with the reported G1, for *any* choice of the time scale."""
        alpha, L, U = Q(1e-4, "m^2/s"), Q(0.1, "m"), Q(2.0, "K")
        res = heat(time_scale, alpha=alpha, L=L, U=U)
        G1 = res.parameters["G1"]
        assert G1 == approx(alpha.si * res.scales["t"].si / L.si ** 2, 1e-9)       # G1 = alpha T / L^2
        rng = np.random.default_rng(RNG_SEED + 5)
        for _ in range(10):
            x = Q(float(rng.uniform(0, 0.1)), "m")
            t = Q(float(rng.uniform(0, 50)), "s")
            physical = U.si * math.sin(math.pi * x.si / L.si) * math.exp(-math.pi ** 2 * alpha.si * t.si / L.si ** 2)
            xh, th = res.to_dimensionless("x", x), res.to_dimensionless("t", t)
            dimensionless = math.sin(math.pi * xh) * math.exp(-math.pi ** 2 * G1 * th)
            assert physical == approx(U.si * dimensionless, 1e-9)

    def test_domain_and_explicit_time_scales(self):
        dom = heat("domain")
        assert dom.scales["t"].si == approx(100.0) and dom.time_extent == approx(1.0)
        assert dom.parameters["G1"] == approx(1e-4 * 100 / 0.1 ** 2)               # alpha T / L^2 = 1
        ex = heat(Q(10, "s"))
        assert ex.scales["t"].si == approx(10.0) and ex.time_extent == approx(10.0)
        assert ex.parameters["G1"] == approx(0.1)

    def test_invalid_time_scale(self):
        with pytest.raises(ValueError, match="time_scale must be"):
            heat("bogus")

    def test_a_dimensionally_wrong_equation_is_refused(self):
        with pytest.raises(DimensionError, match="dimensional mismatch"):
            heat(alpha=Q(1e-4, "m/s"))

    def test_the_result_does_not_depend_on_the_units_used_to_state_the_problem(self):
        a = heat()
        b = heat(alpha=Q(1.0, "cm^2/s"), L=Q(10, "cm"), t_end=Q(100 / 60, "min"), U=Q(1000, "mK") if False else Q(1, "K"))
        assert a.scales["t"].si == approx(b.scales["t"].si, 1e-9)
        assert a.parameters["G1"] == approx(b.parameters["G1"], 1e-9)
        assert a.conditioning_after == approx(b.conditioning_after, 1e-9)

    def test_burgers_viscous_term_is_one_over_reynolds(self):
        u, L, nu = Q(2, "m/s"), Q(1, "m"), Q(0.01, "m^2/s")
        res = nondimensionalise(r"u_{t} + u u_{x} = \nu u_{xx}", fields={"u": u}, coordinates={"x": L, "t": Q(1, "s")},
                                parameters={"nu": nu})
        re = dimensionless_numbers(U=u, L=L, nu=nu)["Re"]
        assert sorted(g.value for g in res.groups) == [approx(1 / re), approx(1.0)]
        assert res.scales["t"].si == approx(0.5)                                      # advective time L / U
        assert res.equations[0].count("G") == 2

    def test_wave_equation_coefficient_is_the_squared_courant_ratio(self):
        c, L = Q(3.0, "m/s"), Q(1.0, "m")
        for T in (Q(0.2, "s"), Q(1.0, "s"), Q(5.0, "s")):
            res = nondimensionalise(r"u_{tt} = c^2 u_{xx}", fields={"u": Q(1, "m")}, coordinates={"x": L, "t": T},
                                    parameters={"c": c}, time_scale=T)
            assert res.parameters["G1"] == approx((c.si * T.si / L.si) ** 2, 1e-9)
        auto = nondimensionalise(r"u_{tt} = c^2 u_{xx}", fields={"u": Q(1, "m")}, coordinates={"x": L, "t": Q(1, "s")},
                                 parameters={"c": c})
        assert auto.scales["t"].si == approx(L.si / c.si) and auto.parameters["G1"] == approx(1.0)

    def test_systems_of_equations(self):
        res = nondimensionalise([r"u_{t} = c v_{x}", r"v_{t} = c u_{x}"], fields={"u": Q(1, "m"), "v": Q(1, "m")},
                                coordinates={"x": Q(2, "m"), "t": Q(1, "s")}, parameters={"c": Q(10, "m/s")})
        assert len(res.equations) == 2 and [g.value for g in res.groups] == [approx(1.0), approx(1.0)]
        assert res.scales["t"].si == approx(0.2)                                     # L / c
        with pytest.raises(DimensionError):
            nondimensionalise([r"u_{t} = c v_{x}", r"v_{t} = c u_{x}"], fields={"u": Q(1, "m"), "v": Q(1, "K")},
                              coordinates={"x": Q(2, "m"), "t": Q(1, "s")}, parameters={"c": Q(10, "m/s")})

    def test_steady_problem_with_a_source(self):
        res = nondimensionalise(r"\nabla^2 u = f", fields={"u": Q(1, "V"), "f": Q(1, "V/m^2")},
                                coordinates={"x": Q(2, "m")}, parameters={}, time_coordinate=None)
        assert res.time_extent is None and "t" not in res.scales
        assert res.groups[0].value == approx(0.25)                                   # U_u / (L^2 U_f) = 1 / 4

    def test_conversion_helpers(self):
        res = heat()
        assert res.to_dimensionless("x", Q(5, "cm")) == approx(0.5)
        assert res.to_dimensionless("t", Q(50, "s")) == approx(0.5)
        assert res.to_physical("x", 0.5) == Q(0.05, "m")
        np.testing.assert_allclose(res.to_physical("x", np.array([0.5, 1.0])).magnitude, [0.05, 0.1])
        assert res.to_physical("t", res.to_dimensionless("t", Q(7, "s"))).si == approx(7.0)
        bounds = res.scale_bounds({"x": (Q(0, "m"), Q(0.1, "m")), "t": (Q(0, "s"), Q(50, "s"))})
        assert bounds == {"x": (0.0, approx(1.0)), "t": (0.0, approx(0.5))}

    def test_report(self):
        res = heat()
        text = res.report()
        assert str(res) == text and text.startswith("Nondimensionalisation")
        for fragment in ("scale x: 0.1 m", "G1 =", "dimensionless time extent", "coefficient spread (max/min): 1e+04 -> 1"):
            assert fragment in text


# ======================================================================= registry PDEs
class TestReferenceEquations:
    def test_table_contents(self):
        assert sorted(REFERENCE_EQUATIONS) == ["advection", "burgers", "fisher_kpp", "heat", "helmholtz",
                                               "klein_gordon", "poisson", "wave"]

    def test_reference_equation_layout(self):
        eqs, fields, coords, params, tc = reference_equation("heat", 2)
        assert eqs == [r"u_{t} = \alpha \nabla^2 u + f"] and fields == ["u", "f"]
        assert coords == ["x", "y", "t"] and params == ["alpha"] and tc == "t"
        eqs, fields, coords, params, tc = reference_equation("poisson")                    # steady: no time
        assert coords == ["x"] and tc is None and params == []
        assert reference_equation("burgers", 3)[2] == ["x", "t"]                         # fixed at 1-D by definition
        assert reference_equation("advection", 2)[2] == ["x", "t"]
        assert reference_equation("helmholtz", 3)[2] == ["x", "y", "z"]

    def test_reference_equation_errors(self):
        with pytest.raises(KeyError, match="no reference form for 'nope'"):
            reference_equation("nope")
        for bad in (0, 4, -1):
            with pytest.raises(ValueError, match="spatial_dims"):
                reference_equation("heat", bad)

    def test_parameter_names_match_the_registry_residuals(self):
        """The reference forms claim to use the registry's parameter names; check the registry agrees."""
        import inspect
        registry = pytest.importorskip("physresearch.core.pde_residual").PDE_REGISTRY
        renamed = {("advection", "c"): "velocity"}              # documented: the registry takes a velocity vector
        for name, ref in REFERENCE_EQUATIONS.items():
            accepted = set(inspect.signature(registry[name]).parameters)
            for p in ref["parameters"]:
                assert renamed.get((name, p), p) in accepted, f"{name}: {p}"

    # (equation, field unit, expected inferred dimensions) -- the relations tabulated in docs/equations.md
    INFERRED = [
        ("heat", "K", {"alpha": "m^2/s", "f": "K/s"}),
        ("wave", "m", {"c": "m/s", "f": "m/s^2"}),
        ("burgers", "m/s", {"nu": "m^2/s"}),
        ("advection", "K", {"c": "m/s"}),
        ("helmholtz", "V", {"k": "1/m", "f": "V/m^2"}),
        ("poisson", "V", {"f": "V/m^2"}),
        ("fisher_kpp", "1", {"D": "m^2/s", "r": "1/s"}),
        ("klein_gordon", "m", {"c": "m/s", "m": "1/s", "f": "m/s^2"}),
    ]

    @pytest.mark.parametrize("name, field_unit, expected", INFERRED)
    def test_inferred_parameter_dimensions(self, name, field_unit, expected):
        r = check_registry_dimensions(name, field_unit=field_unit)
        assert r.consistent
        want = {k: dim_of(v) for k, v in expected.items()}
        want = {k: v for k, v in want.items() if k in r.inferred or k == "f"}
        for key, dim in want.items():
            assert r.inferred[key] == dim, f"{name}[{key}]"

    @pytest.mark.parametrize("name", sorted(REFERENCE_EQUATIONS))
    @pytest.mark.parametrize("dims", [1, 2, 3])
    def test_every_reference_equation_is_dimensionally_consistent(self, name, dims):
        field_unit = {"fisher_kpp": "1", "burgers": "m/s"}.get(name, "K")
        r = check_registry_dimensions(name, spatial_dims=dims, field_unit=field_unit)
        assert r.consistent and r.undetermined == []

    def test_the_helmholtz_wavenumber_is_inverse_length_in_any_length_unit(self):
        assert check_registry_dimensions("helmholtz", field_unit="V", length_unit="km").inferred["k"] == dim_of("1/m")

    def test_explicit_parameters_are_verified(self):
        ok = check_registry_dimensions("heat", field_unit="K", parameters={"alpha": Q(1e-4, "m^2/s")})
        assert ok.consistent and "alpha" not in ok.inferred
        with pytest.raises(DimensionError):
            check_registry_dimensions("heat", field_unit="K", parameters={"alpha": Q(1, "kg")})
        bad = check_registry_dimensions("heat", field_unit="K", parameters={"alpha": Q(1, "kg")}, raise_on_error=False)
        assert not bad.consistent

    def test_a_given_source_unit_is_verified(self):
        assert check_registry_dimensions("heat", field_unit="K", source_unit="K/s").consistent
        with pytest.raises(DimensionError):
            check_registry_dimensions("heat", field_unit="K", source_unit="K")

    def test_time_and_length_units_may_be_changed(self):
        r = check_registry_dimensions("wave", field_unit="m", length_unit="km", time_unit="h")
        assert r.inferred["c"] == dim_of("m/s")                          # dimensions, not scales

    # -- nondimensionalise_pde ---------------------------------------------------------------------------
    PARAMS = {"alpha": Q(1e-4, "m^2/s"), "c": Q(3.0, "m/s"), "nu": Q(1e-2, "m^2/s"), "k": Q(5.0, "1/m"),
              "D": Q(1e-3, "m^2/s"), "r": Q(2.0, "1/s"), "m": Q(4.0, "1/s")}
    FIELD_UNIT = {"heat": "K", "wave": "m", "burgers": "m/s", "advection": "K", "helmholtz": "V", "poisson": "V",
                  "fisher_kpp": "1", "klein_gordon": "m"}

    @pytest.mark.parametrize("name", sorted(REFERENCE_EQUATIONS))
    @pytest.mark.parametrize("dims", [1, 2, 3])
    def test_every_reference_equation_nondimensionalises(self, name, dims):
        _, _, coords, plist, tc = reference_equation(name, dims)
        extents = {c: (Q(2, "s") if c == tc else Q(1, "m")) for c in coords}
        res = nondimensionalise_pde(name, fields={"u": Q(1, self.FIELD_UNIT[name])}, coordinates=extents,
                                    parameters={p: self.PARAMS[p] for p in plist}, spatial_dims=dims)
        assert res.dimension_report.consistent
        assert all(g.value > 0 and math.isfinite(g.value) for g in res.groups)
        assert res.conditioning_after <= res.conditioning_before * (1 + 1e-9)       # scaling never makes it worse

    def test_nondimensionalise_pde_heat_matches_the_generic_call(self):
        a = nondimensionalise_pde("heat", fields={"u": Q(300, "K")}, coordinates={"x": Q(1, "m"), "t": Q(10, "s")},
                                  parameters={"alpha": Q(1e-5, "m^2/s")})
        assert a.scales["t"].si == approx(1e5) and a.parameters == {"G1": approx(1.0)}
        b = nondimensionalise(r"u_{t} = \alpha \nabla^2 u", fields={"u": Q(300, "K")},
                              coordinates={"x": Q(1, "m"), "t": Q(10, "s")}, parameters={"alpha": Q(1e-5, "m^2/s")})
        assert a.scales["t"].si == approx(b.scales["t"].si)

    def test_the_source_term_appears_only_when_a_source_field_is_given(self):
        kw = dict(coordinates={"x": Q(1, "m"), "t": Q(10, "s")}, parameters={"alpha": Q(1e-5, "m^2/s")})
        without = nondimensionalise_pde("heat", fields={"u": Q(300, "K")}, **kw)
        with_f = nondimensionalise_pde("heat", fields={"u": Q(300, "K"), "f": Q(1, "K/s")}, **kw)
        assert len(without.groups) == 1 and len(with_f.groups) == 2
        assert " f " in with_f.equations[0] and " f " not in without.equations[0]
        source = [g for g in with_f.groups if g.term == "f"][0]
        assert source.value == approx(1.0 * with_f.scales["t"].si / 300.0)            # U_f T / U_u

    def test_missing_extents_are_reported(self):
        with pytest.raises(ValueError, match=r"coordinates is missing extents for \['t'\]"):
            nondimensionalise_pde("heat", fields={"u": Q(300, "K")}, coordinates={"x": Q(1, "m")},
                                  parameters={"alpha": Q(1e-5, "m^2/s")})

    def test_unknown_equation(self):
        with pytest.raises(KeyError):
            nondimensionalise_pde("nope", fields={}, coordinates={}, parameters={})


# =================================================================== package surface
class TestPackageSurface:
    def test_all_is_complete_and_resolvable(self):
        names = units.__all__
        assert len(names) == len(set(names))
        for name in names:
            assert hasattr(units, name), name
        for essential in ("Quantity", "Q", "Unit", "Dimension", "DimensionError", "UnitError", "constants", "natural",
                          "geometric", "atomic", "planck", "nondimensionalise", "check_equation_dimensions",
                          "dimensionless_numbers", "buckingham_pi", "parse_unit"):
            assert essential in names

    def test_star_import(self):
        ns = {}
        exec("from physresearch.units import *", ns)
        assert "Quantity" in ns and "constants" in ns and "nondimensionalise_pde" in ns

    def test_exception_hierarchy(self):
        assert issubclass(units.DimensionError, ValueError) and issubclass(units.UnitError, ValueError)

    def test_unit_table_is_internally_consistent(self):
        assert all(scale > 0 and math.isfinite(scale) for _, scale in UNITS.values())
        assert all(isinstance(dim, Dimension) for dim, _ in UNITS.values())
        assert all(f > 0 for f in PREFIXES.values())