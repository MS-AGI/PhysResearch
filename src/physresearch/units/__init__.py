"""Units, constants and dimensional analysis for PhysResearch."""
from . import constants
from .dimensions import (
    Dimension, DimensionError, DIMENSIONLESS, BASE_NAMES, BASE_UNITS, LENGTH, MASS, TIME, CURRENT,
    TEMPERATURE, AMOUNT, LUMINOUS, NAMED_DIMENSIONS, named_dimension,
)
from .dimensions import __all__ as _dim_all
from .registry import Unit, UnitError, parse_unit, as_unit, as_dimension, UNITS, PREFIXES
from .quantity import Quantity, Q
from .systems import UnitSystem, SI, natural, geometric, atomic, planck, get_unit_system, UNIT_SYSTEM_NAMES
from .nondim import (DimensionlessNumber, DimensionlessReport, dimensionless_numbers, PiGroup, buckingham_pi,
                     NondimResult, NondimGroup, nondimensionalise)
from .library import REFERENCE_EQUATIONS, check_registry_dimensions, nondimensionalise_pde, reference_equation
from .dimcheck import check_equation_dimensions, DimensionReport, EquationDimensions, TermInfo

__all__ = list(_dim_all) + [
    "constants", "Unit", "UnitError", "parse_unit", "as_unit", "as_dimension", "UNITS", "PREFIXES",
    "Quantity", "Q", "UnitSystem", "SI", "natural", "geometric", "atomic", "planck", "get_unit_system",
    "UNIT_SYSTEM_NAMES", "DimensionlessNumber", "DimensionlessReport", "dimensionless_numbers", "PiGroup",
    "buckingham_pi", "NondimResult", "NondimGroup", "nondimensionalise", "REFERENCE_EQUATIONS", "check_registry_dimensions",
    "nondimensionalise_pde", "reference_equation", "check_equation_dimensions", "DimensionReport", "EquationDimensions", "TermInfo",
]