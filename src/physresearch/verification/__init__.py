"""Verification of the physics in a solution, not only of the residual.

* :mod:`~physresearch.verification.conservation`: invariants, Noether currents and
  continuity equations, for field solutions and trajectories.
* :mod:`~physresearch.verification.constraints`: ``div B = 0``, Gauss's law, gauge
  conditions and the Einstein constraint equations.
* :mod:`~physresearch.verification.symmetry`: Lie point symmetries of an equation,
  equivariance checks on computed fields, and invariance by construction.

Everything here is NumPy/SciPy (SymPy for ``find_lie_symmetries``); no tensor
backend is required.
"""
from ._grid import GriddedSolution
from .conservation import (
    ConservationReport, ConservationResult, ContinuityResult,
    angular_momentum, check_conservation, check_conservation_trajectory, check_continuity,
    first_moment, integral_over_space, norm_squared, runge_lenz, schrodinger_charge_current,
    schrodinger_energy, total, wave_energy, wave_energy_current, wave_momentum,
)
from .constraints import (
    ConstraintResult, EinsteinCheck, check_coulomb_gauge, check_de_donder_gauge,
    check_divergence_free, check_einstein_constraints, check_einstein_equations,
    check_gauss_law, check_lorenz_gauge, christoffel, curl, divergence, einstein_tensor, riemann,
)
from .symmetry import (
    EquivarianceResult, GroupAction, InvariantModel, LieSymmetry, check_equivariance,
    check_gauge_invariance, find_lie_symmetries, invariant_features, lorentz_boost, rotation_2d,
    rotation_3d, translation,
)

__all__ = [
    "GriddedSolution",
    "ConservationReport", "ConservationResult", "ContinuityResult", "angular_momentum",
    "check_conservation", "check_conservation_trajectory", "check_continuity", "first_moment",
    "integral_over_space", "norm_squared", "runge_lenz", "schrodinger_charge_current",
    "schrodinger_energy", "total", "wave_energy", "wave_energy_current", "wave_momentum",
    "ConstraintResult", "EinsteinCheck", "check_coulomb_gauge", "check_de_donder_gauge",
    "check_divergence_free", "check_einstein_constraints", "check_einstein_equations",
    "check_gauss_law", "check_lorenz_gauge", "christoffel", "curl", "divergence",
    "einstein_tensor", "riemann",
    "EquivarianceResult", "GroupAction", "InvariantModel", "LieSymmetry", "check_equivariance",
    "check_gauge_invariance", "find_lie_symmetries", "invariant_features", "lorentz_boost",
    "rotation_2d", "rotation_3d", "translation",
]