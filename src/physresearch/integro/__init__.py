"""Integro-differential equations (Volterra / Fredholm / nonlocal PIDEs) for every PhysResearch model.

Neural models
    PINN, USENO-PINN, field LNN      -> :class:`IntegralOperator`, :class:`IntegroDifferentialResidual`, :class:`IDEResidual`
    FNO / spectral-element grids     -> :class:`GridIntegralOperator`, :class:`GridIDEResidual`, :func:`build_ide_fno`, :func:`fno_ide_loss`
    Deep Ritz                        -> :func:`make_nonlocal_energy_density`
    HNN, LNN, SympNet                -> :class:`MemoryTerm` + ``memory_*_loss`` / :func:`rollout_sympnet_with_memory`
Classical solvers
    :func:`solve_fredholm`, :func:`solve_volterra_ide`, :func:`solve_pide`, :func:`solve_ide`
    (also ``Solver.solve(method="ide", kind=...)``).
"""
from .quadrature import (gauss_legendre, tensor_gauss_legendre, trapezoid_weights,
                         cumulative_trapezoid_matrix, spectral_cumulative_matrix, spectral_weights)
from .operators import IntegralOperator
from .residual import IDEResidual, IntegroDifferentialResidual
from .grid import (GridIntegralOperator, GridIDEResidual, build_ide_fno, fno_ide_loss,
                   grid_derivative, grid_second_derivative)
from .deep_ritz_nonlocal import make_nonlocal_energy_density
from .dynamics import (MemoryTerm, learnable_kernel, memory_vector_field_loss, memory_sympnet_loss,
                       rollout_sympnet_with_memory)
from .classical import solve_fredholm, solve_volterra_ide, solve_pide, solve_ide, register_ide_solver

__all__ = [
    "gauss_legendre", "tensor_gauss_legendre", "trapezoid_weights", "cumulative_trapezoid_matrix",
    "spectral_cumulative_matrix", "spectral_weights",
    "IntegralOperator", "IDEResidual", "IntegroDifferentialResidual",
    "GridIntegralOperator", "GridIDEResidual", "build_ide_fno", "fno_ide_loss",
    "grid_derivative", "grid_second_derivative",
    "make_nonlocal_energy_density",
    "MemoryTerm", "learnable_kernel", "memory_vector_field_loss", "memory_sympnet_loss",
    "rollout_sympnet_with_memory",
    "solve_fredholm", "solve_volterra_ide", "solve_pide", "solve_ide", "register_ide_solver",
]