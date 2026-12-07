"""Explicit opt-in compatibility layer for the pre-Cadabra tensor APIs.

The default tensor calculus API is Cadabra-backed. Use this module only when
maintaining callers that depend on the older SymPy or EinsteinPy behavior.
Install ``physai[legacy-symbolic-tensors]`` or ``physai[legacy-relativity]``
for the corresponding functionality.
"""

from ._legacy_tensor_calculus import (
    SymPyTensorContext,
    SymPyTensorResidual,
    build_tensor_latex_residual,
    einsteinpy_geometry,
    parse_tensor_latex_equations,
    register_tensor_latex_pde,
)

__all__ = [
    "SymPyTensorContext",
    "SymPyTensorResidual",
    "parse_tensor_latex_equations",
    "build_tensor_latex_residual",
    "register_tensor_latex_pde",
    "einsteinpy_geometry",
]
