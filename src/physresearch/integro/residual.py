"""PDE-residual classes for integro-differential equations (usable by Trainer / AutoOptimizer)."""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional

from physresearch.backends.base import AbstractBackend, Tensor
from physresearch.core.pde_residual import PDEResidual, _laplacian, _time_deriv, register_pde
from .operators import IntegralOperator

__all__ = ["IDEResidual", "IntegroDifferentialResidual"]


class IDEResidual(PDEResidual):
    """Fully general residual: ``local(model_fn, points, I)`` with ``I = {name: operator(model_fn, points)}``.

    ``local`` and ``integrals`` default to ``None`` only so the class can be registered with
    ``build_residual(name, backend, **kwargs)``; both are required at construction.
    """

    def __init__(self, backend: AbstractBackend, local: Optional[Callable] = None,
                 integrals: Optional[Dict[str, IntegralOperator]] = None, *, diff_mode: str = "reverse") -> None:
        super().__init__(backend, diff_mode=diff_mode)
        if local is None or not integrals:
            raise ValueError("IDEResidual needs `local` and a non-empty `integrals` dict.")
        self.local, self.integrals = local, dict(integrals)

    def __call__(self, model_fn: Callable, points: Tensor) -> Tensor:
        return self.local(model_fn, points, {k: op(model_fn, points) for k, op in self.integrals.items()})


class IntegroDifferentialResidual(PDEResidual):
    """``[u_t] - ν Δu + mass·u - r(u) - λ ∫ K(z, s, u) ds - f(z) = 0`` (scalar field for derivative terms).

    Covers Volterra IDEs / memory equations (``kind="volterra"``), Fredholm IDEs
    (``kind="fredholm"``, over a coordinate on ``bounds``), Fredholm equations of the second kind
    (``time_derivative=False, nu=0, mass=1``) and nonlocal reaction-diffusion PIDEs.
    Points are ``[x_1..x_d, t]`` (time last); with ``time_derivative=False`` all columns are spatial.
    ``kernel`` is required (it defaults to ``None`` only for registry compatibility).
    """

    def __init__(self, backend: AbstractBackend, kernel: Optional[Callable] = None, *, kind: str = "volterra",
                 axis: Optional[int] = None, bounds=(0.0, 1.0), t0: float = 0.0, lam: float = 1.0,
                 nu: float = 0.0, mass: float = 0.0, reaction: Optional[Callable] = None,
                 source: Optional[Callable] = None, time_derivative: bool = True,
                 n_quad: int = 32, diff_mode: str = "reverse") -> None:
        super().__init__(backend, diff_mode=diff_mode)
        if kernel is None:
            raise ValueError("IntegroDifferentialResidual requires a `kernel` callable K(z, s, u).")
        kind = str(kind).lower()
        if kind == "volterra":
            self.integral = IntegralOperator.volterra(backend, kernel, axis=-1 if axis is None else axis,
                                                      t0=t0, n_quad=n_quad)
        elif kind == "fredholm":
            self.integral = IntegralOperator.fredholm(backend, kernel, axis=0 if axis is None else axis,
                                                      bounds=bounds, n_quad=n_quad)
        else:
            raise ValueError("kind must be 'volterra' or 'fredholm'.")
        self.kind, self.lam, self.nu, self.mass = kind, float(lam), float(nu), float(mass)
        self.reaction, self.source, self.time_derivative = reaction, source, bool(time_derivative)

    def __call__(self, model_fn: Callable, points: Tensor) -> Tensor:
        b = self.backend
        N, d = int(points.shape[0]), int(points.shape[-1])
        u = b.reshape(model_fn(points), (N, -1))
        n_out = int(u.shape[-1])
        r = -self.lam * self.integral(model_fn, points)
        if r.shape[-1] != n_out:
            raise ValueError(f"kernel returns {int(r.shape[-1])} components but the model has {n_out}.")
        if self.mass:
            r = r + self.mass * u
        if self.time_derivative:
            r = r + b.reshape(_time_deriv(b, model_fn, points, mode=self.diff_mode), (N, 1))
        spatial = d - 1 if self.time_derivative else d
        if self.nu and spatial > 0:
            r = r - self.nu * b.reshape(_laplacian(b, model_fn, points, spatial, mode=self.diff_mode), (N, 1))
        if self.reaction is not None:
            r = r - b.reshape(self.reaction(u), (N, -1))
        if self.source is not None:
            r = r - b.reshape(self.source(points), (N, -1))
        return r


def _register() -> None:
    from physresearch.core import pde_residual as pr
    meta = {"order": 2, "nonlinear": False, "n_components": 1, "recommended_arch": "pinn"}
    if "integro_differential" not in pr.PDE_REGISTRY:
        register_pde("integro_differential", IntegroDifferentialResidual, meta=meta, aliases=("ide", "pide"))


_register()