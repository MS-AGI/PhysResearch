"""Grid-based integro-differential residuals for operator models (FNO, USENO/spectral-element grids).

Tensors are channel-first ``[B, C, n]`` to match :class:`physresearch.models.fno.FNO`.
"""
from __future__ import annotations

from typing import Any, Callable, Optional, Sequence

import numpy as np

from physresearch.backends.base import AbstractBackend, Tensor
from .quadrature import (cumulative_trapezoid_matrix, spectral_cumulative_matrix,
                         spectral_weights, trapezoid_weights)

__all__ = ["GridIntegralOperator", "GridIDEResidual", "build_ide_fno", "fno_ide_loss",
           "grid_derivative", "grid_second_derivative"]


def grid_derivative(b: AbstractBackend, u: Tensor, h: float) -> Tensor:
    """2nd-order d/dx along the last axis of a uniform grid (central inside, one-sided at the ends)."""
    mid = (u[..., 2:] - u[..., :-2]) / (2 * h)
    left = (-3 * u[..., 0:1] + 4 * u[..., 1:2] - u[..., 2:3]) / (2 * h)
    right = (3 * u[..., -1:] - 4 * u[..., -2:-1] + u[..., -3:-2]) / (2 * h)
    return b.concatenate([left, mid, right], axis=-1)


def grid_second_derivative(b: AbstractBackend, u: Tensor, h: float) -> Tensor:
    """Central ``u_xx`` at interior nodes, shape ``[..., n-2]``."""
    return (u[..., 2:] - 2 * u[..., 1:-1] + u[..., :-2]) / (h * h)


class GridIntegralOperator:
    """Applies ``∫ K(t, s, u(s)) ds`` to grid values: ``[B, C, n] -> [B, C, n]``.

    ``kind="fredholm"`` integrates over the whole grid; ``"volterra"`` over ``[x_0, x_i]``.
    ``rule`` is ``"trapezoid"`` (any grid) or ``"spectral"`` (Gauss/Chebyshev/Legendre nodes).
    ``kernel(T, S, U)`` receives ``T [n,1]``, ``S [1,n]``, ``U [B,C,1,n]`` and must broadcast
    to ``[B,C,n,n]`` (multiply by ``U`` inside the kernel if it is linear in ``u``).
    """

    def __init__(self, backend: AbstractBackend, grid: Sequence[float], kernel: Callable, *,
                 kind: str = "volterra", rule: str = "trapezoid") -> None:
        self.backend, self.kernel, self.kind = backend, kernel, str(kind).lower()
        g = np.asarray(grid, dtype=float)
        if self.kind == "volterra":
            Wm = cumulative_trapezoid_matrix(g) if rule == "trapezoid" else spectral_cumulative_matrix(g)
        elif self.kind == "fredholm":
            w = trapezoid_weights(g) if rule == "trapezoid" else spectral_weights(g)
            Wm = np.tile(w[None, :], (g.size, 1))
        else:
            raise ValueError("kind must be 'volterra' or 'fredholm'.")
        self.grid, self.n = g, g.size
        self._T, self._S = backend.tensor(g[:, None]), backend.tensor(g[None, :])
        self._W = backend.tensor(Wm)

    def __call__(self, u: Tensor) -> Tensor:
        b = self.backend
        B, C, n = (int(s) for s in u.shape)
        if n != self.n:
            raise ValueError(f"grid has {self.n} points but u has {n}.")
        K = self.kernel(self._T, self._S, b.reshape(u, (B, C, 1, n)))
        return b.sum(K * self._W, axis=-1)


class GridIDEResidual:
    """``[u_t] - ν u_xx + mass·u - r(u) - λ I[u] - f = 0`` evaluated on a uniform grid.

    ``time_derivative=True``: the grid axis is time (pure IDE; ``nu`` must be 0).
    ``time_derivative=False``: space; ``mass=1, nu=0`` gives a Fredholm equation of the second
    kind; ``nu>0`` adds ``-ν u_xx`` (interior nodes only).
    ``source`` is an array ``[n]`` / ``[B,C,n]`` or a callable ``grid -> array``.
    """

    def __init__(self, backend: AbstractBackend, grid: Sequence[float], kernel: Callable, *,
                 kind: str = "volterra", rule: str = "trapezoid", lam: float = 1.0, nu: float = 0.0,
                 mass: float = 0.0, reaction: Optional[Callable] = None, source: Any = None,
                 time_derivative: bool = True) -> None:
        g = np.asarray(grid, dtype=float)
        if not np.allclose(np.diff(g), g[1] - g[0], rtol=1e-8, atol=1e-12):
            raise ValueError("finite-difference derivatives require a uniform grid.")
        if time_derivative and nu:
            raise ValueError("nu is a spatial diffusion; use time_derivative=False for spatial grids.")
        self.backend, self.h = backend, float(g[1] - g[0])
        self.op = GridIntegralOperator(backend, g, kernel, kind=kind, rule=rule)
        self.lam, self.nu, self.mass = float(lam), float(nu), float(mass)
        self.reaction, self.time_derivative = reaction, bool(time_derivative)
        src = source(g) if callable(source) else source
        self._src = None if src is None else backend.tensor(np.asarray(src, dtype=float))

    def __call__(self, u: Tensor) -> Tensor:
        b = self.backend
        r = -self.lam * self.op(u)
        if self.mass:
            r = r + self.mass * u
        if self.time_derivative:
            r = r + grid_derivative(b, u, self.h)
        if self.reaction is not None:
            r = r - self.reaction(u)
        if self._src is not None:
            r = r - self._src
        if self.nu:
            r = r[..., 1:-1] - self.nu * grid_second_derivative(b, u, self.h)
        return r

    def loss(self, u: Tensor) -> Tensor:
        return self.backend.mean(self.backend.square(self(u)))


def build_ide_fno(backend: AbstractBackend, grid: Sequence[float], kernel: Callable, *, kind: str = "volterra",
                  n_input_channels: int = 1, n_output_channels: int = 1, modes=(16,), width: int = 32,
                  n_layers: int = 4, **residual_kwargs: Any):
    """Return ``(FNO, GridIDEResidual)`` for a 1-D integro-differential operator-learning problem."""
    from physresearch.models.fno import build_fno
    import inspect
    sig = inspect.signature(build_fno).parameters
    kw = dict(n_input_channels=n_input_channels, n_output_channels=n_output_channels, modes=tuple(modes),
              width=width, n_layers=n_layers)
    fno = build_fno(backend, **{k: v for k, v in kw.items() if k in sig})
    return fno, GridIDEResidual(backend, grid, kernel, kind=kind, **residual_kwargs)


def fno_ide_loss(fno, residual: GridIDEResidual, v: Tensor, *, u0: Optional[Tensor] = None,
                 target: Optional[Tensor] = None, ic_weight: float = 1.0, data_weight: float = 1.0) -> Tensor:
    """Physics-informed operator loss ``mean(res²) + ic_weight·|u(x_0)-u0|² + data_weight·|u-target|²``.

    ``v`` is ``[B, C_in, n]``; the FNO output is ``[B, C_out, n]``. ``u0`` ``[B, C_out]`` is only
    meaningful for an evolution (time) grid.
    """
    b = residual.backend
    u = fno.forward(v)
    loss = residual.loss(u)
    if u0 is not None:
        loss = loss + ic_weight * b.mean(b.square(u[..., 0] - u0))
    if target is not None:
        loss = loss + data_weight * b.mean(b.square(u - target))
    return loss