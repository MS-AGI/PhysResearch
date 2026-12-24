"""Nonlocal (variational) integro-differential problems for Deep Ritz.

Energy ``E[u] = ∫ ½ν|∇u|² dx + ¼ ∬ K(x,y)(u(x)-u(y))² dy dx - ∫ f u dx`` with symmetric ``K``
has Euler-Lagrange equation ``-νΔu + ∫ K(x,y)(u(x)-u(y)) dy = f`` (peridynamics, nonlocal
diffusion). The outer integral is handled by ``DeepRitzTrainer``; the inner one here by tensor
Gauss-Legendre quadrature on the box ``bounds``.
"""
from __future__ import annotations

from typing import Callable, Optional, Sequence, Tuple

from physresearch.backends.base import AbstractBackend, Tensor
from .quadrature import tensor_gauss_legendre

__all__ = ["make_nonlocal_energy_density"]


def make_nonlocal_energy_density(
    backend: AbstractBackend, kernel: Callable, bounds: Sequence[Tuple[float, float]], *,
    nu: float = 0.0, kernel_weight: float = 1.0, source: Optional[Callable] = None, n_quad: int = 16,
) -> Callable:
    """Return ``density(model_fn, x, coefficients=None)`` for ``DeepRitzTrainer(energy_density=...)``.

    ``kernel(x, y)`` receives ``x [N,1,d]``, ``y [1,M,d]`` and returns ``[N, M]``; it must be
    symmetric. ``M = n_quad**d`` so keep ``d <= 3`` (or lower ``n_quad``).
    """
    b = backend
    pts, w = tensor_gauss_legendre(bounds, n_quad)
    M, d = pts.shape
    Y, Wq = b.tensor(pts), b.tensor(w.reshape(1, M))

    def _grad_u(model_fn, x):
        if b.name == "jax":
            return b.vmap(b.grad(lambda p: model_fn(p[None, :])[0, 0]))(x)
        return b.grad(lambda batch: model_fn(batch)[..., 0])(x)

    def density(model_fn: Callable, x: Tensor, coefficients=None) -> Tensor:
        N = int(x.shape[0])
        u = b.reshape(model_fn(x), (N, 1))
        uy = b.reshape(model_fn(Y), (1, M))
        K = kernel(b.reshape(x, (N, 1, d)), b.reshape(Y, (1, M, d)))
        out = 0.25 * kernel_weight * b.sum(K * b.square(u - uy) * Wq, axis=1)
        if nu:
            g = _grad_u(model_fn, x)
            out = out + 0.5 * nu * b.sum(b.square(g), axis=-1)
        if source is not None:
            out = out - b.reshape(source(x), (N,)) * b.reshape(u, (N,))
        return out

    return density