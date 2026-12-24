"""Point-wise integral operators on top of any PhysResearch model (PINN, USENO-PINN, field LNN, ...).

The integral is evaluated by Gauss-Legendre quadrature on fresh ``model_fn`` calls, so it is
differentiable w.r.t. both the network parameters and (for derivative terms) the inputs,
on every backend, with no special support from the model.
"""
from __future__ import annotations

from typing import Any, Callable, Optional, Tuple, Union

from physresearch.backends.base import AbstractBackend, Tensor
from .quadrature import gauss_legendre

Bound = Union[float, Callable[[Tensor], Tensor]]


class IntegralOperator:
    """``I[u](z) = ∫_{lo(z)}^{hi(z)} K(z, s, u(z with coordinate[axis] := s)) ds``.

    Parameters
    ----------
    kernel : ``K(z, s, u)`` with ``z`` shape ``[N, 1, d]``, ``s`` ``[N, q, 1]`` and ``u``
        ``[N, q, n_out]``; returns ``[N, q, k]`` (or ``[N, q]``). Index ``z[..., i]`` to
        get coordinate ``i`` with shape ``[N, 1]`` that broadcasts against ``s[..., 0]``.
    axis : coordinate column integrated over (``-1`` is time, the library convention).
    lower, upper : float or callable ``z -> [N]``. Volterra: ``upper=lambda z: z[:, -1]``.
    n_quad : Gauss-Legendre points. The kernel must be smooth on the interval
        (weakly singular kernels need a change of variables first).
    """

    def __init__(self, backend: AbstractBackend, kernel: Callable, *, axis: int = -1,
                 lower: Bound = 0.0, upper: Bound = 1.0, n_quad: int = 32) -> None:
        self.backend, self.kernel, self.axis = backend, kernel, int(axis)
        self.lower, self.upper, self.n_quad = lower, upper, int(n_quad)
        self._x, self._w = gauss_legendre(self.n_quad)

    @classmethod
    def volterra(cls, backend, kernel, *, axis: int = -1, t0: float = 0.0, n_quad: int = 32):
        return cls(backend, kernel, axis=axis, lower=t0, upper=lambda z: z[:, axis], n_quad=n_quad)

    @classmethod
    def fredholm(cls, backend, kernel, *, axis: int = 0, bounds=(0.0, 1.0), n_quad: int = 32):
        return cls(backend, kernel, axis=axis, lower=bounds[0], upper=bounds[1], n_quad=n_quad)

    def _bound(self, spec: Bound, z: Tensor) -> Tensor:
        base = z[:, self.axis] * 0.0
        return base + spec(z) if callable(spec) else base + float(spec)

    def __call__(self, model_fn: Callable[[Tensor], Tensor], points: Tensor) -> Tensor:
        b, q = self.backend, self.n_quad
        N, d = int(points.shape[0]), int(points.shape[-1])
        axis = self.axis % d
        lo, hi = self._bound(self.lower, points), self._bound(self.upper, points)
        half = 0.5 * (hi - lo)                                           # [N]
        s = b.reshape(half, (N, 1)) * b.tensor(self._x.reshape(1, q)) + b.reshape(0.5 * (hi + lo), (N, 1))
        zq = b.stack([points] * q, axis=1)                               # [N, q, d]
        cols = [zq[..., i:i + 1] for i in range(d)]
        cols[axis] = b.reshape(s, (N, q, 1))
        flat = b.reshape(b.concatenate(cols, axis=-1), (N * q, d))
        u = b.reshape(model_fn(flat), (N * q, -1))
        u = b.reshape(u, (N, q, int(u.shape[-1])))
        K = self.kernel(b.reshape(points, (N, 1, d)), b.reshape(s, (N, q, 1)), u)
        if len(K.shape) == 2:
            K = b.reshape(K, (N, q, 1))
        wt = b.reshape(half, (N, 1, 1)) * b.tensor(self._w.reshape(1, q, 1))
        return b.sum(K * wt, axis=1)                                     # [N, k]