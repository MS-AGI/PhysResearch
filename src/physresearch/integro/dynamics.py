"""Memory (Volterra) terms for Hamiltonian, Lagrangian and symplectic models.

Dissipative / non-Markovian dynamics (generalised Langevin form)::

    z' = X_θ(z) - ∫_0^t Γ(t - s) o(z(s)) ds

The conservative part ``X_θ`` stays a structure-preserving network (HNN vector field,
LNN acceleration, SympNet flow map); the memory integral is an explicit quadrature over the
observed (training) or already-predicted (rollout) history. The *combined* flow is not
symplectic -- that is the point of adding memory.
"""
from __future__ import annotations

from typing import Any, Callable, List, Optional

import numpy as np

from physresearch.backends.base import AbstractBackend, Tensor
from .quadrature import cumulative_trapezoid_matrix

__all__ = ["MemoryTerm", "learnable_kernel", "memory_vector_field_loss", "memory_sympnet_loss",
           "rollout_sympnet_with_memory"]


class MemoryTerm:
    """``M_k = Σ_j W_kj Γ(t_k - t_j) o(z_j)`` on a fixed time grid (trapezoid weights ``W``).

    ``kernel(tau)`` maps a ``[T, T]`` tensor of lags to ``[T, T]`` (scalar kernel) or ``[T, T, n]``
    (per-component). Learnable kernels: wrap a model with :func:`learnable_kernel` and pass it as
    ``kernel_model`` so its parameters are reported by :meth:`parameters`.
    """

    def __init__(self, backend: AbstractBackend, kernel: Callable, times: Any, *, kernel_model: Any = None) -> None:
        t = np.asarray(times, dtype=float)
        self.backend, self.kernel, self.kernel_model, self.times = backend, kernel, kernel_model, t
        self.T = t.size
        self._W = backend.tensor(cumulative_trapezoid_matrix(t))
        self._tau = backend.tensor(np.clip(t[:, None] - t[None, :], 0.0, None))

    def matrix(self) -> Tensor:
        b = self.backend
        G = self.kernel(self._tau)
        if len(G.shape) == 2:
            G = b.reshape(G, (self.T, self.T, 1))
        return G * b.reshape(self._W, (self.T, self.T, 1))

    def __call__(self, z: Tensor, observable: Optional[Callable[[Tensor], Tensor]] = None) -> Tensor:
        b = self.backend
        o = z if observable is None else observable(z)
        if int(o.shape[0]) != self.T:
            raise ValueError(f"trajectory has {int(o.shape[0])} samples but the memory grid has {self.T}.")
        n = int(o.shape[-1])
        return b.sum(self.matrix() * b.reshape(o, (1, self.T, n)), axis=1)

    def parameters(self) -> List[Any]:
        m = self.kernel_model
        if m is None:
            return []
        return list(m.parameters()) if hasattr(m, "parameters") else list(self.backend.parameters(m))


def learnable_kernel(backend: AbstractBackend, model: Any) -> Callable[[Tensor], Tensor]:
    """Turn a scalar-in model (e.g. ``PINN(b, [1, 32, 32, n_out])``) into a lag kernel ``Γ(τ)``."""
    fn = model.model_fn if hasattr(model, "model_fn") else model

    def kernel(tau: Tensor) -> Tensor:
        T0, T1 = int(tau.shape[0]), int(tau.shape[1])
        out = fn(backend.reshape(tau, (T0 * T1, 1)))
        return backend.reshape(out, (T0, T1, -1))
    return kernel


def memory_vector_field_loss(backend: AbstractBackend, field_fn: Callable, memory: MemoryTerm, z: Tensor,
                             target: Tensor, *, observable: Optional[Callable] = None, sign: float = -1.0) -> Tensor:
    """MSE between ``field_fn(z) + sign·memory(z)`` and measured derivatives.

    * HNN:  ``field_fn=hnn.vector_field``, ``z=[q,p]``, ``target=[q_dot,p_dot]``.
    * LNN:  ``field_fn=lnn.acceleration``, ``z=[q,q_dot]``, ``target=q_ddot`` and
      ``observable=lambda z: z[:, dim:2*dim]``.
    ``z`` must be one trajectory sampled on ``memory.times``.
    """
    pred = field_fn(z) + sign * memory(z, observable)
    return backend.mean(backend.square(pred - target))


def memory_sympnet_loss(backend: AbstractBackend, sympnet: Any, memory: MemoryTerm, z: Tensor, dt: float, *,
                        observable: Optional[Callable] = None, sign: float = -1.0) -> Tensor:
    """One-step loss for ``z_{k+1} = Φ_θ(z_k) + sign·dt·M_k`` using the observed history for ``M_k``."""
    b = backend
    M = memory(z, observable)
    pred = sympnet.forward(z[:-1]) + sign * dt * M[:-1]
    return b.mean(b.square(pred - z[1:]))


def rollout_sympnet_with_memory(backend: AbstractBackend, sympnet: Any, kernel: Callable[[Tensor], Tensor], z0: Tensor,
                                n_steps: int, dt: float, *, observable: Optional[Callable] = None,
                                sign: float = -1.0) -> Tensor:
    """Autoregressive rollout from ``z0`` of shape ``[1, state]``; returns ``[n_steps + 1, state]``.

    The memory integral uses the *predicted* history with exactly the trapezoid weights of
    :class:`MemoryTerm` (row 0 is zero, then ``dt/2, dt, ..., dt, dt/2``), so a model trained with
    :func:`memory_sympnet_loss` is rolled out with the same discretisation.
    """
    b = backend
    hist = [z0]
    for n in range(n_steps):
        if n == 0:
            M = None
        else:
            H = b.concatenate(hist, axis=0)                              # [n+1, state]
            o = H if observable is None else observable(H)
            w = np.full(n + 1, dt); w[0] = w[-1] = 0.5 * dt
            lags = b.tensor(((n - np.arange(n + 1)) * dt).reshape(1, n + 1))
            G = b.reshape(kernel(lags), (n + 1, -1))                     # [n+1, 1 or state]
            M = b.reshape(b.sum(G * b.tensor(w.reshape(n + 1, 1)) * o, axis=0), (1, -1))
        nxt = sympnet.forward(hist[-1])
        hist.append(nxt if M is None else nxt + sign * dt * M)
    return b.concatenate(hist, axis=0)