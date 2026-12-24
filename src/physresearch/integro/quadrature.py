"""Quadrature rules shared by every integro-differential model and solver (pure NumPy)."""
from __future__ import annotations

from functools import lru_cache
from typing import Sequence, Tuple, Union

import numpy as np


@lru_cache(maxsize=64)
def _gl(n: int) -> Tuple[np.ndarray, np.ndarray]:
    x, w = np.polynomial.legendre.leggauss(int(n))
    x.setflags(write=False)
    w.setflags(write=False)
    return x, w


def gauss_legendre(n: int, a: float = -1.0, b: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """``n``-point Gauss-Legendre nodes and weights mapped to ``[a, b]``."""
    if int(n) < 1:
        raise ValueError("n must be a positive integer.")
    x, w = _gl(n)
    half = 0.5 * (b - a)
    return half * x + 0.5 * (a + b), half * w


def tensor_gauss_legendre(
    bounds: Sequence[Tuple[float, float]], n: Union[int, Sequence[int]] = 16,
) -> Tuple[np.ndarray, np.ndarray]:
    """Tensor-product Gauss-Legendre rule on a box. Returns points ``[M, d]`` and weights ``[M]``."""
    d = len(bounds)
    ns = [int(n)] * d if np.isscalar(n) else [int(v) for v in n]
    if len(ns) != d:
        raise ValueError("n must be a scalar or have one entry per dimension.")
    rules = [gauss_legendre(k, lo, hi) for k, (lo, hi) in zip(ns, bounds)]
    grids = np.meshgrid(*[r[0] for r in rules], indexing="ij")
    wgrid = np.meshgrid(*[r[1] for r in rules], indexing="ij")
    pts = np.stack([g.reshape(-1) for g in grids], axis=-1)
    w = np.prod(np.stack([g.reshape(-1) for g in wgrid], axis=0), axis=0)
    return pts, w


def trapezoid_weights(t: np.ndarray) -> np.ndarray:
    """Composite trapezoid weights for a (possibly non-uniform) 1-D grid."""
    t = np.asarray(t, dtype=float)
    if t.ndim != 1 or t.size < 2 or np.any(np.diff(t) <= 0):
        raise ValueError("grid must be strictly increasing with at least two points.")
    w = np.zeros_like(t)
    dt = np.diff(t)
    w[:-1] += 0.5 * dt
    w[1:] += 0.5 * dt
    return w


def cumulative_trapezoid_matrix(t: np.ndarray) -> np.ndarray:
    """Lower-triangular ``W`` with ``(W @ f)[i] ≈ ∫_{t_0}^{t_i} f`` (trapezoid rule)."""
    t = np.asarray(t, dtype=float)
    if t.ndim != 1 or t.size < 2 or np.any(np.diff(t) <= 0):
        raise ValueError("grid must be strictly increasing with at least two points.")
    n = t.size
    W = np.zeros((n, n))
    for i in range(1, n):
        W[i, 0] = 0.5 * (t[1] - t[0])
        for j in range(1, i):
            W[i, j] = 0.5 * (t[j + 1] - t[j - 1])
        W[i, i] = 0.5 * (t[i] - t[i - 1])
    return W


def spectral_cumulative_matrix(nodes: np.ndarray) -> np.ndarray:
    """Spectrally accurate Volterra matrix on arbitrary distinct nodes.

    ``S[i, j] = ∫_{x_0}^{x_i} ℓ_j(s) ds`` where ``ℓ_j`` is the Lagrange basis on
    ``nodes`` (``x_0`` = smallest node); use it on Gauss/Chebyshev/Legendre grids.
    """
    x = np.asarray(nodes, dtype=float)
    lo, hi = x.min(), x.max()
    if hi <= lo or np.unique(x).size != x.size:
        raise ValueError("nodes must be distinct.")
    xi = 2.0 * (x - lo) / (hi - lo) - 1.0
    n = x.size
    V = np.polynomial.legendre.legvander(xi, n - 1)                    # V[j,k] = P_k(xi_j)
    Q = np.empty((n, n))
    for k in range(n):
        c = np.zeros(n); c[k] = 1.0
        anti = np.polynomial.legendre.legint(c, lbnd=-1.0)
        Q[:, k] = np.polynomial.legendre.legval(xi, anti)
    return 0.5 * (hi - lo) * Q @ np.linalg.inv(V)


def spectral_weights(nodes: np.ndarray) -> np.ndarray:
    """Interpolatory quadrature weights ``∫ ℓ_j`` over ``[min, max]`` of ``nodes``."""
    x = np.asarray(nodes, dtype=float)
    S = spectral_cumulative_matrix(x)
    return S[np.argmax(x)]