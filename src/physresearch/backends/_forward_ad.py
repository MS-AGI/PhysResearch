"""Framework-free helpers for forward-mode differentiation.

Some backends (PaddlePaddle) do not expose a native ``jacfwd``. They emulate it
by sweeping one-hot tangents through their ``jvp``. The assembly of those
sweeps into a Jacobian with the correct shape is independent of the framework,
so it lives here, where it can be tested without any framework installed.

Contract (shared with ``torch.func.jacfwd`` and ``jax.jacfwd``): the Jacobian of
``f`` at ``x`` has shape ``f(x).shape + x.shape``. A scalar output (a single
element) is treated as shape ``()``, so its "Jacobian" is the gradient with the
same shape as ``x`` and matches reverse mode.
"""
from __future__ import annotations

from typing import Any, Callable, Sequence, Tuple

import numpy as np

__all__ = ["jacobian_from_jvp"]


def _numel(shape: Sequence[int]) -> int:
    n = 1
    for s in shape:
        n *= int(s)
    return n


def jacobian_from_jvp(
    jvp: Callable[[Any, Any], Tuple[Any, Any]],
    x: Any,
    *,
    shape_of: Callable[[Any], Sequence[int]],
    basis: Callable[[Any, int], Any],
    stack: Callable[[Sequence[Any], int], Any],
    reshape: Callable[[Any, Tuple[int, ...]], Any],
) -> Any:
    """Assemble ``d f / d x`` from one JVP per input element.

    Parameters
    ----------
    jvp : ``jvp(x, tangent) -> (f(x), J @ tangent)``.
    x : the input tensor (any rank).
    shape_of, basis, stack, reshape : the framework's shape accessor, a builder
        of the one-hot tangent for flat element ``i`` (same shape and dtype as
        ``x``), ``stack(list, axis)``, and ``reshape(tensor, shape)``.

    Cost: one JVP per element of ``x``, the same number of tangents
    ``jacfwd`` evaluates (which batches them with ``vmap``).
    """
    in_shape = tuple(int(s) for s in shape_of(x))
    n = _numel(in_shape)
    if n == 0:
        raise ValueError("cannot differentiate with respect to an empty input")
    columns = []
    out_shape = None
    for i in range(n):
        value, col = jvp(x, basis(x, i))
        if out_shape is None:
            raw = tuple(int(s) for s in shape_of(value))
            out_shape = () if _numel(raw) == 1 else raw
        columns.append(reshape(col, out_shape))
    jac = stack(columns, -1)                     # out_shape + (n,)
    return reshape(jac, out_shape + in_shape)


def one_hot_like_numpy(shape: Sequence[int], flat_index: int, dtype: Any = np.float64) -> np.ndarray:
    """One-hot array of ``shape`` with a 1 at ``flat_index`` (row-major order)."""
    v = np.zeros(_numel(shape), dtype=dtype)
    v[flat_index] = 1.0
    return v.reshape(tuple(shape))