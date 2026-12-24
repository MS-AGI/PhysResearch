"""
physresearch/_rng.py

One place that turns "an optional rng" into a ``numpy.random.Generator``.

Kept in its own tiny module so ``utils``, ``geometry`` and the trainer can all share it
without importing each other.
"""
from __future__ import annotations

from typing import Union

import numpy as np

__all__ = ["RNGLike", "resolve_rng"]

RNGLike = Union[None, int, np.random.Generator]


def resolve_rng(rng: RNGLike = None) -> np.random.Generator:
    """
    Turn ``rng`` into a ``numpy.random.Generator``.

    * a ``Generator`` is returned unchanged; an ``int`` seeds a new one;
    * ``None`` draws a fresh Generator seeded from NumPy's *global* stream.  Every sampler
      is therefore reproducible after ``physresearch.set_global_seed`` (or ``np.random.seed``),
      while successive calls still give different points.  (A bare ``default_rng()`` would
      use OS entropy and ignore the global seed.)
    """
    if rng is None:
        return np.random.default_rng(int(np.random.randint(0, 2 ** 31 - 1)))
    return np.random.default_rng(rng)
