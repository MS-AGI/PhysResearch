"""Shared setup for the PhysAI examples: let AutoOptimizer decide everything.

Every example builds a ``ProblemSpec`` (physics only: equation, domain, target loss), then calls
``auto_setup``. That runs ``AutoOptimizer`` in hardware-aware mode, so the network size, number of
collocation / boundary points, batch size, learning rate, scheduler, L-BFGS phase, precision and
memory fit all come from the plan for the machine the example runs on. Nothing here hand-tunes
those values.
"""
from __future__ import annotations

import json

import numpy as np

from physai import apply_precision
from physai.backends import get_backend
from physai.core.auto_optimizer import AutoOptimizer
from physai.models.pinn import PINN

TARGET_LOSS = 1e-6  # total-loss convergence target used by every example
MAX_EPOCHS = 2000   # epoch budget used by every example (the library default of 20000 is far longer)


def auto_setup(spec, backend_name: str = "torch", *, verbose: bool = True):
    """Return ``(backend, config, np_dtype)`` planned for this machine."""
    backend = get_backend(backend_name)
    config = AutoOptimizer(backend, verbose=verbose, hardware="auto").analyse(spec)
    apply_precision(backend, config.training.dtype)  # before any model / point creation
    np_dtype = np.float64 if config.training.dtype == "float64" else np.float32
    return backend, config, np_dtype


def pinn_from_config(backend, config):
    """PINN with exactly the architecture AutoOptimizer chose."""
    return PINN(
        backend,
        layer_sizes=config.model.layer_sizes,
        activation=config.model.activation,
        use_residual=config.model.use_residual,
    )


def uniform_points(rng, bounds, n, dtype):
    """``n`` uniform samples in the box ``bounds`` -> array [n, len(bounds)]."""
    return np.column_stack([rng.uniform(lo, hi, n) for lo, hi in bounds]).astype(dtype)


def rel_l2(prediction, exact):
    prediction, exact = np.asarray(prediction, float), np.asarray(exact, float)
    return float(np.linalg.norm(prediction - exact) / (np.linalg.norm(exact) + 1e-300))


def report_result(loss, rel_err=None, **extra):
    """Print one machine-readable line that the CI summary parses.

    ``loss`` is the final total training loss, ``rel_err`` the relative error against an exact or
    reference solution (``None`` when the example has none). Extra keyword values are shown too.
    """
    record = {"loss": float(loss), "rel_err": None if rel_err is None else float(rel_err)}
    record.update({key: float(value) for key, value in extra.items()})
    print("PHYSAI_RESULT " + json.dumps(record), flush=True)