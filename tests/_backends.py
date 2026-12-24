"""Run a model test module once per NN backend."""
import numpy as np
import pytest

from physresearch.backends import get_backend

BACKENDS = ["torch", "jax", "tensorflow", "paddle"]


@pytest.fixture(scope="module", params=BACKENDS, autouse=True)
def _each_backend(request):
    pytest.importorskip(request.param)
    if request.param == "jax":
        pytest.importorskip("optax")
    request.module.backend = get_backend(request.param)
    yield request.module.backend


def to_np(backend, x):
    if isinstance(x, (int, float, complex, list, tuple, np.ndarray)):
        return np.asarray(x)
    return np.asarray(backend.to_numpy(x))


def uniform(*shape, seed=0):
    """Framework-neutral float32 samples in [0, 1)."""
    return np.random.default_rng(seed).random(shape).astype(np.float32)


def complex_dtype(backend):
    if backend.name == "torch":
        import torch
        return torch.complex64
    if backend.name == "jax":
        return np.complex64
    return "complex64"


# Marks a test that inspects PyTorch internals; conftest.py deselects its other
# backend variants, since they could never run.
torch_only = pytest.mark.torch_only


def assert_close(backend, actual, expected, rtol=1e-5, atol=1e-6, **_):
    np.testing.assert_allclose(to_np(backend, actual), to_np(backend, expected),
                               rtol=rtol, atol=atol)