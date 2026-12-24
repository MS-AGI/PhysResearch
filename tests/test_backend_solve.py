"""Backend contract tests for batched differentiable linear solves."""

import importlib.util

import numpy as np
import pytest


def _make_backend(name):
    if name == "torch":
        from physresearch.backends.torch_backend import TorchBackend
        return TorchBackend()
    if name == "jax":
        from physresearch.backends.jax_backend import JAXBackend
        return JAXBackend()
    if name == "tensorflow":
        from physresearch.backends.tensorflow_backend import TensorFlowBackend
        return TensorFlowBackend()
    if name == "paddle":
        from physresearch.backends.paddle_backend import PaddleBackend
        return PaddleBackend()
    raise ValueError(name)


_FRAMEWORK_MODULES = {
    "torch": "torch",
    "jax": "jax",
    "tensorflow": "tensorflow",
    "paddle": "paddle",
}
AVAILABLE = [
    name for name, module in _FRAMEWORK_MODULES.items()
    if importlib.util.find_spec(module) is not None
]

# Initialize every installed backend during collection. If a framework is
# installed but its PhysResearch backend is broken, surface that error instead of
# silently excluding it from coverage.
for _name in AVAILABLE:
    _make_backend(_name)

if not AVAILABLE:
    pytest.skip("No PhysResearch numeric backend is installed.", allow_module_level=True)


@pytest.mark.parametrize("name", AVAILABLE)
def test_solve_handles_batched_linear_systems(name):
    backend = _make_backend(name)
    matrices = backend.tensor(np.array([
        [[2.0, 0.0], [0.0, 4.0]],
        [[1.0, 0.0], [0.0, 3.0]],
    ], dtype=np.float32))
    rhs = backend.tensor(np.array([[2.0, 8.0], [3.0, 6.0]], dtype=np.float32))

    solution = backend.solve(matrices, rhs)
    expected = np.array([[1.0, 2.0], [3.0, 2.0]], dtype=np.float32)
    np.testing.assert_allclose(backend.to_numpy(solution), expected, rtol=1e-5, atol=1e-6)


GRADIENT_BACKENDS = [name for name in AVAILABLE if name != "paddle"]


@pytest.mark.parametrize("name", GRADIENT_BACKENDS)
def test_solve_is_differentiable_where_backend_autodiff_is_supported(name):
    backend = _make_backend(name)
    matrices = backend.tensor(np.array([
        [[2.0, 0.0], [0.0, 4.0]],
        [[1.0, 0.0], [0.0, 3.0]],
    ], dtype=np.float32))
    rhs = backend.tensor(np.array([[2.0, 8.0], [3.0, 6.0]], dtype=np.float32))
    rhs_gradient = backend.grad(
        lambda candidate: backend.sum(backend.square(backend.solve(matrices, candidate)))
    )(rhs)
    gradient = np.asarray(backend.to_numpy(rhs_gradient))
    assert gradient.shape == (2, 2)
    assert np.isfinite(gradient).all()
