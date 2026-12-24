import importlib
import importlib.util

import numpy as np
import pytest

from physresearch.core.pde_residual import _laplacian


def _make_backend(module_name, backend_name):
    framework = {
        "torch_backend": "torch",
        "jax_backend": "jax",
        "tensorflow_backend": "tensorflow",
        "paddle_backend": "paddle",
    }[module_name]
    if importlib.util.find_spec(framework) is None:
        pytest.skip(f"{framework} framework is not installed")
    module = importlib.import_module(f"physresearch.backends.{module_name}")
    return getattr(module, backend_name)()


@pytest.mark.parametrize(
    ("module_name", "backend_name"),
    [
        ("torch_backend", "TorchBackend"),
        ("jax_backend", "JAXBackend"),
        ("tensorflow_backend", "TensorFlowBackend"),
        ("paddle_backend", "PaddleBackend"),
    ],
)
@pytest.mark.parametrize("mode", ["reverse", "forward", "taylor"])
def test_laplacian_is_per_sample_hessian_trace(module_name, backend_name, mode):
    backend = _make_backend(module_name, backend_name)
    points = backend.tensor([[1.0, 0.5], [2.0, -1.0], [-0.5, 3.0]])

    def field(x):
        return (
            x[..., 0] * backend.sum(x[..., 0])
            + x[..., 1] ** 2
            + 3.0 * x[..., 0] * x[..., 1]
        )

    laplacian = _laplacian(backend, field, points, spatial_dims=2, mode=mode)
    np.testing.assert_allclose(
        backend.to_numpy(laplacian),
        np.full(3, 4.0),
        atol=1e-5,
    )


def test_torch_laplacian_preserves_parameter_gradients():
    torch = pytest.importorskip("torch")
    from physresearch.backends.torch_backend import TorchBackend

    backend = TorchBackend()
    scale = torch.nn.Parameter(backend.tensor(2.0))
    points = backend.tensor([[1.0, 0.5], [2.0, -1.0]])
    laplacian = _laplacian(
        backend,
        lambda x: scale * (x[..., 0] ** 2 + x[..., 1] ** 2),
        points,
    )

    laplacian.sum().backward()

    assert torch.allclose(scale.grad, backend.tensor(8.0))
