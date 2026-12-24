import importlib
import importlib.util

import numpy as np
import pytest

from physresearch.core.pde_residual import build_residual


_BACKENDS = [
    ("torch_backend", "TorchBackend"),
    ("jax_backend", "JAXBackend"),
    ("tensorflow_backend", "TensorFlowBackend"),
]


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
    _BACKENDS,
)
def test_reverse_and_forward_grad_modes_match_for_scalar_functions(
    module_name, backend_name
):
    backend = _make_backend(module_name, backend_name)
    point = backend.tensor([1.25, -0.5])

    def field(x):
        return x[0] ** 2 + 3.0 * x[0] * x[1] + 2.0 * x[1] ** 2

    reverse = backend.grad(field, mode="reverse")(point)
    forward = backend.grad(field, mode="forward")(point)

    assert backend.to_numpy(reverse) == pytest.approx([1.0, 1.75], abs=1e-5)
    assert backend.to_numpy(forward) == pytest.approx([1.0, 1.75], abs=1e-5)


@pytest.mark.parametrize(
    ("module_name", "backend_name"),
    [
        *_BACKENDS,
        ("paddle_backend", "PaddleBackend"),
    ],
)
def test_reverse_grad_of_vector_outputs_uses_all_ones_cotangent(
    module_name, backend_name
):
    backend = _make_backend(module_name, backend_name)
    point = backend.tensor([1.25, -0.5])

    def field(x):
        return backend.stack([x[0] ** 2, x[0] * x[1]])

    gradient = backend.grad(field, mode="reverse")(point)

    np.testing.assert_allclose(
        backend.to_numpy(gradient),
        [2.0, 1.25],
        atol=1e-5,
    )


@pytest.mark.parametrize(
    ("module_name", "backend_name"),
    _BACKENDS,
)
def test_forward_mode_returns_jacobian_for_vector_outputs(
    module_name, backend_name
):
    backend = _make_backend(module_name, backend_name)
    point = backend.tensor([1.25, -0.5])

    def field(x):
        return backend.stack([x[0] ** 2, x[0] * x[1]])

    jacobian = backend.grad(field, mode="forward")(point)

    np.testing.assert_allclose(
        backend.to_numpy(jacobian),
        [[2.5, 0.0], [-0.5, 1.25]],
        atol=1e-5,
    )


@pytest.mark.parametrize(
    ("module_name", "backend_name"),
    _BACKENDS,
)
def test_taylor_grad_mode_returns_second_directional_derivatives(
    module_name, backend_name
):
    backend = _make_backend(module_name, backend_name)
    point = backend.tensor([1.25, -0.5])

    def field(x):
        return x[0] ** 2 + 3.0 * x[0] * x[1] + 2.0 * x[1] ** 2

    second = backend.grad(field, mode="taylor")(point)

    assert backend.to_numpy(second) == pytest.approx([2.0, 4.0], abs=1e-5)


@pytest.mark.parametrize(
    ("module_name", "backend_name"),
    _BACKENDS,
)
def test_reverse_and_forward_modes_match_for_batched_scalar_functions(
    module_name, backend_name
):
    backend = _make_backend(module_name, backend_name)
    points = backend.tensor([[1.25, -0.5], [-2.0, 1.0], [0.5, 2.0]])

    def field(x):
        return x[..., 0] ** 2 + 3.0 * x[..., 0] * x[..., 1] + 2.0 * x[..., 1] ** 2

    scalarized = lambda x: backend.sum(field(x))
    reverse = backend.grad(scalarized, mode="reverse")(points)
    forward = backend.grad(scalarized, mode="forward")(points)
    expected = [[1.0, 1.75], [-1.0, -2.0], [7.0, 9.5]]

    np.testing.assert_allclose(backend.to_numpy(reverse), expected, atol=1e-5)
    np.testing.assert_allclose(backend.to_numpy(forward), expected, atol=1e-5)


@pytest.mark.parametrize(
    ("module_name", "backend_name"),
    _BACKENDS,
)
def test_taylor_mode_returns_batched_hessian_diagonal(
    module_name, backend_name
):
    backend = _make_backend(module_name, backend_name)
    points = backend.tensor([[1.25, -0.5], [-2.0, 1.0], [0.5, 2.0]])

    def field(x):
        return x[..., 0] ** 2 + 3.0 * x[..., 0] * x[..., 1] + 2.0 * x[..., 1] ** 2

    second = backend.grad(
        lambda x: backend.sum(field(x)), mode="taylor"
    )(points)
    expected = [[2.0, 4.0], [2.0, 4.0], [2.0, 4.0]]

    np.testing.assert_allclose(backend.to_numpy(second), expected, atol=1e-5)


@pytest.mark.parametrize(
    ("module_name", "backend_name"),
    _BACKENDS,
)
def test_heat_residual_matches_between_reverse_and_forward(
    module_name, backend_name
):
    backend = _make_backend(module_name, backend_name)
    points = backend.tensor([[0.2, 0.1], [-0.5, 0.7], [1.0, -0.3]])
    model = lambda x: (x[..., 0] + x[..., 1])[..., None]
    source = lambda x: backend.ones(x.shape[:-1])

    reverse = build_residual(
        "heat", backend, alpha=1.0, source_fn=source, diff_mode="reverse"
    )
    forward = build_residual(
        "heat", backend, alpha=1.0, source_fn=source, diff_mode="forward"
    )

    reverse_result = backend.to_numpy(reverse(model, points))
    forward_result = backend.to_numpy(forward(model, points))
    np.testing.assert_allclose(reverse_result, 0.0, atol=1e-5)
    np.testing.assert_allclose(forward_result, reverse_result, atol=1e-5)


@pytest.mark.parametrize("mode", ["forward", "taylor"])
@pytest.mark.filterwarnings("ignore::DeprecationWarning:gast.astn")
def test_tensorflow_modes_support_dynamic_batch_shapes(mode):
    tf = pytest.importorskip("tensorflow")
    backend = _make_backend("tensorflow_backend", "TensorFlowBackend")

    @tf.function(input_signature=[tf.TensorSpec([None, 2], dtype=tf.float32)])
    def differentiate(points):
        return backend.grad(
            lambda x: backend.sum(x ** 2),
            mode=mode,
        )(points)

    points = backend.tensor([[1.0, 2.0], [-0.5, 3.0]])
    result = backend.to_numpy(differentiate(points))
    expected = (
        2.0 * backend.to_numpy(points)
        if mode == "forward"
        else 2.0 * np.ones_like(backend.to_numpy(points))
    )
    np.testing.assert_allclose(result, expected, atol=1e-5)
