"""Coverage for Cadabra tensor parsing and backend residual lowering.

These tests intentionally exercise the symbolic-to-numeric boundary with
small manufactured fields. Cadabra remains an optional field-theory dependency.
"""

import importlib.util

import numpy as np
import pytest

pytest.importorskip("cadabra2")

from physai.core.pde_residual import build_residual, unregister_pde
from physai.core.tensor_calculus import (
    CadabraTensorContext,
    TensorFieldSpec,
    TensorIndexSpaceSpec,
    build_tensor_latex_residual,
    cadabra_simplify,
    cadabra_geometry,
    parse_tensor_latex_equations,
    register_tensor_latex_pde,
)


def _make_backend(name):
    if name == "torch":
        from physai.backends.torch_backend import TorchBackend
        return TorchBackend()
    if name == "jax":
        from physai.backends.jax_backend import JAXBackend
        return JAXBackend()
    if name == "tensorflow":
        from physai.backends.tensorflow_backend import TensorFlowBackend
        return TensorFlowBackend()
    if name == "paddle":
        from physai.backends.paddle_backend import PaddleBackend
        return PaddleBackend()
    raise ValueError(name)


def _available_backends():
    framework_modules = {
        "torch": "torch",
        "jax": "jax",
        "tensorflow": "tensorflow",
        "paddle": "paddle",
    }
    available = [
        name for name, module in framework_modules.items()
        if importlib.util.find_spec(module) is not None
    ]
    # An installed backend that cannot initialize is a real collection
    # failure, not an absent optional dependency to hide from test coverage.
    for name in available:
        _make_backend(name)
    return available


BACKEND_NAMES = _available_backends()
if not BACKEND_NAMES:
    pytest.skip("No PhysAI numeric backend is installed.", allow_module_level=True)


@pytest.fixture(params=BACKEND_NAMES, ids=BACKEND_NAMES)
def backend(request):
    return _make_backend(request.param)


def _points(backend, values):
    return backend.tensor(np.asarray(values, dtype=np.float32))


def _values(backend, value):
    return np.asarray(backend.to_numpy(value))


def _vector_context():
    context = CadabraTensorContext()
    context.add_index_space(
        "space", 2, coordinates=("x", "y"),
        metric_components=[[1.0, 0.0], [0.0, 1.0]],
    )
    context.add_tensor("A", (("space", "up"),))
    return context


def test_tensor_declaration_and_variance_checks():
    context = _vector_context()
    context.add_tensor("B", (("space", "down"),))
    mu_up = context.index("mu", "space", "up")
    mu_down = -mu_up

    scalar = context.apply("A", mu_up) * context.apply("B", mu_down)
    assert context.free_indices(context.canonicalize(scalar)) == ()

    with pytest.raises(TypeError, match="requires a up index"):
        context.apply("A", mu_down)

    other = context.add_index_space("internal", 2)
    assert other.dimension == 2
    with pytest.raises(TypeError, match="wrong space"):
        context.apply("A", context.index("a", "internal", "up"))


@pytest.mark.parametrize(
    "space_spec",
    [
        {"name": "", "dimension": 1},
        {"name": "x", "dimension": 0},
        {"name": "x", "dimension": 2, "coordinates": ("x",)},
        {"name": "x", "dimension": 1, "metric_name": None},
    ],
)
def test_index_space_invalid_declarations(space_spec):
    with pytest.raises(ValueError):
        TensorIndexSpaceSpec(**space_spec)


def test_tensor_field_spec_rejects_bad_slot_variance():
    with pytest.raises(ValueError, match="Each tensor slot"):
        TensorFieldSpec("bad", (("space", "sideways"),))


def test_parser_builds_einstein_divergence_and_residual(backend):
    context = _vector_context()
    equation = r"\partial_{\mu} A^{\mu} = 0"
    parsed = parse_tensor_latex_equations(equation, context)
    assert len(parsed) == 1
    assert context.free_indices(parsed[0]) == ()

    residual = build_tensor_latex_residual(equation, backend, context=context)

    def model(points):
        x, y = points[..., 0], points[..., 1]
        return backend.stack((x * x, y * y), axis=-1)

    points = _points(backend, [[0.2, 0.4], [0.6, 0.1]])
    actual = _values(backend, residual(model, points))
    expected = np.array([1.2, 1.4], dtype=np.float32)
    np.testing.assert_allclose(actual, expected, atol=1e-5)


def test_metric_lowering_contracts_mixed_variance_model_fields(backend):
    context = _vector_context()
    context.add_tensor("B", (("space", "down"),))
    residual = build_tensor_latex_residual(
        r"A^{\mu} B_{\mu} = 0", backend, context=context,
    )
    points = _points(backend, [[0.0, 0.0], [1.0, 1.0]])

    def model(p):
        row = backend.tensor([1.0, 2.0, 3.0, 4.0])
        return row * backend.ones(p.shape[:-1] + (4,))

    np.testing.assert_allclose(
        _values(backend, residual(model, points)), np.array([11.0, 11.0]), atol=1e-6,
    )


def test_covariant_derivative_uses_bound_connection_components(backend):
    context = CadabraTensorContext()
    context.add_index_space("space", 1, coordinates=("x",), metric_components=[[1.0]])
    context.add_tensor("A", (("space", "up"),))
    context.add_tensor(
        "Gamma", (("space", "up"), ("space", "down"), ("space", "down")),
    )
    context.bind_components("Gamma", [[[2.0]]])

    residual = build_tensor_latex_residual(
        r"\nabla_{\mu} A^{\mu} = 0", backend, context=context,
        connections={"space": "Gamma"},
    )
    points = _points(backend, [[0.1], [0.7]])
    actual = _values(backend, residual(lambda p: p[..., 0] * 0 + 1, points))
    np.testing.assert_allclose(actual, np.array([2.0, 2.0]), atol=1e-6)


def test_bound_coordinate_dependent_scalar_can_be_differentiated(backend):
    context = CadabraTensorContext()
    context.add_index_space("space", 1, coordinates=("x",))
    context.add_tensor("S")
    context.bind_components("S", "x^2")

    residual = build_tensor_latex_residual(
        r"\frac{\partial S}{\partial x} = 0", backend, context=context,
    )
    points = _points(backend, [[0.2], [0.8]])
    actual = _values(backend, residual(lambda p: p[..., 0] * 0, points))
    np.testing.assert_allclose(actual, np.array([0.4, 1.6]), atol=1e-5)


@pytest.mark.parametrize(
    "equation",
    [
        r"\partial_{\mu} A^{\mu} = 0; __import__('os')",
        r"A_{\mu} = 0",
        r"\nabla_{\mu} A^{\mu} = 0",
    ],
)
def test_parser_rejects_unsafe_or_ill_typed_equations(equation):
    context = _vector_context()
    if r"\nabla" in equation:
        context.add_tensor(
            "Gamma", (("space", "up"), ("space", "down"), ("space", "down")),
        )
    with pytest.raises((ValueError, TypeError, SyntaxError)):
        parse_tensor_latex_equations(equation, context)


def test_parser_rejects_duplicate_coordinates_and_bad_symmetry():
    context = CadabraTensorContext()
    context.add_index_space("first", 1, coordinates=("x",))
    with pytest.raises(ValueError, match="unique"):
        context.add_index_space("second", 1, coordinates=("x",))

    context.add_tensor("A", (("first", "up"),))
    with pytest.raises(ValueError, match="four slots"):
        context.add_tensor("R", (("first", "up"),), symmetry="riemann")


def test_partial_derivative_chains_are_lowered_to_backend_ad(backend):
    context = _vector_context()
    residual = build_tensor_latex_residual(
        r"\partial_{x}\partial_{x} A^{y} = 0", backend, context=context,
    )

    def model(points):
        x, y = points[..., 0], points[..., 1]
        return backend.stack((x * 0, x**3 + y), axis=-1)

    points = _points(backend, [[0.2, 0.3], [0.7, 0.4]])
    np.testing.assert_allclose(
        _values(backend, residual(model, points)),
        np.array([[0.0, 1.2], [0.0, 4.2]], dtype=np.float32), atol=1e-5,
    )


def test_tensor_latex_pde_registration_and_parameter_override(backend):
    context = CadabraTensorContext()
    context.add_index_space("space", 1, coordinates=("x",))
    context.add_tensor("u")
    name = "test_tensor_latex_registry_entry"
    try:
        register_tensor_latex_pde(
            name, r"u = c", context=context, parameters={"c": 2.0},
            overwrite=True,
        )
        residual = build_residual(name, backend, c=3.0)
        points = _points(backend, [[0.0], [1.0]])
        actual = _values(backend, residual(lambda p: p[..., 0] * 0 + 4, points))
        np.testing.assert_allclose(actual, np.array([1.0, 1.0]), atol=1e-6)
    finally:
        unregister_pde(name, missing_ok=True)


def test_cadabra_geometry_builds_declared_curvature_equations():
    context = CadabraTensorContext()
    context.add_index_space("space", 2, coordinates=("x", "y"))
    geometry = cadabra_geometry(context, "space")
    assert set(geometry) == {"metric", "connection", "riemann", "ricci"}
    # ``str(Ex)`` differs between Cadabra releases (unicode Γ, spacing around
    # signs), so compare the ASCII input form with whitespace removed.
    def canonical(expression):
        return "".join(expression.input_form().split())

    assert "Gamma" in canonical(geometry["connection"])
    # Cadabra labels are per process: if an earlier test bound ``a`` to another index space,
    # this context knows it under an alias, so build the expected text from that name.
    up = context._cl("a")
    assert canonical(geometry["riemann"]) == "".join((
        "R^{a}_{b c d} - \\partial_{c} \\Gamma^{a}_{d b} "
        "+ \\partial_{d} \\Gamma^{a}_{c b} "
        "- \\Gamma^{a}_{c e} \\Gamma^{e}_{d b} "
        "+ \\Gamma^{a}_{d e} \\Gamma^{e}_{c b}"
    ).replace("^{a}", "^{" + up + "}").split())


def test_cadabra_simplifier_when_installed():
    pytest.importorskip("cadabra2")
    context = CadabraTensorContext()
    context.add_index_space("space", 4)
    context.add_tensor(
        "A", (("space", "down"), ("space", "down")), symmetry="symmetric",
    )
    simplified = cadabra_simplify(r"A_{m n} + A_{n m}", context=context)
    assert "2" in simplified


def test_cadabra_context_declares_vector_spinor_and_clifford_fields():
    context = CadabraTensorContext()
    context.add_index_space("spacetime", 4, signature=(1, -1, -1, -1))
    context.add_index_space("spinor", 4, metric_name=None, metric_symmetry=None)
    context.add_vector("A", "spacetime")
    context.add_spinor(
        "psi", "spinor", dimension=4, spinor_type="Dirac",
    )
    context.add_clifford_generator("Gamma", "spacetime", metric_name="g")
    assert context.tensor_specs["A"].slots == (("spacetime", "up"),)
    assert context.tensor_specs["psi"].conventions["cadabra_properties"][0][0] == "Spinor"
    assert context.tensor_specs["Gamma"].conventions["cadabra_properties"][0][0] == "GammaMatrix"