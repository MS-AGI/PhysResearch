"""Unit coverage for tensor-calculus parsing and residual helpers.

These tests exercise dependency-free behavior; Cadabra integration is covered
separately when the optional Cadabra package is installed.
"""

import ast

import numpy as np
import pytest

from physai.core import tensor_calculus as tc


class _ArrayBackend:
    def ones(self, shape):
        return np.ones(shape, dtype=np.float64)

    def sum(self, value):
        return np.sum(value)

    def stack(self, values, axis=-1):
        return np.stack(values, axis=axis)

    def grad(self, function, mode="reverse"):
        return lambda points: np.ones_like(points, dtype=np.float64)

    def sin(self, value):
        return np.sin(value)

    def cos(self, value):
        return np.cos(value)

    def exp(self, value):
        return np.exp(value)

    def sqrt(self, value):
        return np.sqrt(value)

    def abs(self, value):
        return np.abs(value)


def _context(coordinates=("x", "y"), dimension=None):
    dimension = len(coordinates) if dimension is None else dimension
    context = tc.CadabraTensorContext()
    context.add_index_space("space", dimension, coordinates=coordinates)
    return context


@pytest.fixture
def cadabra():
    return pytest.importorskip("cadabra2")


def _residual(context, coordinates=("x", "y")):
    residual = object.__new__(tc.CadabraTensorResidual)
    residual.context = context
    residual.backend = _ArrayBackend()
    residual.coordinates = coordinates
    residual.parameters = {}
    residual.diff_mode = "reverse"
    residual._field_offsets = {}
    residual._component_symbols = {}
    residual._compiled_components = []
    residual._bound_component_asts = {}
    residual.n_components = 0
    return residual


@pytest.mark.parametrize(
    "values",
    [
        {"name": "", "dimension": 1},
        {"name": "space", "dimension": True},
        {"name": "space", "dimension": 0},
        {"name": "space", "dimension": 2, "coordinates": ("x",)},
        {"name": "space", "dimension": 1, "metric_symmetry": 2},
        {"name": "space", "dimension": 1, "metric_name": None},
        {"name": "space", "dimension": 1, "signature": (0,)},
    ],
)
def test_index_space_spec_rejects_invalid_values(values):
    with pytest.raises(ValueError):
        tc.TensorIndexSpaceSpec(**values)


def test_tensor_field_spec_and_index_negation():
    with pytest.raises(ValueError, match="Tensor field name"):
        tc.TensorFieldSpec("")
    with pytest.raises(ValueError, match="Each tensor slot"):
        tc.TensorFieldSpec("bad", (("space", "sideways"),))
    with pytest.raises(ValueError, match="commutation_group"):
        tc.TensorFieldSpec("bad", commutation_group=True)

    assert -tc.CadabraIndex("i", "space", "up") == tc.CadabraIndex("i", "space", "down")
    assert -tc.CadabraIndex("i", "space", "down") == tc.CadabraIndex("i", "space", "up")


def test_context_partial_component_and_latex_group_edge_cases(cadabra):
    context = _context(("x",))
    context.add_vector("A", "space")
    index = context.index("i", "space")
    component = context.partial_component("A", index, coordinate_axis="x")
    assert str(component) == "DA0^{i}"
    with pytest.raises(ValueError, match="Unexpected end"):
        tc._latex_group(" ", 1)
    with pytest.raises(ValueError, match="metric_symmetry"):
        tc.TensorIndexSpaceSpec("space", 1, metric_symmetry=2)


def test_cadabra_declares_symmetric_tensor(cadabra):
    context = tc.CadabraTensorContext()
    context.add_index_space("space", 2)
    context.add_tensor("A", (("space", "down"), ("space", "down")), symmetry="symmetric")
    assert context.expression("A_{i j}") is not None


def test_context_simplify_rejects_unknown_cadabra_algorithm(cadabra):
    context = tc.CadabraTensorContext()
    with pytest.raises(ValueError, match="does not provide"):
        context.simplify("x", algorithms=("missing",))
    with pytest.raises(ValueError, match="does not provide"):
        context._property(cadabra, "missing", "x")


def test_context_expression_and_prepare_sources(cadabra):
    context = _context(("x",))
    context.add_tensor("u")

    expression = context.expression("u = 0")
    assert expression is not None
    prepared = context._prepare_sources("u = 0")
    assert tuple(part.strip() for part in prepared[0][:2]) == ("u", "0")
    assert len(context.parse_equations("u = 0")) == 1

    with pytest.raises(ValueError, match="exactly one"):
        context._prepare_sources("u = 0 = 1")
    with pytest.raises(ValueError, match="non-empty"):
        context._prepare_sources([])

    with pytest.raises(ValueError, match="non-empty"):
        context._prepare_sources(["u=0", ""])

    with pytest.raises(ValueError, match="punctuation"):
        context._prepare_sources("u=0; __import__('os')")


def test_context_covariant_derivative_constructs_both_variance_terms(cadabra):
    context = _context(("x",))
    context.add_vector("A", "space")
    context.add_tensor("B", (("space", "down"),))
    context.add_tensor(
        "Gamma", (("space", "up"), ("space", "down"), ("space", "down")),
    )
    upper_index = context.index("i", "space")
    lower_index = -upper_index
    derivative_index = context.index("j", "space", "down")

    upper = context.covariant_derivative(
        "A", upper_index, derivative_index=derivative_index,
        connections={"space": "Gamma"},
    )
    lower = context.covariant_derivative(
        "B", lower_index, derivative_index=derivative_index,
        connections={"space": "Gamma"},
    )
    assert upper is not None
    assert lower is not None

    with pytest.raises(KeyError, match="not been declared"):
        context.covariant_derivative(
            "missing", derivative_index=derivative_index, connections={},
        )
    with pytest.raises(ValueError, match="received 0 indices"):
        context.covariant_derivative(
            "A", derivative_index=derivative_index, connections={},
        )
    with pytest.raises(ValueError, match="No declared connection"):
        context.covariant_derivative(
            "A", upper_index, derivative_index=derivative_index, connections={},
        )


def test_public_parser_and_builder_validate_inputs(cadabra):
    context = _context(("x",))
    with pytest.raises(TypeError, match="CadabraTensorContext"):
        tc.parse_tensor_latex_equations("u=0", object())
    with pytest.raises(TypeError, match="CadabraTensorContext"):
        tc.build_tensor_latex_residual("u=0", object(), context=object())
    with pytest.raises(ValueError, match="Invalid parameter"):
        tc.parse_tensor_latex_equations("u=0", context, parameters={"for": 1})
    with pytest.raises(ValueError, match="Invalid parameter"):
        tc.parse_tensor_latex_equations("u=0", context, parameters={"bad-name": 1})
    with pytest.raises(ValueError, match="finite real"):
        tc.parse_tensor_latex_equations("u=0", context, parameters={"c": float("inf")})
    with pytest.raises(ValueError, match="overlap"):
        tc.parse_tensor_latex_equations("u=0", context, parameters={"x": 1})
    context.add_tensor("u")
    assert len(tc.parse_tensor_latex_equations("u=0", context)) == 1


def test_cadabra_geometry_validates_declarations():
    context = tc.CadabraTensorContext()
    context.add_index_space("space", 1)
    with pytest.raises(KeyError, match="has not been declared"):
        tc.cadabra_geometry(context, "missing")
    with pytest.raises(ValueError, match="needs a metric"):
        tc.cadabra_geometry(context, "space")
    no_metric = tc.CadabraTensorContext()
    no_metric.add_index_space("space", 1, metric_name=None, metric_symmetry=None, coordinates=("x",))
    with pytest.raises(ValueError, match="needs a metric"):
        tc.cadabra_geometry(no_metric, "space")


def test_cadabra_geometry_builds_declared_expressions(cadabra):
    coordinate_context = _context(("x",))
    geometry = tc.cadabra_geometry(coordinate_context, "space")
    assert set(geometry) == {"metric", "connection", "riemann", "ricci"}
    assert "partial" in str(geometry["connection"])


def test_cadabra_simplify_with_installed_cadabra(cadabra):
    context = _context(("x",))
    assert tc.cadabra_simplify("x", context=context) == "x"
    assert tc.cadabra_simplify("x", algorithms=("canonicalise",)) == "x"
    with pytest.raises(ValueError, match="does not provide"):
        tc.cadabra_simplify("x", algorithms=("missing",))
    with pytest.raises(ValueError, match="no property named"):
        tc.cadabra_simplify("x", properties=(("missing", "x"),), algorithms=())


def test_residual_compilation_rejects_bad_inputs_before_cadabra():
    no_coordinates = tc.CadabraTensorContext()
    no_coordinates.add_index_space("space", 1)
    no_coordinates.add_tensor("u")
    with pytest.raises(ValueError, match="Declare coordinates"):
        tc.CadabraTensorResidual(no_coordinates, "u=0", _ArrayBackend())

    context = _context(("x",))
    context.add_tensor("u")
    with pytest.raises(ValueError, match="Invalid parameter name"):
        tc.CadabraTensorResidual(context, "u=0", _ArrayBackend(), parameters={"for": 1})
    with pytest.raises(ValueError, match="finite real"):
        tc.CadabraTensorResidual(context, "u=0", _ArrayBackend(), parameters={"c": float("nan")})
    with pytest.raises(ValueError, match="overlap"):
        tc.CadabraTensorResidual(context, "u=0", _ArrayBackend(), parameters={"x": 1})


def test_residual_compilation_rejects_unknown_symbol(cadabra):
    context = _context(("x",))
    context.add_tensor("u")
    with pytest.raises(ValueError, match="Unbound symbol"):
        tc.CadabraTensorResidual(context, "u=unknown", _ArrayBackend())


def _contraction_context(space, coordinates, lower, upper, *, metric=True):
    context = tc.CadabraTensorContext()
    options = {} if metric else {"metric_name": None, "metric_symmetry": None}
    context.add_index_space(space, len(coordinates), coordinates=coordinates, **options)
    context.add_tensor(lower, ((space, "down"),))
    context.add_tensor(upper, ((space, "up"),))
    return context


def _contraction_terms(context, equation):
    residual = tc.CadabraTensorResidual(context, equation, _ArrayBackend())
    (node, _), = residual._compiled_components
    return sum(isinstance(item, ast.Mult) for item in ast.walk(node))


@pytest.mark.parametrize("label", ["a", "i", r"\mu"])
@pytest.mark.parametrize("wide_first", [True, False])
def test_index_label_is_not_bound_to_the_first_space_that_used_it(cadabra, label, wide_first):
    # Cadabra binds a label to the values of the first space that declared it
    # and ignores later declarations, so a contraction in a differently shaped
    # space used to expand over the wrong values (or to zero).
    wide = _contraction_context("lkwide", ("lkax", "lkay", "lkaz"), "LkV", "LkW")
    narrow = _contraction_context("lknarrow", ("lkbx", "lkby"), "LkA", "LkB")
    for context, lower, upper, dimension in (
        ((wide, "LkV", "LkW", 3), (narrow, "LkA", "LkB", 2))
        if wide_first else
        ((narrow, "LkA", "LkB", 2), (wide, "LkV", "LkW", 3))
    ):
        equation = f"{lower}_{{{label}}} {upper}^{{{label}}} = 0"
        assert _contraction_terms(context, equation) == dimension


def test_dummy_labels_are_named_per_value_set(cadabra):
    first = _contraction_context("lkone", ("lkcx", "lkcy"), "LkC", "LkD")
    second = _contraction_context("lktwo", ("lkdx", "lkdy", "lkdz"), "LkE", "LkF")
    first.add_tensor("LkS", (("lkone", "down"), ("lkone", "down")), symmetry="symmetric")
    second.add_tensor("LkT", (("lktwo", "down"), ("lktwo", "down")), symmetry="symmetric")
    first.expression("LkC_{a}")
    second.expression("LkE_{a}")
    assert first._dummy_label("lkone", 0) != second._dummy_label("lktwo", 0)
    assert tc._FAMILY_VALUES[tc._label_family(first._dummy_label("lkone", 0))] == ("lkcx", "lkcy")
    # a clashing user label is renamed for the context that needs other values
    assert first._cl("a") != second._cl("a")


def test_single_label_index_space_is_declared(cadabra):
    context = _contraction_context("lksingle", ("lkex", "lkey"), "LkG", "LkH", metric=False)
    context.add_tensor("LkI", (("lksingle", "down"),))
    assert tc.CadabraTensorResidual(context, r"LkG_{\sigma} = LkI_{\sigma}", _ArrayBackend())


def test_coordinate_cannot_reuse_a_bound_index_label(cadabra):
    first = _contraction_context("lkfirst", ("lkfx", "lkfy"), "LkJ", "LkK")
    first.expression("LkJ_{zeta} LkK^{zeta}")
    clash = tc.CadabraTensorContext()
    clash.add_index_space("lkclash", 1, coordinates=("zeta",), metric_name=None, metric_symmetry=None)
    clash.add_tensor("LkL", (("lkclash", "down"),))
    with pytest.raises(ValueError, match="already bound as an index label"):
        clash.expression("LkL_{b}")