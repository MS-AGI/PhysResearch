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


def test_latex_groups_and_index_labels():
    assert tc._latex_group("  {a {b} c}", 0) == ("a {b} c", 11)
    assert tc._latex_group(r"\mu_i", 0) == (r"\mu", 3)
    assert tc._index_labels(r"\mu, i; \Gamma") == ("mu", "i", "Gamma")

    with pytest.raises(ValueError, match="Unclosed"):
        tc._latex_group("{x", 0)
    with pytest.raises(ValueError, match="Unsupported index token"):
        tc._index_labels(r"\!")
    with pytest.raises(ValueError, match="Only symbolic indices"):
        tc._index_labels("1")


def test_identifier_flattening_and_additive_splitting():
    assert tc._identifier("2-A_mu") == "field2Amu"
    assert tuple(tc._flatten_nested([1, (2, np.array([3, 4]))])) == (1, 2, 3, 4)
    assert tc._split_additive_terms(r"\left(a-b\right) + c*(d-e) + 1e-3") == (
        "(a-b)", "c*(d-e)", "1e-3",
    )
    assert tc._split_additive_terms("-a+-b + (c)+(d)") == ("-a", "-b", "(c)", "(d)")
    assert tc._split_additive_terms("(a + b)") == ("a", "b")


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


def test_context_declarations_and_derivative_cache():
    context = _context()
    assert context.add_vector("A", "space").slots == (("space", "up"),)
    assert context.add_spinor(
        "psi", "space", dimension=2, spinor_type="Dirac", anticommuting=False,
    ).commutation_group == 0
    assert context.add_clifford_generator("Gamma", "space").slots == (("space", "up"),)
    assert context.partial("A", coordinate_axis="x") == "DA0"
    assert context.partial("A", coordinate_axis="x") == "DA0"
    assert context.tensor_specs["DA0"].slots == (("space", "up"),)
    assert context.partial("A", "space") == "DA1"
    assert context.tensor_specs["DA1"].slots == (("space", "up"), ("space", "down"))

    with pytest.raises(ValueError, match="already declared"):
        context.add_tensor("A")
    with pytest.raises(ValueError, match="undeclared index space"):
        context.add_tensor("B", (("other", "up"),))
    with pytest.raises(ValueError, match="Riemann symmetry"):
        context.add_tensor("R", (("space", "up"),), symmetry="riemann")
    assert context.add_tensor("R4", (("space", "up"),) * 4, symmetry="riemann").symmetry == "riemann"
    with pytest.raises(ValueError, match="slot variance"):
        context.add_tensor("Bad", (("space", "sideways"),))
    with pytest.raises(ValueError, match="already declared"):
        context.add_index_space("space", 2)

    nonmetric = tc.CadabraTensorContext()
    nonmetric.add_index_space("spinor", 2, metric_name=None, metric_symmetry=None)
    with pytest.raises(KeyError, match="missing"):
        nonmetric.add_clifford_generator("Gamma", "missing")


def test_context_partial_selects_coordinate_spaces_and_avoids_name_collisions():
    context = tc.CadabraTensorContext()
    context.add_index_space("abstract", 2)
    context.add_index_space("coordinates", 1, coordinates=("x",))
    context.add_tensor("S")
    assert context.partial("S") == "DS0"

    context.add_tensor("DS1")
    assert context.partial("S", "coordinates", coordinate_axis="x") == "DS1D"
    assert context.tensor_specs["DS1D"].slots == ()


def test_context_rejects_duplicate_coordinates_and_invalid_index_operations():
    context = _context(("x",))
    with pytest.raises(ValueError, match="Coordinate names must be unique"):
        context.add_index_space("other", 1, coordinates=("x",))
    with pytest.raises(KeyError, match="has not been declared"):
        context.index("i", "other")
    with pytest.raises(ValueError, match="variance"):
        context.index("i", "space", "sideways")
    with pytest.raises(KeyError, match="not been declared"):
        context.partial("A", "space")

    context.add_tensor("S")
    no_coordinates = tc.CadabraTensorContext()
    no_coordinates.add_index_space("space", 1)
    no_coordinates.add_tensor("S")
    with pytest.raises(ValueError, match="coordinate-bearing"):
        no_coordinates.partial("S", "space")
    with pytest.raises(KeyError, match="has not been declared"):
        context.bind_components("missing", 1)
    context.partial("S", coordinate_axis="x")
    with pytest.raises(ValueError, match="generated from their source"):
        context.bind_components("DS0", 1)


def test_context_partial_and_tensor_application_validation():
    context = _context()
    context.add_vector("A", "space")
    index = context.index("mu", "space")
    with pytest.raises(KeyError, match="has not been declared"):
        context.apply("missing")
    with pytest.raises(ValueError, match="received 0 indices"):
        context.apply("A")
    with pytest.raises(TypeError, match="context.index"):
        context.apply("A", "mu")
    with pytest.raises(TypeError, match="requires up variance"):
        context.apply("A", -index)
    with pytest.raises(ValueError, match="not declared"):
        context.partial("A", coordinate_axis="z")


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


def test_context_collects_index_names_and_finds_free_indices():
    context = _context()
    context.add_vector("A", "space")
    context.add_tensor("B", (("space", "down"),))
    context._collect_index_names(r"A^{\mu} B_{\mu}")
    assert context.free_indices(r"A^{\mu} B_{\mu}") == ()
    assert context.free_indices(r"A^{\mu}") == (tc.CadabraIndex("mu", "space", "up"),)
    with pytest.raises(ValueError, match="wrong number or variance"):
        context._collect_index_names(r"A_{\nu}")
    context._index_names["space"].add("nu")
    with pytest.raises(ValueError, match="same free indices"):
        context.free_indices(r"A^{\mu} + A^{\nu}")

    context._index_names["space"].add("q")
    context._index_names["other"] = {"q"}
    with pytest.raises(ValueError, match="unique space/variance"):
        context.free_indices("A^q")
    with pytest.raises(ValueError, match="unique space/variance"):
        context.free_indices(r"A^{\mu} A^{\mu}")
    assert context.free_indices("") == ()


def test_context_fresh_dummy_labels():
    context = _context(("x",))
    context.index("i", "space")
    context.add_tensor("S", (("space", "down"), ("space", "down")), symmetry="symmetric")
    assert context._fresh_index_label("space") == "a"

    context._index_names["space"].update("abcdefghijklnopqrstuvwxyz")
    with pytest.raises(ValueError, match="No unused"):
        context._fresh_index_label("space")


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


def test_slot_parsing_ordering_and_field_aliases():
    context = _context()
    context.add_tensor("T", (("space", "up"), ("space", "down"), ("space", "up")))
    groups = tc._read_slot_groups(r"_{j}^{i k}")
    assert groups == [("down", "j"), ("up", "i"), ("up", "k")]
    assert tc._order_slot_groups(groups, context.tensor_specs["T"]) == [
        ("up", "i"), ("down", "j"), ("up", "k"),
    ]
    assert tc._field_aliases(context)[0] == ("T", context.tensor_specs["T"])
    assert tc._read_slot_groups(" ") == []
    assert tc._read_slot_groups("_{i}   ") == [("down", "i")]

    with pytest.raises(ValueError, match="wrong number or variance"):
        tc._order_slot_groups([("up", "i")], context.tensor_specs["T"])


def test_field_reference_parsing_and_rendering():
    context = _context()
    context.add_vector("A", "space")
    spec, groups, end = tc._field_reference_at("  A^{\\mu} + 0", 0, context)
    assert spec.name == "A"
    assert groups == [("up", "mu")]
    assert end == 9  # trailing whitespace is not part of the reference
    assert tc._render_reference("A", spec, groups) == r"A^{mu}"
    with pytest.raises(ValueError, match="declared tensor field"):
        tc._field_reference_at("unknown", 0, context)


def test_equation_normalization_and_derivative_rewriting():
    context = _context()
    context.add_vector("A", "space")
    context.index("mu", "space")
    assert tc._normalize_equation(r"\begin{equation} A^{\mu}=0 \end{equation}") == r"A^{\mu}=0"
    assert tc._rewrite_partial_fractions(
        r"\frac{\partial}{\partial x} A"
    ) == r"\partial_{x} A"
    assert tc._rewrite_partial_fractions(
        r"\frac{\partial}{\partial {x}} A"
    ) == r"\partial_{x} A"
    assert tc._rewrite_derivatives(r"\partial_x A^{\mu}", context, {}) == r"DA0^{mu}"
    assert tc._rewrite_derivatives(r"\partial_{\mu} A^{\mu}", context, {}) == r"DA1^{mu}_{mu}"
    assert tc._rewrite_derivatives(r"\partial_x {A^{\mu}}", context, {}) == r"DA0^{mu}"

    with pytest.raises(ValueError, match="punctuation"):
        tc._normalize_equation("u=0;")
    with pytest.raises(ValueError, match="exactly one"):
        context._prepare_sources("A^{mu}")
    with pytest.raises(ValueError, match="exactly one index"):
        tc._rewrite_derivatives(r"\partial_{ij} A^{\mu}", context, {})
    with pytest.raises(ValueError, match="Cannot resolve derivative index"):
        tc._rewrite_derivatives(r"\partial_z A^{\mu}", context, {})

    ambiguous = _context(("x",))
    ambiguous.add_index_space("other", 1, coordinates=("y",))
    ambiguous.add_tensor("A", (("space", "up"),))
    ambiguous.index("q", "space")
    ambiguous.index("q", "other")
    with pytest.raises(ValueError, match="ambiguous across index spaces"):
        tc._rewrite_derivatives(r"\partial_q A^{q}", ambiguous, {})

    coordinate_connection_context = _context(("x",))
    coordinate_connection_context.add_vector("A", "space")
    coordinate_connection_context.add_tensor(
        "Gamma", (("space", "up"), ("space", "down"), ("space", "down")),
    )
    rewritten = tc._rewrite_derivatives(
        r"\nabla_x A^i", coordinate_connection_context, {"space": "Gamma"},
    )
    assert "DA" in rewritten and "Gamma" in rewritten


def test_covariant_derivative_text_and_connection_validation():
    context = _context(("x",))
    context.add_vector("A", "space")
    context.add_tensor(
        "Gamma", (("space", "up"), ("space", "down"), ("space", "down")),
    )
    context.index("mu", "space")
    result = tc._rewrite_derivatives(
        r"\nabla_{\mu} A^{\mu}", context, {"space": "Gamma"},
    )
    assert "DA0" in result and "Gamma" in result and "A" in result

    with pytest.raises(ValueError, match="No connection declared"):
        tc._rewrite_derivatives(r"\nabla_{\mu} A^{\mu}", context, {})
    with pytest.raises(KeyError, match="has not been declared"):
        tc._covariant_derivative_text(
            context, context.tensor_specs["A"], [("up", "mu")],
            "mu", "space", "DA0", {"space": "missing"},
        )
    with pytest.raises(ValueError, match="No connection declared"):
        tc._covariant_derivative_text(
            context, context.tensor_specs["A"], [("up", "mu")],
            "mu", "space", "DA0", {},
        )
    context.add_tensor("B", (("space", "down"),))
    lower_derivative = context.partial("B", "space")
    lower = tc._covariant_derivative_text(
        context, context.tensor_specs["B"], [("down", "mu")],
        "mu", "space", lower_derivative, {"space": "Gamma"},
    )
    assert "-(Gamma" in lower
    context.add_tensor("BadGamma", (("space", "down"),))
    context.tensor_specs["BadGamma"] = tc.TensorFieldSpec(
        "BadGamma", (("space", "down"),),
    )
    with pytest.raises(ValueError, match="must have slots"):
        tc._covariant_derivative_text(
            context, context.tensor_specs["A"], [("up", "mu")],
            "mu", "space", "DA0", {"space": "BadGamma"},
        )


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


def test_component_patterns_and_metric_inversion():
    context = tc.CadabraTensorContext()
    context.add_index_space(
        "space", 2, coordinates=("x", "y"),
        metric_components=np.array([[2, 0], [0, 4]]),
    )
    context.add_tensor("T", (("space", "up"), ("space", "down")))
    assert tc._component_pattern("T", context.tensor_specs["T"], (1, 0), context) == "T^{y}_{x}"
    assert tc._inverse_matrix([[0, 1], [1, 0]]) == [[0.0, 1.0], [1.0, 0.0]]
    assert tc._inverse_matrix([[2]]) == [[0.5]]
    with pytest.raises(ValueError, match="square"):
        tc._inverse_matrix([[1, 2]])
    with pytest.raises(ValueError, match="singular"):
        tc._inverse_matrix([[1, 2], [2, 4]])

    rules = tc._metric_rules(context)
    assert ("g_{x x}", "2") in rules
    assert ("g^{y y}", "0.25") in rules


def test_scalar_latex_rewriting_and_ast_validation():
    assert tc._replace_braced_macro(r"\sqrt{x^2}", r"\sqrt", "sqrt") == "sqrt(x^2)"
    assert tc._replace_braced_macro(r"\sin x", r"\sin", "sin") == r"\sin x"
    assert tc._replace_latex_fractions(r"\frac   {1}   {x+1}") == "((1)/(x+1))"
    assert tc._scalar_latex_to_python(r"3 x + \sin{x} + y^2") == "3*x+sin(x)+y**2"
    assert tc._scalar_latex_to_python(r"\cos x + \pi + a\cdot b") == "cos*x+pi+a*b"
    assert tc._scalar_latex_to_python(r"\exp{x} + \log{x} + \tanh{x}") == "exp(x)+log(x)+tanh(x)"
    assert tc._scalar_latex_to_python(r"\abs{x} + \tan{x}") == "abs(x)+tan(x)"
    assert isinstance(tc._validate_scalar_ast(r"\frac{1}{2}"), ast.BinOp)
    assert tc._ast_names(ast.parse("x + sin(y)", mode="eval")) == {"x", "sin", "y"}
    with pytest.raises(ValueError, match="unsupported scalar component"):
        tc._validate_scalar_ast("x +")
    assert tc._replace_braced_macro(r"\sin", r"\sin", "sin") == r"\sin"


def test_index_substitution_and_bound_component_ast_conversion():
    assert tc._replace_index_labels(r"A^{\mu}_{i}", {"mu": "x"}) == "A^{x}_{i}"
    assert tc._ast_to_cadabra(ast.parse("-x + y*z", mode="eval").body) == "(-x+(y z))"
    assert tc._ast_to_cadabra(ast.parse("x / y", mode="eval").body) == "(x/y)"
    with pytest.raises(ValueError, match="Unsupported bound-component"):
        tc._ast_to_cadabra(ast.parse("+x", mode="eval").body)
    assert tc._inverse_index(5, (2, 3)) == (1, 2)
    assert tc._inverse_index(0, ()) == ()


def test_residual_bound_components_and_component_rules():
    context = _context(("x",))
    context.add_tensor("u")
    context.add_tensor("b")
    context.add_tensor("n")
    context.bind_components("b", r"x^2")
    context.bind_components("n", 2.5)
    residual = _residual(context, ("x",))
    residual._prepare_bound_components()
    assert isinstance(residual._bound_component_asts["b"][0], ast.BinOp)
    rules = residual._component_rules()
    assert ("b", "x**(2)") not in rules
    assert any(lhs == "b" and rhs == "(x^2)" for lhs, rhs in rules)
    assert ("n", "2.5") in rules
    assert "physaiuc0" in residual._component_symbols

    context.bind_components("u", [1, 2])
    with pytest.raises(ValueError, match="expected"):
        residual._prepare_bound_components()
    context.bind_components("u", [object()])
    with pytest.raises(TypeError, match="real numbers or scalar LaTeX"):
        residual._prepare_bound_components()


def test_residual_component_shape_validation_and_derivative_depth():
    context = _context(("x",))
    context.add_tensor("u")
    context.add_tensor("v")
    context.partial("u", coordinate_axis="x")
    context.partial("Du0", coordinate_axis="x")
    residual = _residual(context, ("x",))
    assert residual._derivative_depth("DDu01") == 2
    assert residual._derivative_depth("u") == 0

    context.bind_components("v", [1, 2])
    with pytest.raises(ValueError, match="components; expected"):
        residual._prepare_bound_components()


def test_residual_field_values_and_coordinate_derivatives():
    context = _context(("x", "y"))
    context.add_tensor("u")
    context.partial("u", coordinate_axis="x")
    residual = _residual(context)
    residual._field_offsets = {"u": (0, (), 1)}
    residual.n_components = 1
    points = np.array([[1.0, 2.0], [3.0, 4.0]])
    model = lambda values: values[..., 0] * 2
    np.testing.assert_array_equal(residual._field_value(model, points, "u", ()), [2, 6])
    np.testing.assert_array_equal(residual._field_value(model, points, "Du0", ()), [1, 1])
    indexed_derivative = context.partial("u", "space")
    np.testing.assert_array_equal(
        residual._field_value(model, points, indexed_derivative, (0,)), [1, 1],
    )

    residual._field_offsets["u"] = (0, (2,), 2)
    residual.n_components = 2
    with pytest.raises(ValueError, match="flattened tensor channels"):
        residual._field_value(lambda values: values[..., :1], points, "u", (1,))

    context.add_tensor("b")
    context.add_tensor("c")
    context.add_vector("d", "space")
    context.bind_components("b", 3.0)
    context.bind_components("c", "4")
    context.bind_components("d", [5, 6])
    residual._prepare_bound_components()
    np.testing.assert_array_equal(
        residual._field_value(model, points, "b", ()), [3, 3],
    )
    np.testing.assert_array_equal(
        residual._field_value(model, points, "c", ()), [4, 4],
    )
    np.testing.assert_array_equal(
        residual._field_value(model, points, "d", (1,)), [6, 6],
    )


def test_residual_ast_evaluation_and_call():
    context = _context(("x",))
    context.add_tensor("u")
    residual = _residual(context, ("x",))
    residual._field_offsets = {"u": (0, (), 1)}
    residual.n_components = 1
    residual.parameters = {"c": 2.0}
    points = np.array([[1.0], [3.0]])
    node = ast.parse("u + x + c", mode="eval").body
    residual._compiled_components = [
        (node, {"u": ("field", "u", ()), "x": ("coordinate", 0), "c": ("parameter", "c")}),
    ]
    output = residual(lambda values: values[..., 0] * 2, points)
    np.testing.assert_array_equal(output, [5, 11])

    expression = ast.parse("sin(x) + 2 ** 3 - -1", mode="eval").body
    assert residual._eval_ast(expression, {}, {"x": np.array([0.0])}, {})[0] == 9
    for source, expected in (
        ("+x", 0.0), ("cos(x)", 1.0), ("exp(x)", 1.0),
        ("sqrt(x)", 0.0), ("abs(-x)", 0.0), ("pi", np.pi), ("E", np.e),
    ):
        actual = residual._eval_ast(
            ast.parse(source, mode="eval").body, {}, {"x": np.array([0.0])}, {},
        )
        np.testing.assert_allclose(actual, expected)
    assert residual._eval_ast(
        ast.parse("x * 2 / 4", mode="eval").body, {}, {"x": np.array([4.0])}, {},
    )[0] == 2.0
    with pytest.raises(ValueError, match="Unsupported scalar component operation"):
        residual._eval_ast(
            ast.parse("tan(x)", mode="eval").body, {}, {"x": np.array([1.0])}, {},
        )
    with pytest.raises(ValueError, match="Unsupported scalar symbol"):
        residual._eval_ast(ast.parse("missing", mode="eval").body, {}, {}, {})
    with pytest.raises(ValueError, match="Unsupported scalar component operation"):
        residual._eval_ast(ast.parse("[x]", mode="eval").body, {}, {"x": 1}, {})
    with pytest.raises(ValueError, match="received 2 columns"):
        residual(lambda values: values[..., 0], np.ones((2, 2)))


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


def test_cadabra_geometry_riemann_signs_match_einstein_residual(monkeypatch):
    context = _context(("x",))
    monkeypatch.setattr(context, "expression", lambda source: source)

    geometry = tc.cadabra_geometry(context, "space")

    assert geometry["riemann"] == (
        r"R^{a}_{b c d} - \partial_{c} \Gamma^{a}_{d b} + \partial_{d} \Gamma^{a}_{c b} "
        r"- \Gamma^{a}_{c e} \Gamma^{e}_{d b} + \Gamma^{a}_{d e} \Gamma^{e}_{c b}"
    )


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


def test_residual_compilation_rejects_empty_prepared_equations():
    context = _context(("x",))
    context.add_tensor("u")
    context._prepare_sources = lambda equations, connections=None: ()
    with pytest.raises(ValueError, match="no residual components"):
        tc.CadabraTensorResidual(context, "u=0", _ArrayBackend())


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
