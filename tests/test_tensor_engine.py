"""Regression tests for the tensor LaTeX engine.

Every case is checked against a hand-derived analytic answer.

Tests that build a numerical residual run on every installed ML framework
(torch, jax, tensorflow, paddle) in float64; a framework that is not installed
is skipped. Tests that only parse, validate or do symbolic work (marked
"no backend" below) need only NumPy and SymPy.
"""
import importlib.util

import numpy as np
import pytest

from physresearch.backends import get_backend
from physresearch.core.tensor_calculus import (
    CadabraTensorContext, TensorFieldSpec, build_tensor_latex_residual,
    cadabra_geometry, cadabra_simplify, parse_tensor_latex_equations,
)
from physresearch.hardware import apply_precision


@pytest.fixture(
    params=("torch", "jax", "tensorflow", "paddle"),
    ids=("torch", "jax", "tensorflow", "paddle"),
)
def backend(request):
    if importlib.util.find_spec(request.param) is None:
        pytest.skip(f"{request.param} framework is not installed")
    # cache=False: apply_precision mutates the backend instance, and the cached
    # singleton is shared with every other test module (it leaked float64 into
    # test_trainer.py's paddle runs).
    b = get_backend(request.param, cache=False)
    apply_precision(b, "float64")   # before any tensor is created
    return b


TOL = dict(atol=2e-6, rtol=1e-6)


def pts(rows):
    return np.asarray(rows, dtype=np.float64)


def T(b, P):
    """NumPy points -> backend tensor."""
    return b.tensor(P)


def run(b, residual, model, P):
    """Evaluate ``residual`` on NumPy points and return a NumPy array."""
    return np.asarray(b.to_numpy(residual(model, T(b, P))))


def minkowski(n=2, coords=("t", "x")):
    c = CadabraTensorContext()
    c.add_index_space("space", n, coordinates=coords,
                      metric_components=np.diag([-1.0] + [1.0] * (n - 1)).tolist())
    return c


def polar():
    c = CadabraTensorContext()
    c.add_index_space("space", 2, coordinates=("r", "th"),
                      metric_components=[[1.0, 0.0], [0.0, "r**2"]])
    return c


# ---------------------------------------------------------------- derivatives
def test_raised_derivative_and_box_operator(backend):
    b = backend
    c = minkowski()
    c.add_tensor("phi")
    P = pts([[0.5, 0.3], [1.2, 0.7]])
    t, x = P.T
    model = lambda p: p[..., 0] ** 2 * b.sin(p[..., 1])
    expected = -2 * np.sin(x) - t ** 2 * np.sin(x)  # -phi_tt + phi_xx
    for equation in (r"\partial_{\mu}\partial^{\mu} \phi = 0", r"\Box \phi = 0",
                     r"\partial^{\mu}\partial_{\mu} \phi = 0"):
        r = build_tensor_latex_residual(equation, b, context=c)
        np.testing.assert_allclose(run(b, r, model, P), expected, **TOL)


def test_product_rule_powers_and_functions(backend):
    b = backend
    c = CadabraTensorContext()
    c.add_index_space("space", 1, coordinates=("x",), metric_components=[[1.0]])
    c.add_tensor("u")
    c.add_tensor("v")
    r = build_tensor_latex_residual(
        r"\partial_{x}(u v) + u^{2} \partial_{x} v - \sin{u} = 0", b, context=c)
    P = pts([[0.4], [0.9]])
    x = P[:, 0]
    out = run(b, r, lambda p: b.stack((p[..., 0] ** 2, p[..., 0] ** 3), axis=-1), P)
    np.testing.assert_allclose(out, 5 * x ** 4 + 3 * x ** 6 - np.sin(x ** 2), **TOL)
    assert r.nonlinear and r.order == 1


def test_mixed_and_frac_derivatives(backend):
    b = backend
    c = CadabraTensorContext()
    c.add_index_space("space", 2, coordinates=("x", "y"), metric_components=[[1, 0], [0, 1]])
    c.add_tensor("u")
    P = pts([[0.3, 0.8], [1.1, 0.2]])
    x, y = P.T
    model = lambda p: p[..., 0] ** 3 * p[..., 1] ** 2
    for eq in (r"\frac{\partial^2 u}{\partial x \partial y} = 0", r"\partial_x \partial_y u = 0"):
        r = build_tensor_latex_residual(eq, b, context=c)
        np.testing.assert_allclose(run(b, r, model, P), 6 * x ** 2 * y, **TOL)
    r = build_tensor_latex_residual(r"\frac{\partial^{2} u}{\partial x^{2}} = 0", b, context=c)
    np.testing.assert_allclose(run(b, r, model, P), 6 * x * y ** 2, **TOL)
    assert r.order == 2 and not r.nonlinear


def test_pinned_coordinate_index_is_one_equation_not_a_ghost_component(backend):
    b = backend
    c = CadabraTensorContext()
    c.add_index_space("space", 2, coordinates=("x", "y"), metric_components=[[1, 0], [0, 1]])
    c.add_tensor("A", (("space", "up"),))
    r = build_tensor_latex_residual(r"\partial_{x}\partial_{x} A^{y} = 0", b, context=c)
    P = pts([[0.2, 0.3], [0.7, 0.4]])
    out = run(b, r, lambda p: b.stack((p[..., 0] * 0, p[..., 0] ** 3 + p[..., 1]), axis=-1), P)
    np.testing.assert_allclose(out, [1.2, 4.2], **TOL)


# --------------------------------------------------------- covariant derivatives
def test_polar_divergence_and_laplacian_use_levi_civita(backend):
    b = backend
    c = polar()
    c.add_tensor("A", (("space", "up"),))
    c.add_tensor("f")
    P = pts([[1.5, 0.3], [2.0, 0.7]])
    r_, th = P.T
    div = build_tensor_latex_residual(r"\nabla_{\mu} A^{\mu} = 0", b, context=c,
                                      connections="levi-civita")
    # model channels: A^r, A^th, f -> 3
    assert div.n_components == 3
    full = lambda p: b.stack((p[..., 0] ** 2, p[..., 0] * p[..., 1], p[..., 0] ** 3 * p[..., 1]), axis=-1)
    np.testing.assert_allclose(run(b, div, full, P), 3 * r_ + r_, **TOL)  # (1/r)d_r(r r^2) + d_th(r th)
    lap = build_tensor_latex_residual(r"\nabla_{\mu}\nabla^{\mu} f = 0", b, context=c,
                                      connections="levi-civita")
    np.testing.assert_allclose(run(b, lap, full, P), 9 * r_ * th, **TOL)
    box = build_tensor_latex_residual(r"\Box f = 0", b, context=c, connections="levi-civita")
    np.testing.assert_allclose(run(b, box, full, P), 9 * r_ * th, **TOL)


def test_covariant_derivative_of_a_covector_and_rank2_tensor(backend):
    b = backend
    c = polar()
    c.add_tensor("w", (("space", "down"),))
    # nabla^mu w_mu for w = d f with f = r^2 th^2  equals the Laplacian of f
    P = pts([[1.3, 0.4]])
    r_, th = P[0]
    r = build_tensor_latex_residual(r"\nabla^{\mu} w_{\mu} = 0", b, context=c,
                                    connections="levi-civita")
    f_r = 2 * r_ * th ** 2
    model = lambda p: b.stack((2 * p[..., 0] * p[..., 1] ** 2, 2 * p[..., 0] ** 2 * p[..., 1]), axis=-1)
    lap = 2 * th ** 2 + (1 / r_) * f_r + (1 / r_ ** 2) * 2 * r_ ** 2
    np.testing.assert_allclose(run(b, r, model, P), [lap], **TOL)


def test_explicit_components_inside_nabla_are_rejected():  # no backend
    c = polar()
    c.add_tensor("A", (("space", "up"),))
    with pytest.raises(ValueError, match="Explicit components"):
        parse_tensor_latex_equations(r"\nabla_{\mu} A^{r} = 0", c, connections="levi-civita")


def test_nabla_needs_a_connection():  # no backend
    c = minkowski()
    c.add_vector("A", "space")
    with pytest.raises(ValueError, match="connection"):
        parse_tensor_latex_equations(r"\nabla_{\mu} A^{\mu} = 0", c)


# ------------------------------------------------------------------- metrics
def test_metric_contraction_and_variance_handling(backend):
    b = backend
    c = minkowski()
    c.add_vector("A", "space")
    c.add_tensor("B", (("space", "down"),))
    P = pts([[0.0, 0.0]])
    model = lambda p: b.stack((p[..., 0] + 1, p[..., 0] + 2, p[..., 0] + 3, p[..., 0] + 4), axis=-1)
    r = build_tensor_latex_residual(r"A^{\mu} B_{\mu} = 0", b, context=c)
    np.testing.assert_allclose(run(b, r, model, P), [1 * 3 + 2 * 4], **TOL)
    r = build_tensor_latex_residual(r"g_{\mu\nu} A^{\mu} A^{\nu} = 0", b, context=c)
    np.testing.assert_allclose(run(b, r, model, P), [-1 + 4], **TOL)
    r = build_tensor_latex_residual(r"g^{\mu\nu} B_{\mu} B_{\nu} = 0", b, context=c)
    np.testing.assert_allclose(run(b, r, model, P), [-9 + 16], **TOL)


def test_raise_lower_indices_contracts_same_variance(backend):
    b = backend
    c = CadabraTensorContext(raise_lower_indices=True)
    c.add_index_space("space", 2, coordinates=("r", "th"), metric_components=[[1.0, 0.0], [0.0, "r**2"]])
    c.add_tensor("Ap", (("space", "down"),))
    c.add_tensor("Bp", (("space", "up"),))
    P = pts([[2.0, 0.7]])
    ones = lambda p: b.stack([p[..., 0] * 0 + 1.0] * 4, axis=-1)
    lowered = build_tensor_latex_residual(r"Ap_{\sigma} = Bp_{\sigma}", b, context=c)
    np.testing.assert_allclose(run(b, lowered, ones, P), [[0.0, 1.0 - 4.0]], **TOL)
    raised = build_tensor_latex_residual(r"Bp^{\sigma} = Ap^{\sigma}", b, context=c)
    np.testing.assert_allclose(run(b, raised, ones, P), [[0.0, 1.0 - 0.25]], **TOL)
    # Ap_mu Bp_mu (both lower after writing) contracts through g^{mu nu}
    same = build_tensor_latex_residual(r"Ap_{\mu} Ap_{\mu} = 0", b, context=c)
    np.testing.assert_allclose(run(b, same, ones, P), [1 + 1 / 4], **TOL)


def test_strict_context_rejects_wrong_variance_and_mixed_sums():  # no backend
    c = CadabraTensorContext()
    c.add_index_space("space", 2, coordinates=("x", "y"), metric_components=[[1, 0], [0, 1]])
    c.add_tensor("Av", (("space", "down"),))
    c.add_vector("V", "space")
    with pytest.raises(ValueError, match="declared with slots"):
        parse_tensor_latex_equations(r"Av^{\mu} = 0", c)
    with pytest.raises(ValueError, match="same variance"):
        parse_tensor_latex_equations(r"Av_{\mu} Av_{\mu} = 0", c)
    with pytest.raises(ValueError, match="same free indices"):
        parse_tensor_latex_equations(r"Av_{\mu} + V^{\nu} = 0", c)


# --------------------------------------------------------- packing & channels
def test_antisymmetric_field_in_one_dimension_has_zero_channels(backend):
    c = CadabraTensorContext()
    c.add_index_space("space", 1, coordinates=("x",), metric_components=[[1.0]])
    c.add_tensor("F", (("space", "down"), ("space", "down")), symmetry="antisymmetric")
    c.add_tensor("u")
    r = build_tensor_latex_residual(r"\partial_{x} u = 0", backend, context=c)
    assert r.n_components == 1 and r._field_offsets["F"][2] == 0


def test_symmetric_and_antisymmetric_channel_counts(backend):
    b = backend
    c = minkowski(3, ("t", "x", "y"))
    c.add_tensor("S", (("space", "down"), ("space", "down")), symmetry="symmetric")
    c.add_tensor("F", (("space", "up"), ("space", "up")), symmetry="antisymmetric")
    r = build_tensor_latex_residual(r"\partial_{\mu} F^{\mu\nu} = 0", b, context=c)
    assert r._field_offsets["S"][2] == 6 and r._field_offsets["F"][2] == 3
    assert r.n_components == 9
    # F^{01}=1 -> d_mu F^{mu 1}: only t-derivative of F^{01} with channels (01,02,12)
    P = pts([[0.5, 0.2, 0.1]])
    model = lambda p: b.stack([p[..., 0] * 0] * 6 + [3 * p[..., 0] ** 2, p[..., 0] * 0, p[..., 0] * 0], axis=-1)
    out = run(b, r, model, P)
    assert out.shape == (1, 3)
    np.testing.assert_allclose(sorted(np.abs(out[0])), [0, 0, 3.0], **TOL)  # d_t F^{t x} = 6t -> |3.0|


def test_slot_symmetry_validation():  # no backend
    with pytest.raises(ValueError, match="Unknown symmetry"):
        TensorFieldSpec("T", (("s", "down"), ("s", "down")), symmetry="symetric")
    with pytest.raises(ValueError, match="same variance"):
        TensorFieldSpec("T", (("s", "up"), ("s", "down")), symmetry="symmetric")
    with pytest.raises(ValueError, match="four slots"):
        TensorFieldSpec("R", (("s", "down"),) * 3, symmetry="riemann")
    with pytest.raises(ValueError, match="same variance"):
        TensorFieldSpec("R", (("s", "up"),) + (("s", "down"),) * 3, symmetry="riemann")


# --------------------------------------------------- state isolation (Cadabra)
try:
    import cadabra2 as cadabra
except ImportError:  # the numerical engine tests above do not need Cadabra
    cadabra = None
needs_cadabra = pytest.mark.skipif(cadabra is None, reason="cadabra2 is not installed")


def _ctx_with(symmetry):
    c = minkowski()
    c.add_tensor("T", (("space", "down"), ("space", "down")), symmetry=symmetry)
    return c


@needs_cadabra
def test_cadabra_properties_do_not_leak_between_contexts_or_calls():
    sym, anti = _ctx_with("symmetric"), _ctx_with("antisymmetric")
    for _ in range(2):  # repeat: order must not matter
        assert str(cadabra_simplify(r"T_{\mu\nu} + T_{\nu\mu}", context=anti)) == "0"
        assert "2" in str(cadabra_simplify(r"T_{\mu\nu} + T_{\nu\mu}", context=sym))
    # a property declared in one stand-alone call is invisible to the next
    assert str(cadabra_simplify("Q_{a b} + Q_{b a}", properties=[("AntiSymmetric", "Q_{a b}")])) == "0"
    assert "Q_{b a}" in cadabra_simplify("Q_{a b} + Q_{b a}") or "2" in cadabra_simplify("Q_{a b} + Q_{b a}")
    # and nothing leaked into the process-wide kernel
    ex = cadabra.Ex("Q_{a b} + Q_{b a}")
    cadabra.canonicalise(ex)
    assert str(ex).replace(" ", "") != "0"


@needs_cadabra
def test_same_label_in_two_index_spaces_across_contexts():
    a = CadabraTensorContext()
    a.add_index_space("one", 2, coordinates=("x", "y"))
    a.add_tensor("V", (("one", "up"),))
    b = CadabraTensorContext()
    b.add_index_space("big", 5)
    b.add_tensor("V", (("big", "up"),))
    b.add_tensor("W", (("big", "down"),))
    for ctx in (a, b, a):
        assert [(i.name, i.variance) for i in ctx.free_indices(ctx.expression(r"V^{a}"))] == [("a", "up")]
    assert str(b.simplify(r"V^{a} W_{a}")).replace(" ", "") in ("V^{a}W_{a}",)


@needs_cadabra
def test_bound_equation_free_indices_and_printing():
    c = minkowski()
    c.add_vector("A", "space")
    (eq,) = parse_tensor_latex_equations(r"\partial_{\mu} A^{\mu} = 0", c)
    assert c.free_indices(eq) == ()
    (eq,) = parse_tensor_latex_equations(r"\partial_{\mu} A^{\nu} = 0", c)
    assert {(i.name, i.variance) for i in c.free_indices(eq)} == {("mu", "down"), ("nu", "up")}
    assert "A^{\\nu}" in str(eq)


# ------------------------------------------------------------------ geometry
def test_geometry_of_the_two_sphere():  # no backend
    c = CadabraTensorContext()
    c.add_index_space("s2", 2, coordinates=("th", "ph"),
                      metric_components=[[1, 0], [0, "sin(th)**2"]])
    import sympy as sp
    g = cadabra_geometry(c, "s2")
    th = sp.Symbol("th", real=True)
    assert sp.simplify(g["connection"][0][1][1] + sp.sin(th) * sp.cos(th)) == 0
    assert sp.simplify(g["ricci_scalar"] - 2) == 0
    assert sp.simplify(g["ricci"][1][1] - sp.sin(th) ** 2) == 0
    assert sp.simplify(g["riemann"][0][1][0][1] - sp.sin(th) ** 2) == 0


def test_geometry_of_flat_default_metric_is_zero():  # no backend
    c = CadabraTensorContext()
    c.add_index_space("space", 2, coordinates=("x", "y"))
    g = cadabra_geometry(c, "space")
    assert g["ricci_scalar"] == 0 and all(v == 0 for row in g["ricci"] for v in row)


def test_invalid_metrics_are_rejected_at_declaration():  # no backend
    c = CadabraTensorContext()
    with pytest.raises(ValueError, match="singular"):
        c.add_index_space("a", 2, coordinates=("x", "y"), metric_components=[[1, 1], [1, 1]])
    with pytest.raises(ValueError, match="not symmetric"):
        c.add_index_space("b", 2, coordinates=("u", "v"), metric_components=[[1, 2], [0, 1]])


# ---------------------------------------------------------------- misc API
def test_point_columns_and_parameters_and_unsafe_input(backend):
    b = backend
    c = minkowski()
    c.add_tensor("u")
    r = build_tensor_latex_residual(r"\partial_{t} u = c u", b, context=c,
                                    parameters={"c": 2.0}, time_coordinate="t")
    assert r.point_columns == ("x", "t")
    P = pts([[0.4, 0.3]])  # columns (x, t)
    out = run(b, r, lambda p: b.exp(2 * p[..., 1]) * p[..., 0], P)  # u = x e^{2t}
    np.testing.assert_allclose(out, [0.0], atol=1e-5)
    for bad in (r"\partial_{t} u = 0; __import__('os')", r"u = os", r"\partial_{t} u"):
        with pytest.raises(ValueError):
            parse_tensor_latex_equations(bad, c)
    with pytest.raises(ValueError, match="(?i)parameter"):
        build_tensor_latex_residual(r"u = c", b, context=c, parameters={"c": float("nan")})