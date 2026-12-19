"""Regression tests for the tensor / symbolic PDE pipeline gap fixes.

Covers symmetry-packed channels (including cyclic Riemann elimination),
trivial-component pruning, derived PDE metadata, coordinate-dependent metrics,
the Levi-Civita connection, index raising/lowering, solver column order, the
derivative-product nonlinearity check, ``ProblemSpec.field_shape`` and the
gravitational-wave example.
"""

import ast
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from physai.core import auto_optimizer as ao
from physai.core import tensor_calculus as tensor_calculus_module


# --------------------------------------------------------------------------
# Not Cadabra-dependent
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "expression, expected",
    [
        ("D(u, x) ** 2", True),
        ("D(u, x) * D(u, y)", True),
        ("u * D(u, x)", True),
        ("sin(D(u, x))", True),
        ("D(u, x) + D(u, y)", False),
        ("2 * D(u, x)", False),
    ],
)
def test_nonlinearity_detection_sees_derivative_products(expression, expected):
    from physai.core import latex_pde

    node = ast.parse(expression, mode="eval").body
    assert latex_pde._has_nonlinear_product(node, {"u"}) is expected


@pytest.mark.parametrize("arch", ["pinn", "fno", "deeponet", "auto", "deep_ritz"])
def test_problem_spec_accepts_field_shape_for_every_vector_arch(arch):
    spec = ao.ProblemSpec(
        pde_name="heat",
        domain=ao.DomainSpec(spatial_dims=2, bounds=[(0, 1), (0, 1)]),
        model_arch=arch, field_shape=(2, 2),
    )
    assert spec.field_shape == (2, 2)


@pytest.mark.parametrize("arch", ["hnn", "lnn"])
def test_problem_spec_still_rejects_field_shape_for_scalar_models(arch):
    with pytest.raises(ValueError, match="scalar-output"):
        ao.ProblemSpec(
            pde_name="heat",
            domain=ao.DomainSpec(spatial_dims=2, bounds=[(0, 1), (0, 1)]),
            model_arch=arch, field_shape=(2, 2),
        )


def test_field_shape_sets_flat_channels_on_pinn_and_keeps_shape_on_deep_ritz():
    domain = ao.DomainSpec(spatial_dims=2, bounds=[(0, 1), (0, 1)])
    meta = ao.PDEMeta(
        name="gap_fix", order=2, nonlinear=False, n_components=1,
        stiff=False, spectral_bias="low", recommended_arch="pinn",
    )
    pinn = ao._build_model_config("pinn", meta, domain, 0.0, (4, 4), "heat")
    assert pinn.layer_sizes[-1] == 16 and pinn.field_shape is None
    ritz = ao._build_model_config("deep_ritz", meta, domain, 0.0, (4, 4), "heat")
    assert ritz.layer_sizes[-1] == 16 and ritz.field_shape == (4, 4)
    default = ao._build_model_config("pinn", meta, domain, 0.0, None, "heat")
    assert default.layer_sizes[-1] == 1


@pytest.mark.parametrize(
    "symmetry, indices, expected",
    [
        ("symmetric", (2, 0), ((0, 2), 1)),
        ("antisymmetric", (2, 0), ((0, 2), -1)),
        ("antisymmetric", (1, 1), None),
        ("antisymmetric", (2, 0, 1), ((0, 1, 2), 1)),
        ("riemann", (1, 0, 2, 3), ((0, 1, 2, 3), -1)),
        ("riemann", (0, 1, 3, 2), ((0, 1, 2, 3), -1)),
        ("riemann", (2, 3, 0, 1), ((0, 1, 2, 3), 1)),
        ("riemann", (0, 0, 1, 2), None),
        (None, (2, 0), ((2, 0), 1)),
    ],
)
def test_canonical_component_applies_tensor_symmetries(symmetry, indices, expected):
    assert tensor_calculus_module._canonical_component(symmetry, indices) == expected


def test_cyclic_elimination_removes_one_riemann_channel_per_index_quadruple():
    tc = tensor_calculus_module
    spec = tc.TensorFieldSpec("R", (("st", "down"),) * 4, symmetry="riemann")
    entries, reps = tc._pack_tensor(spec, (4, 4, 4, 4))
    cyclic_entries, cyclic_reps = tc._pack_tensor(spec, (4, 4, 4, 4), cyclic=True)
    assert (len(reps), len(cyclic_reps)) == (21, 20)
    assert (0, 1, 2, 3) not in cyclic_reps
    # R_{0123} = R_{0213} - R_{0312} becomes a combination of independent channels
    flat = ((0 * 4 + 1) * 4 + 2) * 4 + 3
    (tag, key, combo), sign = cyclic_entries[flat]
    assert (tag, key, sign) == ("combo", (0, 1, 2, 3), 1)
    assert combo == ((cyclic_reps.index((0, 2, 1, 3)), 1), (cyclic_reps.index((0, 3, 1, 2)), -1))
    # below four dimensions no four distinct indices exist, so nothing is eliminated
    low = tc._pack_tensor(spec, (3, 3, 3, 3), cyclic=True)[1]
    assert len(low) == len(tc._pack_tensor(spec, (3, 3, 3, 3))[1]) == 6


@pytest.mark.parametrize(
    "first, second, proportional",
    [
        ("2 * D(u, x) - D(u, y)", "-D(u, x) + D(u, y) / 2", True),
        ("D(u, x) + D(u, y)", "D(u, x) - D(u, y)", False),
        ("u * D(u, x)", "3 * u * D(u, x)", True),
    ],
)
def test_proportional_components_are_recognised_as_duplicates(first, second, proportional):
    import sympy as sp
    tc = tensor_calculus_module
    x, y = sp.symbols("x y")
    env = {"u": sp.Function("u")(x, y), "D": lambda f, v: sp.Derivative(f, v), "x": x, "y": y}
    key = lambda text: tc.CadabraTensorResidual._proportional_key(
        sp, sp.expand(eval(text, {"__builtins__": {}}, env)))
    assert (key(first) == key(second)) is proportional


def test_constant_value_folds_numeric_expressions_only():
    import sympy as sp
    tc = tensor_calculus_module
    value = lambda text: tc._to_sympy(text, {})
    assert float(value("-1/4")) == pytest.approx(-0.25)
    assert float(value("2 * 3")) == pytest.approx(6.0)
    with pytest.raises(ValueError, match="Unbound symbol"):
        value("x * 3")
    assert value("x * 3") if False else tc._to_sympy("x * 3", {"x": sp.Symbol("x")}).free_symbols


def _polar_context():
    ctx = tensor_calculus_module.CadabraTensorContext()
    ctx.add_index_space("polar", 2, metric_name="g", coordinates=("r", "th"),
                        metric_components=[["1", "0"], ["0", "r^2"]])
    return ctx


def test_levi_civita_connection_matches_polar_christoffel_symbols():
    ctx = _polar_context()
    name = ctx.add_levi_civita("polar")
    assert ctx.add_levi_civita("polar") == name  # cached, not redeclared
    assert ctx.tensor_specs[name].slots == (("polar", "up"), ("polar", "down"), ("polar", "down"))
    # flat order (a, b, c): Gamma^r_{th th} = -r, Gamma^th_{r th} = Gamma^th_{th r} = 1/r
    assert ctx._bound_components[name] == [0.0, 0.0, 0.0, "-r", 0.0, "1/r", "1/r", 0.0]
    assert not ctx._metric_is_constant("polar")


def test_levi_civita_connection_is_zero_for_a_constant_metric():
    ctx = tensor_calculus_module.CadabraTensorContext()
    ctx.add_index_space("flat", 3, metric_name="g", coordinates=("x", "y", "z"),
                        metric_components=np.eye(3))
    assert set(ctx._bound_components[ctx.add_levi_civita("flat")]) == {0.0}
    assert ctx._metric_is_constant("flat")


def test_connection_shorthand_is_validated():
    ctx = _polar_context()
    assert ctx._resolve_connections("levi-civita") == {"polar": ctx.add_levi_civita("polar")}
    with pytest.raises(ValueError, match="mapping"):
        ctx._resolve_connections("christoffel")
    bare = tensor_calculus_module.CadabraTensorContext()
    bare.add_index_space("bare", 2, coordinates=("u", "v"))
    # a space with the default metric is flat: the connection is derived and zero
    name = bare._resolve_connections("levi-civita")["bare"]
    assert set(bare._bound_components[name]) == {0.0}
    nometric = tensor_calculus_module.CadabraTensorContext()
    nometric.add_index_space("nm", 2, metric_name=None, metric_symmetry=None, coordinates=("u", "v"))
    with pytest.raises(ValueError, match="metric"):
        nometric._resolve_connections("levi-civita")


# --------------------------------------------------------------------------
# Cadabra-dependent
# --------------------------------------------------------------------------

pytestmark_cadabra = pytest.mark.skipif(
    importlib.util.find_spec("cadabra2") is None or importlib.util.find_spec("jax") is None,
    reason="Cadabra and a PhysAI backend are required.",
)


@pytest.fixture(scope="module")
def backend():
    from physai.backends.jax_backend import JAXBackend

    return JAXBackend()


def _tc():
    from physai.core import tensor_calculus

    return tensor_calculus


def _space_context(dimension=3, **kwargs):
    # Cadabra keeps index-space and tensor properties in global state, so every
    # test uses its own tensor names and spaces of a given dimension share a name.
    tc = _tc()
    names = ("x", "y", "z", "w")[:dimension]
    context = tc.CadabraTensorContext(**kwargs)
    context.add_index_space(f"sp{dimension}", dimension, coordinates=names)
    context._test_space = f"sp{dimension}"
    return context


@pytestmark_cadabra
@pytest.mark.parametrize(
    "symmetry, packed, legacy",
    [("symmetric", 6, 9), ("antisymmetric", 3, 9), (None, 9, 9)],
)
def test_symmetric_tensors_use_independent_channels(backend, symmetry, packed, legacy):
    tc = _tc()
    context = _space_context()
    name = "Sym" + str(symmetry)[:3]
    context.add_tensor(name, ((context._test_space, "down"), (context._test_space, "down")), symmetry=symmetry)
    equation = name + r"_{\mu\nu} = 0"
    assert tc.build_tensor_latex_residual(equation, backend, context=context).n_components == packed
    unpacked = tc.build_tensor_latex_residual(
        equation, backend, context=context, pack_symmetries=False, prune_trivial=False,
    )
    assert (unpacked.n_components, unpacked.output_components) == (legacy, legacy)


@pytestmark_cadabra
def test_riemann_symmetry_packs_pairwise():
    tc = _tc()
    context = _space_context(4)
    context.add_tensor("R", ((context._test_space, "down"),) * 4, symmetry="riemann")
    spec = context.tensor_specs["R"]
    entries, representatives = tc._pack_tensor(spec, (4, 4, 4, 4))
    assert len(representatives) == 21
    # R_{abcd} = -R_{bacd} = -R_{abdc} = R_{cdab}; R_{aacd} = 0
    flat = lambda *ix: ((ix[0] * 4 + ix[1]) * 4 + ix[2]) * 4 + ix[3]
    assert entries[flat(0, 1, 2, 3)][0] == entries[flat(2, 3, 0, 1)][0]
    assert entries[flat(0, 1, 2, 3)] == (entries[flat(1, 0, 2, 3)][0], -entries[flat(1, 0, 2, 3)][1])
    assert entries[flat(0, 0, 2, 3)] == (None, 0)


@pytestmark_cadabra
def test_closed_two_form_residual_uses_packed_channels_and_signs(backend):
    import jax.numpy as jnp

    tc = _tc()
    context = _space_context()
    context.add_tensor("F", ((context._test_space, "down"), (context._test_space, "down")), symmetry="antisymmetric")
    bianchi = (
        r"\partial_{\mu} F_{\nu\rho} + \partial_{\nu} F_{\rho\mu} + \partial_{\rho} F_{\mu\nu} = 0"
    )
    residual = tc.build_tensor_latex_residual(bianchi, backend, context=context)
    assert residual.n_components == 3
    assert residual.output_components == 1  # 27 raw components collapse to one
    points = jnp.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
    zero = jnp.zeros(2)
    # channels are (F_xy, F_xz, F_yz); F = dA with A = (0, x z, 0)
    closed = lambda p: jnp.stack([p[..., 2], zero, -p[..., 0]], axis=-1)
    not_closed = lambda p: jnp.stack([p[..., 2] ** 2, zero, zero], axis=-1)
    np.testing.assert_allclose(np.asarray(residual(closed, points)), 0.0, atol=1e-6)
    assert np.abs(np.asarray(residual(not_closed, points))).max() > 0.5


@pytestmark_cadabra
def test_trivial_and_duplicate_components_are_pruned(backend):
    tc = _tc()
    context = _space_context(2)
    context.add_tensor("G", ((context._test_space, "down"), (context._test_space, "down")), symmetry="antisymmetric")
    pruned = tc.build_tensor_latex_residual(r"G_{\mu\nu} = 0", backend, context=context)
    full = tc.build_tensor_latex_residual(
        r"G_{\mu\nu} = 0", backend, context=context, prune_trivial=False, pack_symmetries=False,
    )
    assert pruned.output_components == 1 and pruned.pruned_components == 3
    assert full.output_components == 4


@pytestmark_cadabra
def test_all_zero_system_is_reported(backend):
    tc = _tc()
    context = _space_context(2)
    context.add_tensor("H", ((context._test_space, "down"), (context._test_space, "down")), symmetry="antisymmetric")
    with pytest.raises(ValueError, match="identically zero"):
        tc.build_tensor_latex_residual(r"H_{\mu\nu} + H_{\nu\mu} = 0", backend, context=context)


@pytestmark_cadabra
@pytest.mark.parametrize(
    "equation, order, nonlinear",
    [
        (r"\partial_{x} u = 0", 1, False),
        (r"\partial_{x}\partial_{y} u + u = 0", 2, False),
        (r"u \partial_{x} u = 0", 1, True),
        (r"\partial_{x} u \partial_{y} u = 0", 1, True),
    ],
)
def test_order_and_nonlinearity_are_derived(backend, equation, order, nonlinear):
    tc = _tc()
    context = _space_context()
    context.add_tensor("u", ())
    residual = tc.build_tensor_latex_residual(equation, backend, context=context)
    assert (residual.order, residual.nonlinear) == (order, nonlinear)


@pytestmark_cadabra
def test_order_ignores_derivatives_declared_by_other_equations(backend):
    tc = _tc()
    context = _space_context()
    context.add_tensor("u", ())
    tc.build_tensor_latex_residual(r"\partial_{x}\partial_{y}\partial_{z} u = 0", backend, context=context)
    linear = tc.build_tensor_latex_residual(r"\partial_{x} u = 0", backend, context=context)
    assert linear.order == 1


@pytestmark_cadabra
def test_registered_meta_is_derived_from_the_compiled_residual():
    from physai.core import pde_residual

    tc = _tc()
    context = _space_context()
    context.add_tensor("K", ((context._test_space, "down"), (context._test_space, "down")), symmetry="antisymmetric")
    name = "gap_fix_linear_two_form"
    try:
        tc.register_tensor_latex_pde(
            name,
            r"\partial_{\mu} K_{\nu\rho} + \partial_{\nu} K_{\rho\mu} + \partial_{\rho} K_{\mu\nu} = 0",
            context=context,
        )
        meta = ao._PDE_META.get(name)
        assert meta is not None
        assert (meta.order, meta.nonlinear, meta.n_components) == (1, False, 3)
    finally:
        pde_residual.unregister_pde(name)


_METRIC_SCRIPT = """
import numpy as np
import jax.numpy as jnp
from physai.backends.jax_backend import JAXBackend
from physai.core import tensor_calculus as tc

context = tc.CadabraTensorContext(raise_lower_indices=True)
context.add_index_space("polar", 2, coordinates=("r", "th"), metric_components=METRIC)
context.add_tensor("Ap", (("polar", "down"),))
context.add_tensor("Bp", (("polar", "up"),))
backend = JAXBackend()
points = jnp.array([[2.0, 0.7]])
ones = lambda p: jnp.stack([jnp.ones(p.shape[:-1])] * 4, axis=-1)  # A_r, A_th, B^r, B^th
lowered = tc.build_tensor_latex_residual(r"Ap_{\\sigma} = Bp_{\\sigma}", backend, context=context)
np.testing.assert_allclose(np.asarray(lowered(ones, points)), [[0.0, 1.0 - 4.0]], atol=1e-5)
raised = tc.build_tensor_latex_residual(r"Bp^{\\sigma} = Ap^{\\sigma}", backend, context=context)
np.testing.assert_allclose(np.asarray(raised(ones, points)), [[0.0, 1.0 - 0.25]], atol=1e-5)
print("OK")
"""


@pytestmark_cadabra
@pytest.mark.parametrize(
    "metric",
    ['[["1", "0"], ["0", "r^2"]]', '[[1, 0], [0, lambda r, th: r ** 2]]'],
    ids=["string", "callable"],
)
def test_coordinate_dependent_metric_and_inverse(metric):
    # Runs in a fresh interpreter only so the metric script owns its own state.
    # Cross-space label reuse in one process is covered by
    # ``test_index_label_is_not_bound_to_the_first_space_that_used_it``.
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "-c", _METRIC_SCRIPT.replace("METRIC", metric)],
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0 and "OK" in result.stdout, result.stderr[-1500:]


@pytestmark_cadabra
def test_variance_mismatch_stays_strict_unless_enabled():
    tc = _tc()
    strict = tc.CadabraTensorContext()
    strict.add_index_space("flat", 2, coordinates=("x", "y"), metric_components=[[1, 0], [0, 1]])
    strict.add_tensor("Av", (("flat", "down"),))
    with pytest.raises(ValueError, match="wrong number or variance"):
        tc.parse_tensor_latex_equations(r"Av^{\mu} = 0", strict)
    relaxed = tc.CadabraTensorContext(raise_lower_indices=True)
    relaxed.add_index_space("flat", 2, coordinates=("x", "y"), metric_components=[[1, 0], [0, 1]])
    relaxed.add_tensor("Av", (("flat", "down"),))
    assert tc.parse_tensor_latex_equations(r"Av^{\mu} = 0", relaxed)
    with pytest.raises(ValueError, match="Cannot resolve derivative index"):
        tc.parse_tensor_latex_equations(r"\partial_{\mu} Av^{\mu} = 0", relaxed)


@pytestmark_cadabra
def test_point_columns_reorder_coordinates_for_time_last_solvers(backend):
    import jax.numpy as jnp

    tc = _tc()
    context = tc.CadabraTensorContext()
    context.add_index_space("st", 2, coordinates=("t", "x"))
    context.add_tensor("u", ())
    equation = r"\partial_{t} u + \partial_{x} u = 0"
    declared = tc.build_tensor_latex_residual(equation, backend, context=context)
    time_last = tc.build_tensor_latex_residual(equation, backend, context=context, time_coordinate="t")
    assert time_last.point_columns == ("x", "t")
    point = jnp.array([[1.0, 1.0]])
    # u = 2 t + 5 x in each convention
    np.testing.assert_allclose(float(declared(lambda p: 2 * p[..., 0] + 5 * p[..., 1], point)[0]), 7.0, atol=1e-5)
    np.testing.assert_allclose(float(time_last(lambda p: 5 * p[..., 0] + 2 * p[..., 1], point)[0]), 7.0, atol=1e-5)
    with pytest.raises(ValueError, match="permutation"):
        tc.build_tensor_latex_residual(equation, backend, context=context, point_columns=("t", "y"))


@pytestmark_cadabra
@pytest.mark.parametrize("cyclic, channels", [(False, 21), (True, 20)])
def test_cyclic_elimination_changes_riemann_channel_count(backend, cyclic, channels):
    tc = _tc()
    context = _space_context(4)
    context.add_tensor("Rm", ((context._test_space, "down"),) * 4, symmetry="riemann")
    residual = tc.build_tensor_latex_residual(
        r"Rm_{\mu\nu\rho\sigma} = 0", backend, context=context, eliminate_cyclic=cyclic,
    )
    assert residual.n_components == channels


_LEVI_CIVITA_SCRIPT = """
import numpy as np
import jax.numpy as jnp
from physai.backends.jax_backend import JAXBackend
from physai.core import tensor_calculus as tc

context = tc.CadabraTensorContext()
context.add_index_space("polar", 2, metric_name="g", coordinates=("r", "th"),
                        metric_components=[["1", "0"], ["0", "r^2"]])
context.add_tensor("Vp", (("polar", "up"),))
residual = tc.build_tensor_latex_residual(
    r"\\nabla_{\\mu} Vp^{\\mu} = 0", JAXBackend(), context=context, connections="levi-civita",
)
points = jnp.array([[2.0, 0.3], [0.5, 1.0]])
# V = r e_r has divergence (1/r) d_r (r * r) = 2; V = e_th / r has divergence 0
radial = lambda p: jnp.stack([p[..., 0], jnp.zeros_like(p[..., 0])], axis=-1)
azimuthal = lambda p: jnp.stack([jnp.zeros_like(p[..., 0]), 1.0 / p[..., 0] ** 2], axis=-1)
np.testing.assert_allclose(np.asarray(residual(radial, points)).ravel(), 2.0, atol=1e-5)
np.testing.assert_allclose(np.asarray(residual(azimuthal, points)).ravel(), 0.0, atol=1e-5)
print("OK")
"""


@pytestmark_cadabra
def test_levi_civita_covariant_divergence_in_polar_coordinates():
    # Fresh interpreter: the polar chart owns its Cadabra global state.
    result = subprocess.run([sys.executable, "-c", _LEVI_CIVITA_SCRIPT],
                            capture_output=True, text=True, timeout=180)
    assert result.returncode == 0 and "OK" in result.stdout, result.stderr[-1500:]


_GW_SCRIPT = """
import sys
sys.path.insert(0, EXAMPLES)
import numpy as np
import jax.numpy as jnp
from physai.backends.jax_backend import JAXBackend
from physai.core.pde_residual import build_residual
import gravitational_waves_tensor as gw

gw.register()
residual = build_residual("gw_tt", JAXBackend())
assert (residual.order, residual.nonlinear, residual.n_components) == (2, False, 10)

def wave(speed):
    def model(p):
        phase = gw.OMEGA * (p[..., 3] - speed * p[..., 2])
        channels = [jnp.zeros_like(phase)] * 10
        channels[gw.XX], channels[gw.YY] = gw.PLUS * jnp.cos(phase), -gw.PLUS * jnp.cos(phase)
        channels[gw.XY] = gw.CROSS * jnp.sin(phase)
        return jnp.stack(channels, axis=-1)
    return model

points = jnp.array([[0.1, -0.2, 0.3, 0.4], [-0.7, 0.5, -0.6, 0.9]])
# (x, y, z, t) columns: a wave along z at the speed of light solves every equation ...
np.testing.assert_allclose(np.asarray(residual(wave(1.0), points)), 0.0, atol=1e-3)
# ... and one at the wrong speed violates the wave equation
assert np.abs(np.asarray(residual(wave(2.0), points))).max() > 1.0
# the numpy reference used for the supervised slices matches the model above
reference = gw.exact(np.asarray(points, dtype=np.float64))
np.testing.assert_allclose(reference, np.asarray(wave(1.0)(points)), atol=1e-6)
print("OK")
"""


@pytestmark_cadabra
def test_gravitational_wave_example_registers_a_consistent_plane_wave():
    pytest.importorskip("torch")  # the example imports the shared training helpers
    # Fresh interpreter: the 4-D "st" space and its index labels would otherwise clash with the
    # 2-D "st" space other tests in this module declare in Cadabra's process-global state.
    examples = str(Path(__file__).resolve().parents[1] / "examples")
    result = subprocess.run([sys.executable, "-c", _GW_SCRIPT.replace("EXAMPLES", repr(examples))],
                            capture_output=True, text=True, timeout=300)
    assert result.returncode == 0 and "OK" in result.stdout, result.stderr[-1500:]