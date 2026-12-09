"""
tests/test_inverse.py

Inverse-problem unit tests for coefficient transforms, residual binding, and
validation of scalar and spatially varying unknowns.

Every backend-specific test is parametrised over torch / jax / tensorflow /
paddle; a backend whose framework is not installed is *skipped* (not failed),
so a partial environment still runs everything it can. physai.trainer imports
torch at module scope, so torch must be installed for this file to import.

Training integration tests for inverse problems live in
``tests/test_pde_everything.py`` so this module stays quick to run.

Run with: pytest tests/test_inverse.py -v
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from physai.backends import get_backend
from physai.core.auto_optimizer import AutoOptimizer, DomainSpec, ProblemSpec
from physai.core.inverse import (
    CoefficientSet,
    InverseResidual,
    TrainableCoefficient,
    TrainableField,
)
from physai.core.pde_residual import HeatResidual
from physai.core.latex_pde import build_latex_residual
from physai.models.pinn import PINN
from physai.trainer import Trainer

BACKENDS = ["torch", "jax", "tensorflow", "paddle"]
_REQUIRES = {
    "torch": ["torch"],
    "jax": ["jax", "flax", "optax"],
    "tensorflow": ["tensorflow"],
    "paddle": ["paddle"],
}
ALPHA_TRUE = 0.3
ALPHA_START = 0.05


@pytest.fixture(params=BACKENDS)
def backend(request):
    for module in _REQUIRES[request.param]:
        pytest.importorskip(module)
    return get_backend(request.param)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _exact(x, t, alpha=ALPHA_TRUE):
    return np.exp(-alpha * math.pi ** 2 * t) * np.sin(math.pi * x)


def _heat_trainer(backend, *, coefficients, max_epochs=5, n_data=64, n_coll=96,
                  lbfgs=False, residual=None, grad_clip=None, loss_strategy="fixed"):
    domain = DomainSpec(spatial_dims=1, bounds=[(0.0, 1.0)], time_domain=(0.0, 1.0))
    spec = ProblemSpec(
        pde_name="heat", domain=domain, model_arch="pinn", backend_name=backend.name,
        n_collocation=n_coll, n_bc_points=16, max_epochs=max_epochs,
        use_lbfgs_phase=lbfgs, target_loss=-1.0, loss_strategy=loss_strategy,
    )
    config = AutoOptimizer(backend, verbose=False, hardware="auto").analyse(spec)
    if grad_clip is not None:
        config = dataclasses.replace(
            config, training=dataclasses.replace(config.training, grad_clip_norm=grad_clip),
        )
    if lbfgs:
        config = dataclasses.replace(
            config, training=dataclasses.replace(config.training, lbfgs_max_iter=3),
        )
    model = PINN(backend, layer_sizes=config.model.layer_sizes, activation=config.model.activation)
    residual = residual or HeatResidual(backend, alpha=ALPHA_START)

    rng = np.random.default_rng(0)
    xt = rng.uniform(0.0, 1.0, size=(n_coll, 2)).astype(np.float32)
    xo = rng.uniform(0.0, 1.0, size=(n_data, 2)).astype(np.float32)
    uo = _exact(xo[:, :1], xo[:, 1:2]).astype(np.float32)
    ic_x = np.stack([np.linspace(0, 1, 16), np.zeros(16)], axis=-1).astype(np.float32)
    ic_u = np.sin(math.pi * ic_x[:, :1]).astype(np.float32)

    return Trainer(
        backend, config, model, residual,
        collocation_points=backend.tensor(xt),
        ic_points=backend.tensor(ic_x), ic_values=backend.tensor(ic_u),
        data_points=backend.tensor(xo), data_values=backend.tensor(uo),
        trainable_coefficients=coefficients,
        callbacks=[], log_every=10_000,
    )


def _analytic_model_fn(backend):
    """u(x, t) = exp(-t) sin(pi x); differentiable with the backend's own ops."""
    def u(points):
        x = points[:, 0:1]
        t = points[:, 1:2]
        return backend.exp(-t) * backend.sin(math.pi * x)
    return u


# ---------------------------------------------------------------------------
# Backend-free unit tests
# ---------------------------------------------------------------------------

class TestTrainableCoefficient:
    def test_identity_roundtrip(self):
        c = TrainableCoefficient("a", -2.5)
        assert c.kind == "identity"
        assert c.to_value_np(c.initial_raw()) == pytest.approx(-2.5)

    def test_positive_roundtrip(self):
        c = TrainableCoefficient("nu", 0.01, positive=True)
        assert c.kind == "log"
        assert c.to_value_np(c.initial_raw()) == pytest.approx(0.01)

    def test_bounded_roundtrip(self):
        c = TrainableCoefficient("k", 0.3, bounds=(0.0, 1.0))
        assert c.kind == "bounded"
        assert c.to_value_np(c.initial_raw()) == pytest.approx(0.3)

    def test_attribute_defaults_to_name(self):
        assert TrainableCoefficient("nu", 1.0).attribute == "nu"
        assert TrainableCoefficient("nu", 1.0, attribute="alpha").attribute == "alpha"

    @pytest.mark.parametrize("kwargs", [
        dict(name="", initial=1.0),
        dict(name="a", initial=float("nan")),
        dict(name="a", initial=True),
        dict(name="a", initial=-1.0, positive=True),
        dict(name="a", initial=0.5, positive=True, bounds=(0.0, 1.0)),
        dict(name="a", initial=2.0, bounds=(0.0, 1.0)),
        dict(name="a", initial=0.5, bounds=(1.0, 0.0)),
    ])
    def test_invalid_arguments_rejected(self, kwargs):
        with pytest.raises((ValueError, TypeError)):
            TrainableCoefficient(**kwargs)


class TestTrainableField:
    def test_valid(self):
        f = TrainableField("k", 1.0, input_dims=(0,), positive=True)
        assert f.is_field and f.input_dims == (0,)

    @pytest.mark.parametrize("kwargs", [
        dict(input_dims=()),
        dict(input_dims=(0, 0)),
        dict(input_dims=(-1,)),
        dict(input_dims=(0,), hidden=()),
        dict(input_dims=(0,), hidden=(0,)),
        dict(input_dims=(0,), positive=True, initial=-1.0),
    ])
    def test_invalid_arguments_rejected(self, kwargs):
        kwargs.setdefault("initial", 1.0)
        with pytest.raises((ValueError, TypeError)):
            TrainableField("k", **kwargs)


def test_inverse_api_is_exported():
    from physai import CoefficientSet as TopLevelCoefficientSet
    from physai import InverseResidual as TopLevelInverseResidual
    from physai import TrainableCoefficient as TopLevelTrainableCoefficient
    from physai import TrainableField as TopLevelTrainableField
    from physai.core import CoefficientSet as CoreCoefficientSet
    from physai.core import InverseResidual as CoreInverseResidual
    from physai.core import TrainableCoefficient as CoreTrainableCoefficient
    from physai.core import TrainableField as CoreTrainableField

    assert TopLevelCoefficientSet is CoreCoefficientSet is CoefficientSet
    assert TopLevelInverseResidual is CoreInverseResidual is InverseResidual
    assert TopLevelTrainableCoefficient is CoreTrainableCoefficient is TrainableCoefficient
    assert TopLevelTrainableField is CoreTrainableField is TrainableField


# ---------------------------------------------------------------------------
# CoefficientSet / InverseResidual
# ---------------------------------------------------------------------------

class TestCoefficientSet:
    def test_rejects_empty_duplicates_and_wrong_types(self, backend):
        with pytest.raises(ValueError):
            CoefficientSet(backend, [])
        with pytest.raises(ValueError):
            CoefficientSet(backend, [TrainableCoefficient("a", 1.0), TrainableCoefficient("a", 2.0)])
        with pytest.raises(TypeError):
            CoefficientSet(backend, [object()])

    def test_initial_values(self, backend):
        cs = CoefficientSet(backend, [
            TrainableCoefficient("a", 0.7, positive=True),
            TrainableCoefficient("b", -1.5),
            TrainableCoefficient("c", 0.4, bounds=(0.0, 1.0)),
        ])
        if backend.name == "jax":
            cs.jax_init()
        vals = cs.floats()
        assert vals["a"] == pytest.approx(0.7, rel=1e-5)
        assert vals["b"] == pytest.approx(-1.5, rel=1e-5)
        assert vals["c"] == pytest.approx(0.4, rel=1e-5)

    def test_raw_parameters_for_eager_backends_only(self, backend):
        cs = CoefficientSet(backend, [TrainableCoefficient("a", 1.0), TrainableCoefficient("b", 2.0)])
        if backend.name == "jax":
            assert cs.raw_parameters() == []
        else:
            assert len(cs.raw_parameters()) == 2

    def test_state_roundtrip(self, backend):
        cs = CoefficientSet(backend, [TrainableCoefficient("a", 0.7, positive=True)])
        if backend.name == "jax":
            cs.jax_init()
        state = cs.state_arrays()
        assert "coef::a" in state
        changed = {"coef::a": np.asarray([math.log(2.0)], dtype=np.float32)}
        cs.load_state(changed)
        assert cs.floats()["a"] == pytest.approx(2.0, rel=1e-5)


class TestInverseResidual:
    def test_unknown_attribute_rejected(self, backend):
        cs = CoefficientSet(backend, [TrainableCoefficient("nope", 1.0)])
        with pytest.raises(ValueError, match="no attribute"):
            InverseResidual(HeatResidual(backend, alpha=0.1), cs)

    def test_substitutes_value_and_restores_attribute(self, backend):
        cs = CoefficientSet(backend, [TrainableCoefficient("alpha", 0.5)])
        if backend.name == "jax":
            cs.jax_init()
        inner = HeatResidual(backend, alpha=0.1)
        wrapped = InverseResidual(inner, cs)
        pts = backend.tensor(np.random.default_rng(1).uniform(0.1, 0.9, (8, 2)).astype(np.float32))
        model_fn = _analytic_model_fn(backend)

        got = np.asarray(backend.to_numpy(wrapped(model_fn, pts)))
        want = np.asarray(backend.to_numpy(HeatResidual(backend, alpha=0.5)(model_fn, pts)))
        np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-5)
        assert inner.alpha == 0.1  # original restored after evaluation

    def test_substitutes_latex_parameter_and_restores_mapping(self, backend):
        cs = CoefficientSet(backend, [TrainableCoefficient("alpha", 0.5)])
        if backend.name == "jax":
            cs.jax_init()
        inner = build_latex_residual(
            "u = alpha", backend, fields=("u",), coordinates=("x",),
            parameters={"alpha": 0.1},
        )
        wrapped = InverseResidual(inner, cs)
        points = backend.tensor(np.zeros((4, 1), dtype=np.float32))
        model_fn = lambda p: backend.tensor(np.ones((p.shape[0], 1), dtype=np.float32))

        got = np.asarray(backend.to_numpy(wrapped(model_fn, points)))
        np.testing.assert_allclose(got, 0.5, rtol=1e-5, atol=1e-6)
        assert inner.parameters["alpha"] == 0.1

    def test_forwards_unknown_attributes(self, backend):
        cs = CoefficientSet(backend, [TrainableCoefficient("alpha", 0.5)])
        wrapped = InverseResidual(HeatResidual(backend, alpha=0.1), cs)
        assert callable(wrapped.source_fn)

    def test_sensitivity_flags_ignored_coefficient(self, backend):
        class Frozen(HeatResidual):
            def __init__(self, b):
                super().__init__(b, alpha=0.1)
                self._const = 0.1  # precomputed constant; `alpha` is never read

            def __call__(self, model_fn, points):
                return super().__call__(model_fn, points) * 0.0 + self._const

        cs = CoefficientSet(backend, [TrainableCoefficient("alpha", 0.5)])
        if backend.name == "jax":
            cs.jax_init()
        wrapped = InverseResidual(Frozen(backend), cs)
        pts = backend.tensor(np.random.default_rng(2).uniform(0.1, 0.9, (8, 2)).astype(np.float32))
        with pytest.warns(UserWarning, match="no effect"):
            dead = wrapped.check_sensitivity(_analytic_model_fn(backend), pts)
        assert dead == ["alpha"]


# ---------------------------------------------------------------------------
# Trainer integration
# ---------------------------------------------------------------------------

class TestTrainerValidation:
    def test_requires_observations(self, backend):
        domain = DomainSpec(spatial_dims=1, bounds=[(0.0, 1.0)], time_domain=(0.0, 1.0))
        spec = ProblemSpec(pde_name="heat", domain=domain, model_arch="pinn",
                           backend_name=backend.name, n_collocation=16, n_bc_points=8,
                           max_epochs=2, use_lbfgs_phase=False, target_loss=-1.0)
        config = AutoOptimizer(backend, verbose=False, hardware="auto").analyse(spec)
        model = PINN(backend, layer_sizes=config.model.layer_sizes, activation=config.model.activation)
        coll = backend.tensor(np.random.default_rng(0).uniform(0, 1, (16, 2)).astype(np.float32))
        with pytest.raises(ValueError, match="observations"):
            Trainer(backend, config, model, HeatResidual(backend, alpha=0.1),
                    collocation_points=coll,
                    trainable_coefficients=[TrainableCoefficient("alpha", 0.1)])

    def test_hnn_and_lnn_not_applicable(self):
        pytest.importorskip("torch", reason="PyTorch-specific architecture check")
        backend = get_backend("torch")
        domain = DomainSpec(spatial_dims=1, bounds=[(0.0, 1.0)])
        for arch in ("hnn", "lnn"):
            spec = ProblemSpec(pde_name="hamiltonian" if arch == "hnn" else "lagrangian",
                               domain=domain, model_arch=arch, backend_name="torch",
                               max_epochs=1, use_lbfgs_phase=False)
            try:
                config = AutoOptimizer(backend, verbose=False, hardware="auto").analyse(spec)
            except Exception:  # config construction for supervised archs is out of scope here
                pytest.skip(f"could not build a {arch} config in this environment")
            with pytest.raises(NotImplementedError):
                Trainer(backend, config, model=object(), trainable_coefficients=[TrainableCoefficient("a", 1.0)])

    def test_deep_ritz_arch_redirects(self):
        pytest.importorskip("torch", reason="PyTorch-specific architecture check")
        backend = get_backend("torch")
        domain = DomainSpec(spatial_dims=2, bounds=[(0.0, 1.0), (0.0, 1.0)])
        spec = ProblemSpec(pde_name="poisson", domain=domain, model_arch="deep_ritz",
                           backend_name="torch", max_epochs=1, use_lbfgs_phase=False)
        try:
            config = AutoOptimizer(backend, verbose=False, hardware="auto").analyse(spec)
        except Exception:
            pytest.skip("could not build a deep_ritz config in this environment")
        with pytest.raises(ValueError, match="DeepRitzTrainer"):
            Trainer(backend, config, model=object(), trainable_coefficients=[TrainableCoefficient("a", 1.0)])


class TestFieldInverse:
    def test_field_starts_near_initial_value(self, backend):
        field = TrainableField("alpha", 0.2, input_dims=(0,), hidden=(8,), positive=True)
        tr = _heat_trainer(backend, coefficients=[field], max_epochs=1)
        if backend.name == "jax":
            tr.init_jax(tr._coll)
        xs = np.linspace(0.0, 1.0, 9, dtype=np.float32).reshape(-1, 1)
        vals = tr.field_values("alpha", np.concatenate([xs, np.zeros_like(xs)], axis=-1))
        assert np.all(np.abs(vals - 0.2) < 0.2)

    def test_field_shape_matches_residual_output(self, backend):
        """A field must broadcast element-wise (never to [N, N]) against the residual."""
        cs = CoefficientSet(backend, [TrainableField("alpha", 0.4, input_dims=(0,), hidden=(4,), positive=True)])
        if backend.name == "jax":
            cs.jax_init()
        wrapped = InverseResidual(HeatResidual(backend, alpha=0.1), cs)
        pts = backend.tensor(np.random.default_rng(3).uniform(0.1, 0.9, (7, 2)).astype(np.float32))
        out = wrapped(_analytic_model_fn(backend), pts)
        assert tuple(out.shape)[0] == 7
        assert int(np.prod(tuple(out.shape))) == 7


class TestMixedCoefficients:
    def test_rejects_scalar_and_field_targeting_same_attribute(self, backend):
        items = [
            TrainableCoefficient("alpha", ALPHA_START, positive=True),
            TrainableField("source_scale", 1.0, input_dims=(0,), hidden=(4,), positive=True,
                           attribute="alpha"),
        ]
        # two unknowns pointing at the same attribute is a user error worth surfacing:
        # the field would shadow the scalar. Construct them on different attributes instead.
        items[1] = TrainableField("alpha_field", 0.2, input_dims=(0,), hidden=(4,), positive=True,
                                  attribute="alpha")
        with pytest.raises((ValueError, TypeError)):
            # same attribute targeted twice must be rejected rather than silently shadowed
            _heat_trainer(backend, coefficients=items, max_epochs=1)


# ---------------------------------------------------------------------------
# Deep Ritz
# ---------------------------------------------------------------------------

class TestDeepRitzInverse:
    def _build(self, backend, *, with_data=True):
        from physai.models.deep_ritz import DeepRitzTrainer, build_deep_ritz, poisson_energy_density

        model = build_deep_ritz(backend, spatial_dim=1, hidden_sizes=(8, 8))
        rng = np.random.default_rng(0)
        x = rng.uniform(0.0, 1.0, (64, 1)).astype(np.float32)
        xo = rng.uniform(0.0, 1.0, (32, 1)).astype(np.float32)
        # -k u'' = pi^2 sin(pi x) * k_true with k_true = 2  ->  u = sin(pi x)
        uo = np.sin(math.pi * xo).astype(np.float32)
        src = lambda pts: 2.0 * math.pi ** 2 * backend.sin(math.pi * pts[:, 0:1])
        kwargs = dict(data_points=xo, data_values=uo) if with_data else {}
        return DeepRitzTrainer(
            model, poisson_energy_density(backend, source=src, conductivity="k"), x,
            trainable_coefficients=[TrainableCoefficient("k", 1.0, positive=True)],
            lr=1e-2, log_every=0, **kwargs,
        )

    def test_requires_data(self, backend):
        with pytest.raises(ValueError, match="observations"):
            self._build(backend, with_data=False)
