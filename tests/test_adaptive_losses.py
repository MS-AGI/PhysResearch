"""
tests/test_adaptive_losses.py

Adaptive loss balancing wiring: ProblemSpec.loss_strategy -> AutoOptimizer
-> TrainingConfig -> Trainer -> WeightedLossComposite.

Backend-specific cases skip when their optional framework is unavailable.

Run with: pytest tests/test_adaptive_losses.py -v
"""
from __future__ import annotations

import dataclasses
import importlib
import importlib.util

import numpy as np
import pytest

from physresearch.core.auto_optimizer import AutoOptimizer, DomainSpec, ProblemSpec
from physresearch.core.losses import WeightedLossComposite
from physresearch.core.pde_residual import build_residual
from physresearch.models.pinn import PINN
from physresearch.trainer import Trainer


_BACKENDS = (
    ("torch", "torch_backend", "TorchBackend"),
    ("jax", "jax_backend", "JAXBackend"),
    ("tensorflow", "tensorflow_backend", "TensorFlowBackend"),
    ("paddle", "paddle_backend", "PaddleBackend"),
)


def _backend(name):
    module_name, class_name = next(
        (module, cls) for backend_name, module, cls in _BACKENDS
        if backend_name == name
    )
    if importlib.util.find_spec(name) is None:
        pytest.skip(f"{name} framework is not installed")
    module = importlib.import_module(f"physresearch.backends.{module_name}")
    return getattr(module, class_name)()


@pytest.fixture(params=_BACKENDS, ids=[item[0] for item in _BACKENDS])
def backend(request):
    return _backend(request.param[0])


def _spec(backend, **kw):
    domain = DomainSpec(spatial_dims=2, bounds=[(0.0, 1.0), (0.0, 1.0)])
    base = dict(
        pde_name="poisson",
        domain=domain,
        model_arch="pinn",
        backend_name=backend.name,
        n_collocation=32,
        n_bc_points=16,
        max_epochs=3,
        use_lbfgs_phase=False,
        target_loss=-1.0,
    )
    base.update(kw)
    return ProblemSpec(**base)


def _trainer(backend, **kw):
    config = AutoOptimizer(backend, verbose=False, hardware="auto").analyse(_spec(backend, **kw))
    model = PINN(
        backend,
        layer_sizes=config.model.layer_sizes,
        activation=config.model.activation,
    )
    rng = np.random.default_rng(0)
    coll = backend.tensor(rng.uniform(0, 1, (32, 2)).astype(np.float32))
    bc_pts = backend.tensor(rng.uniform(0, 1, (16, 2)).astype(np.float32))
    bc_val = backend.tensor(np.zeros((16, 1), dtype=np.float32))
    return Trainer(
        backend,
        config,
        model,
        build_residual("poisson", backend),
        collocation_points=coll,
        bc_points=bc_pts,
        bc_values=bc_val,
        callbacks=[],
        log_every=10_000,
    )


class TestAutoOptimizerSelection:
    def test_auto_picks_grad_norm_for_pinn(self, backend):
        training = AutoOptimizer(backend, verbose=False, hardware="auto").analyse(_spec(backend)).training
        assert training.loss_strategy == "grad_norm"
        assert training.grad_norm_target == "pde"
        assert training.grad_norm_ema == pytest.approx(0.9)
        assert training.loss_reweight_every == 10

    def test_reweight_cadence_scales_and_caps(self, backend):
        training = AutoOptimizer(backend, verbose=False, hardware="auto").analyse(
            _spec(backend, max_epochs=200_000)
        ).training
        assert training.loss_reweight_every == 1000

    def test_explicit_fixed_is_honoured(self, backend):
        training = AutoOptimizer(backend, verbose=False, hardware="auto").analyse(
            _spec(backend, loss_strategy="fixed")
        ).training
        assert training.loss_strategy == "fixed"
        assert training.grad_norm_ema == 0.0

    def test_non_pinn_arch_stays_fixed(self, backend):
        training = AutoOptimizer(backend, verbose=False, hardware="auto").analyse(
            _spec(backend, model_arch="fno")
        ).training
        assert training.loss_strategy == "fixed"

    def test_hand_built_training_config_defaults_to_fixed(self, backend):
        training = AutoOptimizer(backend, verbose=False, hardware="auto").analyse(_spec(backend)).training
        fields = {field.name: field for field in dataclasses.fields(type(training))}
        for name in (
            "loss_strategy",
            "loss_reweight_every",
            "grad_norm_target",
            "grad_norm_ema",
        ):
            assert fields[name].default is not dataclasses.MISSING
        assert fields["loss_strategy"].default == "fixed"

    def test_invalid_strategy_rejected(self, backend):
        with pytest.raises(ValueError, match="loss_strategy"):
            _spec(backend, loss_strategy="bogus")

    def test_value_based_strategies_are_downgraded_on_jax(self):
        jax_backend = _backend("jax")
        with pytest.warns(UserWarning, match="traced"):
            training = AutoOptimizer(jax_backend, verbose=False, hardware="auto").analyse(
                _spec(jax_backend, loss_strategy="relobralo")
            ).training
        assert training.loss_strategy == "fixed"


class TestTrainerAdaptiveWeights:
    def test_grad_norm_adapts_weights_and_stays_finite(self, backend):
        trainer = _trainer(backend)
        static_bc = trainer.config.training.loss_weights["bc"]

        history = trainer.train()

        assert all(np.isfinite(value) for value in history.total_loss)
        weights = {term.name: term.weight for term in trainer._composite._terms}
        assert weights["pde"] == pytest.approx(1.0, rel=1e-3)
        assert weights["bc"] != pytest.approx(static_bc)
        assert np.isfinite(weights["bc"]) and weights["bc"] > 0

    def test_fixed_strategy_keeps_static_weights(self, backend):
        trainer = _trainer(backend, loss_strategy="fixed")
        static = dict(trainer.config.training.loss_weights)

        trainer.train()

        weights = {term.name: term.weight for term in trainer._composite._terms}
        assert weights["bc"] == pytest.approx(static["bc"])
        assert weights["pde"] == pytest.approx(static["pde"])

    def test_lbfgs_phase_freezes_then_restores_strategy(self, backend):
        trainer = _trainer(backend, use_lbfgs_phase=True, max_epochs=3)
        trainer.config = dataclasses.replace(
            trainer.config,
            training=dataclasses.replace(trainer.config.training, lbfgs_max_iter=2),
        )
        seen = {}
        original = trainer._lbfgs_phase_dispatch

        def spy():
            seen["during"] = (trainer._loss_strategy, trainer._composite.strategy)
            return original()

        trainer._lbfgs_phase_dispatch = spy
        trainer.train()

        assert seen["during"] == ("fixed", "fixed")
        assert trainer._loss_strategy == "grad_norm"
        assert trainer._composite.strategy == (
            "fixed" if backend.name == "jax" else "grad_norm"
        )
        assert trainer._jax_grad_norm is (backend.name == "jax")


class TestCompositeGradNormImprovements:
    def test_missing_target_falls_back_to_first_measured_term(self, backend):
        composite = WeightedLossComposite(
            backend, strategy="grad_norm", grad_norm_target="pde",
        )
        for name in ("a", "b"):
            composite.add(
                name,
                lambda: backend.tensor(np.array(1.0, dtype=np.float32)),
            )

        composite._grad_norm_reweight({"a": 2.0, "b": 4.0})

        weights = {term.name: term.weight for term in composite._terms}
        assert weights["a"] == pytest.approx(1.0, rel=1e-6)
        assert weights["b"] == pytest.approx(0.5, rel=1e-6)

    def test_ema_first_update_full_then_smoothed(self, backend):
        composite = WeightedLossComposite(
            backend,
            strategy="grad_norm",
            grad_norm_target="a",
            grad_norm_ema=0.9,
        )
        for name in ("a", "b"):
            composite.add(
                name,
                lambda: backend.tensor(np.array(1.0, dtype=np.float32)),
                weight=100.0,
            )

        composite._grad_norm_reweight({"a": 1.0, "b": 4.0})
        assert composite._terms[1].weight == pytest.approx(0.25, rel=1e-6)
        composite._grad_norm_reweight({"a": 1.0, "b": 1.0})
        assert composite._terms[1].weight == pytest.approx(
            0.9 * 0.25 + 0.1 * 1.0, rel=1e-6,
        )

    def test_unmeasured_terms_keep_their_weight(self, backend):
        composite = WeightedLossComposite(
            backend, strategy="grad_norm", grad_norm_target="a",
        )
        composite.add(
            "a", lambda: backend.tensor(np.array(1.0, dtype=np.float32)),
        )
        composite.add(
            "b",
            lambda: backend.tensor(np.array(1.0, dtype=np.float32)),
            weight=7.0,
        )

        composite._grad_norm_reweight({"a": 1.0})

        assert composite._terms[1].weight == pytest.approx(7.0)

    def test_invalid_ema_rejected(self, backend):
        with pytest.raises(ValueError):
            WeightedLossComposite(
                backend, strategy="grad_norm", grad_norm_ema=1.0,
            )
