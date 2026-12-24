"""Wiring of ``physresearch.utils`` / ``physresearch.core.losses`` into the trainer stack, and the
shape of the flat ``physresearch`` namespace. (Added without being run in the authoring sandbox.)"""
from __future__ import annotations

import types

import pytest

import physresearch
from physresearch import utils
from physresearch.core import auto_optimizer as ao
from physresearch.core import losses


class TestNamespace:
    def test_subpackages_are_namespaces_not_flat(self):
        for name in ("core", "domains", "units", "verification", "integro"):
            assert isinstance(getattr(physresearch, name), types.ModuleType)
        # names that used to leak into the flat API through star imports
        for leaked in ("Quantity", "PoissonResidual", "curl", "mse_loss", "solve_ide"):
            assert not hasattr(physresearch, leaked), leaked

    def test_essentials_stay_flat(self):
        for name in ("AutoOptimizer", "ProblemSpec", "DomainSpec", "Trainer", "PDEResidual",
                     "register_pde", "build_residual", "build_pinn", "autosolve", "simulate",
                     "TrainableCoefficient", "register_latex_pde", "box", "set_global_seed"):
            assert hasattr(physresearch, name), name

    def test_simulate_is_the_main_simulator(self):
        assert physresearch.simulate is physresearch.simulator.simulate

    def test_full_residual_set_lives_in_core(self):
        assert physresearch.core.PoissonResidual is not None
        assert physresearch.core.register_tensor_latex_pde is physresearch.register_tensor_latex_pde


class TestSharedDefinitions:
    def test_causal_weights_defined_once(self):
        assert losses.causal_exponential_weights is utils.causal_exponential_weights


class TestToolOptionValidation:
    ok = dict(data_loss_norm="mse", operator_loss="mse", gradient_combination="sum",
              causal_chunks=0, causal_tol=1.0, adaptive_sampling="rar")

    def test_defaults_accepted(self):
        ao._check_training_tools("X", **self.ok)

    @pytest.mark.parametrize("field,value", [
        ("data_loss_norm", "l3"), ("operator_loss", "nope"), ("gradient_combination", "mean"),
        ("adaptive_sampling", "random"), ("causal_chunks", -1), ("causal_chunks", True),
        ("causal_tol", 0.0),
    ])
    def test_bad_values_rejected(self, field, value):
        with pytest.raises(ValueError):
            ao._check_training_tools("X", **{**self.ok, field: value})

    @pytest.mark.parametrize("method", utils.GRADIENT_COMBINATIONS)
    def test_every_utils_method_is_accepted(self, method):
        ao._check_training_tools("X", **{**self.ok, "gradient_combination": method})

    @pytest.mark.parametrize("name", utils.ADAPTIVE_STRATEGIES)
    def test_every_adaptive_strategy_is_accepted(self, name):
        ao._check_training_tools("X", **{**self.ok, "adaptive_sampling": name})