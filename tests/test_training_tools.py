"""Unit tests for the training tools in physresearch.utils (pure NumPy / backend primitives)."""
from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from physresearch import utils as tt


class TestGradientCombination:
    def test_config_direction_is_conflict_free(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            g = rng.normal(size=(3, 8))
            d = tt.config_direction(g)
            assert np.all(g @ d > 0)

    def test_config_single_term_returns_that_gradient(self):
        g = np.array([[1.0, 2.0, 3.0]])
        np.testing.assert_allclose(tt.config_direction(g), g[0])

    def test_config_zero_gradients(self):
        np.testing.assert_array_equal(tt.config_direction(np.zeros((2, 4))), np.zeros(4))

    def test_config_skips_zero_rows(self):
        g = np.array([[0.0, 0.0], [1.0, 1.0]])
        np.testing.assert_allclose(tt.config_direction(g), [1.0, 1.0])

    def test_config_equals_sum_when_aligned(self):
        g = np.array([[1.0, 0.0], [2.0, 0.0]])
        np.testing.assert_allclose(tt.config_direction(g), [3.0, 0.0], atol=1e-9)

    def test_pcgrad_removes_conflict(self):
        g = np.array([[1.0, 0.0], [-1.0, 1.0]])
        d = tt.pcgrad_combine(g, np.random.default_rng(1))
        assert d @ g[0] >= -1e-9 and d @ g[1] >= -1e-9

    def test_pcgrad_equals_sum_without_conflict(self):
        g = np.array([[1.0, 1.0], [2.0, 0.5]])
        np.testing.assert_allclose(tt.pcgrad_combine(g), g.sum(axis=0))

    def test_combine_dispatch_and_errors(self):
        g = np.ones((2, 3))
        np.testing.assert_allclose(tt.combine_gradients(g, "sum"), [2, 2, 2])
        with pytest.raises(ValueError):
            tt.combine_gradients(g, "nope")
        with pytest.raises(ValueError):
            tt.config_direction(np.ones(3))


class TestCausalWeights:
    def test_first_chunk_weight_is_one_and_monotone(self):
        t = np.linspace(0, 1, 64)
        loss = np.full(64, 0.1)
        w_pt, w_chunk = tt.causal_point_weights(t, loss, n_chunks=8, eps=1.0)
        assert w_chunk[0] == 1.0
        assert np.all(np.diff(w_chunk) <= 0)
        assert w_pt.shape == t.shape

    def test_zero_loss_gives_unit_weights(self):
        t = np.random.default_rng(0).uniform(size=50)
        w_pt, _ = tt.causal_point_weights(t, np.zeros(50), n_chunks=5)
        np.testing.assert_allclose(w_pt, 1.0)

    def test_early_points_weighted_at_least_late_points(self):
        t = np.random.default_rng(1).uniform(size=100)
        w_pt, _ = tt.causal_point_weights(t, np.ones(100), n_chunks=10, eps=0.5)
        assert w_pt[np.argmin(t)] >= w_pt[np.argmax(t)]

    def test_more_chunks_than_points_is_clamped(self):
        w_pt, w_chunk = tt.causal_point_weights(np.arange(3.0), np.ones(3), n_chunks=50)
        assert len(w_chunk) == 3

    def test_length_mismatch_rejected(self):
        with pytest.raises(ValueError):
            tt.causal_point_weights(np.zeros(3), np.zeros(4))


@pytest.fixture
def np_backend():
    class _B:  # minimal numpy shim exposing the primitives the losses use
        reshape = staticmethod(np.reshape)
        sum = staticmethod(lambda x, axis=None: np.sum(x, axis=axis))
        mean = staticmethod(lambda x, axis=None: np.mean(x, axis=axis))
        sqrt = staticmethod(np.sqrt)
        square = staticmethod(np.square)
    return _B()


class TestOperatorLosses:
    def test_rel_l2_known_value(self, np_backend):
        target = np.ones((2, 1, 4))
        pred = target * 1.1
        assert tt.relative_l2_loss(np_backend, pred, target) == pytest.approx(0.1, rel=1e-6)

    def test_rel_l2_zero_for_exact(self, np_backend):
        x = np.random.default_rng(0).normal(size=(3, 1, 8))
        assert tt.relative_l2_loss(np_backend, x, x) == pytest.approx(0.0, abs=1e-5)

    def test_rel_h1_penalises_oscillation_more_than_rel_l2(self, np_backend):
        n = 64
        xs = np.linspace(0, 1, n)
        target = np.sin(2 * np.pi * xs)[None, None, :]
        noise = 0.01 * np.sin(2 * np.pi * 20 * xs)[None, None, :]
        l2 = tt.relative_l2_loss(np_backend, target + noise, target)
        h1 = tt.relative_h1_loss(np_backend, target + noise, target)
        assert h1 > l2

    def test_rel_h1_zero_for_exact(self, np_backend):
        x = np.random.default_rng(0).normal(size=(2, 2, 8, 8))
        assert tt.relative_h1_loss(np_backend, x, x) == pytest.approx(0.0, abs=1e-4)

    def test_grid_loss_dispatch(self, np_backend):
        a, b2 = np.ones((2, 1, 4)), np.zeros((2, 1, 4)) + 0.5
        assert tt.grid_loss(np_backend, "mse", a, b2) == pytest.approx(0.25)
        assert tt.grid_loss(np_backend, "rel_l2", b2, a) == pytest.approx(0.5, rel=1e-5)
        with pytest.raises(ValueError):
            tt.grid_loss(np_backend, "l7", a, b2)


class TestAdaptiveSampling:
    def _pool(self):
        rng = np.random.default_rng(0)
        pool = rng.uniform(size=(400, 2))
        scores = np.where(pool[:, 0] > 0.8, 100.0, 1.0)
        return rng, pool, scores

    def test_rad_probabilities_normalised_and_favour_large_residual(self):
        p = tt.rad_probabilities(np.array([1.0, 1.0, 10.0]), k=2.0)
        assert p.sum() == pytest.approx(1.0) and p[2] > p[0]

    def test_rad_probabilities_degenerate_inputs_are_uniform(self):
        p = tt.rad_probabilities(np.zeros(4))
        np.testing.assert_allclose(p, 0.25)
        p = tt.rad_probabilities(np.array([np.nan, np.inf, -1.0]))
        assert p.sum() == pytest.approx(1.0)

    def test_rad_keeps_size_and_concentrates_on_high_residual(self):
        rng, pool, scores = self._pool()
        cur = rng.uniform(size=(100, 2))
        out = tt.adaptive_collocation("rad", cur, np.ones(100), pool, scores, n_new=0, k=2.0, rng=rng)
        assert out.shape == cur.shape
        assert (out[:, 0] > 0.8).mean() > (pool[:, 0] > 0.8).mean()

    def test_rar_d_grows_and_respects_budget(self):
        rng, pool, scores = self._pool()
        cur = rng.uniform(size=(100, 2))
        grown = tt.adaptive_collocation("rar_d", cur, np.ones(100), pool, scores, n_new=30, rng=rng)
        assert grown.shape == (130, 2)
        capped = tt.adaptive_collocation("rar_d", cur, np.ones(100), pool, scores, n_new=30,
                                         budget=110, rng=rng)
        assert capped.shape == (110, 2)

    def test_unknown_strategy(self):
        with pytest.raises(ValueError):
            tt.adaptive_collocation("x", np.zeros((1, 1)), np.zeros(1), np.zeros((1, 1)), np.zeros(1), n_new=1)


class TestSuggestLr:
    def test_finds_steep_region(self):
        lrs = np.logspace(-6, 0, 60)
        losses = 1.0 - 0.9 / (1 + np.exp(-3 * (np.log10(lrs) + 3))) + 0.0 * lrs
        s = tt.suggest_lr(lrs, losses)
        assert s is not None and 1e-5 < s < 1e-1

    def test_too_few_points_returns_none(self):
        assert tt.suggest_lr([1e-3, 1e-2], [1.0, 0.9]) is None

    def test_flat_or_rising_curve_returns_none(self):
        lrs = np.logspace(-6, 0, 20)
        assert tt.suggest_lr(lrs, np.linspace(1, 2, 20)) is None

    def test_ignores_non_finite(self):
        lrs = np.logspace(-6, 0, 30)
        losses = np.linspace(1, 0.1, 30)
        losses[-3:] = np.nan
        assert tt.suggest_lr(lrs, losses) is not None