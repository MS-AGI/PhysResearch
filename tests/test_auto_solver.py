"""Focused tests for the meshless classical RBF solver."""

import importlib.util

import numpy as np
import pytest

from physresearch.backends import get_backend
from physresearch.geometry import box
from physresearch.solvers.auto_solver import (
    AutoSolver,
    AutoSolverOptimizer,
    _as_points,
    _deduplicate,
    _initial_points,
    _target_array,
    autosolve,
)


@pytest.fixture(
    params=("torch", "jax", "tensorflow", "paddle"),
    ids=("torch", "jax", "tensorflow", "paddle"),
)
def backend(request):
    if importlib.util.find_spec(request.param) is None:
        pytest.skip(f"{request.param} framework is not installed")
    return get_backend(request.param)


def test_optimizer_selects_budget_and_validates_inputs():
    geometry = box([(0.0, 2.0), (-1.0, 1.0)])
    config = AutoSolverOptimizer().analyse(
        geometry,
        n_output=2,
        time_domain=(0.0, 3.0),
        has_boundary_conditions=True,
        max_unknowns=40,
        n_collocation=5,
        n_boundary=3,
    )
    assert config.n_collocation == 5
    assert config.n_boundary == 3
    assert config.max_unknowns <= 40
    assert config.coordinate_scales == (2.0, 2.0, 3.0)
    assert "user-specified interior" in config.selection_reason

    with pytest.raises(ValueError, match="n_output"):
        AutoSolverOptimizer().analyse(geometry, n_output=0)
    with pytest.raises(ValueError, match="time_domain"):
        AutoSolverOptimizer().analyse(geometry, n_output=1, time_domain=(1.0, 1.0))


def test_point_and_target_helpers_normalize_space_time_and_broadcast(backend):
    rng = np.random.default_rng(8)
    points = _as_points([[0.25], [0.75]], 1, (2.0, 4.0), rng=rng)
    assert points.shape == (2, 2)
    assert np.all((points[:, 1] >= 2.0) & (points[:, 1] <= 4.0))
    assert np.array_equal(_initial_points([[0.25]], 1, (2.0, 4.0)), [[0.25, 2.0]])
    assert np.array_equal(_target_array(np.array([[1.0, 2.0], [1.0, 2.0]]), 2, 2, backend), [[1, 2], [1, 2]])
    assert len(_deduplicate(np.array([[0.0], [0.0], [1.0]]))) == 2

    with pytest.raises(ValueError, match="within time_domain"):
        _as_points([[0.0, 5.0]], 1, (0.0, 1.0), rng=rng)
    with pytest.raises(ValueError, match="lie at time_domain"):
        _initial_points([[0.0, 0.5]], 1, (0.0, 1.0))
    with pytest.raises(ValueError, match="broadcast"):
        _target_array(np.ones((3, 3)), 2, 2, backend)


def test_autosolve_fits_data_and_returns_named_evaluation_values(backend):
    geometry = box([(-1.0, 1.0)])

    class ZeroResidual:
        fields = ("temperature",)

        def __call__(self, model_fn, points):
            return model_fn(points) * 0.0

    result = autosolve(
        ZeroResidual(),
        geometry,
        backend=backend,
        n_collocation=5,
        max_unknowns=24,
        evaluation_points=np.array([[-0.5], [0.5]]),
        max_nfev=20,
        require_convergence=True,
    )
    assert result["coordinates"].shape == (2, 1)
    assert set(result["values"]) == {"temperature"}
    np.testing.assert_allclose(result["values"]["temperature"], [0.0, 0.0], atol=1e-6)
    assert np.isfinite(result["residual_norm"])
    assert result["optimizer_result"].success


def test_auto_solver_rejects_incomplete_paired_constraints():
    with pytest.raises(ValueError, match="supplied together"):
        AutoSolver(lambda model, points: model(points), box([(0.0, 1.0)]), ic_points=[[0.0]])
