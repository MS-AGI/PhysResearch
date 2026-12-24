"""Tests for the GNN model, graph helpers and GNNTrainer on every installed backend."""
import numpy as np
import pytest

from physresearch.backends import get_backend
from physresearch.models.gnn import (GNNTrainer, build_gnn, edge_features_from_coords,
                               graph_laplacian, knn_graph)

N = 10


BACKENDS = ["torch", "jax", "tensorflow", "paddle"]


@pytest.fixture(scope="module", params=BACKENDS)
def backend(request):
    pytest.importorskip(request.param)
    if request.param == "jax":
        pytest.importorskip("optax")
    return get_backend(request.param)


@pytest.fixture
def coords():
    return np.random.default_rng(0).uniform(size=(N, 2))


@pytest.fixture
def edges(coords):
    return knn_graph(coords, k=3)


@pytest.fixture
def x():
    return np.random.default_rng(1).normal(size=(N, 2)).astype(np.float32)


def small(backend, edges, **kwargs):
    options = dict(hidden=16, n_layers=2, seed=0)
    options.update(kwargs)
    return build_gnn(backend, 2, 2, edge_index=edges, **options)


def out(model, x, **kwargs):
    return np.asarray(model.backend.to_numpy(model.forward(model.to_tensor(x), **kwargs)))


def test_knn_graph_has_k_incoming_edges_and_no_self_loops(edges):
    assert edges.shape == (2, 3 * N)
    assert np.all(np.bincount(edges[1], minlength=N) == 3)
    assert np.all(edges[0] != edges[1])


@pytest.mark.parametrize("k", [0, N, 1.5, True])
def test_knn_graph_rejects_bad_k(coords, k):
    with pytest.raises(ValueError):
        knn_graph(coords, k=k)


def test_edge_features_are_displacement_and_length(coords, edges):
    features = edge_features_from_coords(coords, edges)
    np.testing.assert_allclose(features[:, :2], coords[edges[0]] - coords[edges[1]])
    np.testing.assert_allclose(features[:, 2], np.linalg.norm(features[:, :2], axis=1))


def test_laplacian_of_constant_is_zero(backend, edges):
    u = backend.tensor(np.ones((N, 1), dtype=np.float32))
    assert np.count_nonzero(backend.to_numpy(graph_laplacian(backend, u, edges))) == 0


@pytest.mark.parametrize("aggregation", ["sum", "mean"])
def test_batched_forward_matches_single(backend, edges, x, aggregation):
    model = small(backend, edges, aggregation=aggregation)
    batch = np.stack([x, 2 * x])
    result = out(model, batch)
    assert result.shape == (2, N, 2)
    np.testing.assert_allclose(result[0], out(model, x), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(result[1], out(model, 2 * x), rtol=1e-5, atol=1e-6)


def test_permutation_equivariance(backend, edges, x):
    model = small(backend, edges)
    perm = np.random.default_rng(2).permutation(N)
    relabelled = np.argsort(perm)[edges]
    np.testing.assert_allclose(out(model, x[perm], edge_index=relabelled),
                               out(model, x)[perm], rtol=1e-5, atol=1e-5)


def test_rollout(backend, edges, x):
    model = small(backend, edges, predict_delta=True)
    traj = model.rollout(model.to_tensor(x), 3)
    assert tuple(traj.shape) == (4, N, 2)
    np.testing.assert_allclose(backend.to_numpy(traj[1]), out(model, x), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("kwargs", [{"hidden": 0}, {"n_layers": 1.5},
                                    {"activation": "nope"}, {"aggregation": "max"}])
def test_invalid_configuration(backend, edges, kwargs):
    with pytest.raises(ValueError):
        small(backend, edges, **kwargs)


def test_invalid_inputs(backend, edges, x):
    with pytest.raises(ValueError):
        out(small(backend, edges), x[:, :1])
    with pytest.raises(ValueError):
        out(small(backend, edges), x[:5])  # edges point outside the graph


def test_save_load_roundtrip(backend, edges, x, tmp_path):
    source, target = small(backend, edges), small(backend, edges, seed=1)
    source.save(str(tmp_path / "model"))
    target.load(str(tmp_path / "model"))
    np.testing.assert_allclose(out(target, x), out(source, x))


def test_bad_checkpoint_leaves_model_untouched(backend, edges, x, tmp_path):
    model = small(backend, edges)
    arrays = {k: np.asarray(backend.to_numpy(v)) + 1.0 for k, v in model.named_parameters().items()}
    arrays[list(arrays)[-1]] = np.zeros((99,))
    np.savez(tmp_path / "bad.npz", **arrays)
    before = out(model, x)
    with pytest.raises(ValueError):
        model.load(str(tmp_path / "bad.npz"))
    np.testing.assert_array_equal(out(model, x), before)


def test_training_reduces_loss_and_resumes(backend, edges, x, tmp_path):
    data = np.stack([x, -x, 0.5 * x])
    trainer = GNNTrainer(small(backend, edges), data, 0.5 * data, lr=5e-3)
    history = trainer.train(30)
    assert history.total_loss[-1] < history.total_loss[0]
    trainer.save_checkpoint(str(tmp_path / "ckpt"))

    resumed = GNNTrainer(small(backend, edges, seed=1), data, 0.5 * data)
    resumed.load_checkpoint(str(tmp_path / "ckpt"))
    assert list(resumed.history.total_loss) == list(history.total_loss)
    np.testing.assert_allclose(resumed.predict(x), trainer.predict(x))
    resumed.train(1)
    assert len(resumed.history.total_loss) == 31


def test_non_finite_loss_raises(backend, edges, x):
    model = small(backend, edges)
    huge = 0.1 * np.finfo(model._np_dtype).max  # its square overflows
    trainer = GNNTrainer(model, x, np.full(x.shape, huge, dtype=model._np_dtype))
    with pytest.raises(FloatingPointError):
        trainer.train(1)