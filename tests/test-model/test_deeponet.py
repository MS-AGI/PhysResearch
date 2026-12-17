"""Tests for the DeepONet model (Torch backend)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from physai.backends import get_backend
from physai.models.deeponet import build_deeponet

SENSORS = 8


@pytest.fixture(scope="module")
def backend():
    return get_backend("torch")

"""Tests for the DeepONet model on every installed backend."""
import numpy as np
import pytest

from physai.backends import get_backend
from physai.core.auto_optimizer import AutoOptimizer, DomainSpec, ProblemSpec
from physai.models.deeponet import build_deeponet
from physai.trainer import Trainer

SENSORS = 8


BACKENDS = ["torch", "jax", "tensorflow", "paddle"]


@pytest.fixture(scope="module", params=BACKENDS)
def backend(request):
    pytest.importorskip(request.param)
    if request.param == "jax":
        pytest.importorskip("optax")
    return get_backend(request.param)


def small(backend, coord_dim=1, **kwargs):
    options = dict(latent_dim=8, branch_layers=(16,), trunk_layers=(16,))
    options.update(kwargs)
    backend.seed(options.pop("seed", 0))
    return build_deeponet(backend, SENSORS, coord_dim, **options)


def sample(shape, seed=0):
    return np.random.default_rng(seed).normal(size=shape).astype(np.float32)


@pytest.mark.parametrize("channels,outputs", [(1, 1), (2, 3)])
def test_output_shape_and_channelled_input(backend, channels, outputs):
    model = small(backend, coord_dim=2, n_input_channels=channels, n_output_channels=outputs)
    u, y = sample((4, channels, SENSORS)), sample((5, 2), 1)
    result = model.predict(u, y)
    assert result.shape == (4, outputs, 5)
    np.testing.assert_allclose(model.predict(u.reshape(4, -1), y), result)


@pytest.mark.parametrize("kwargs", [{"latent_dim": 0}, {"latent_dim": 2.5},
                                    {"branch_layers": (16, 0)}, {"activation": "nope"}])
def test_invalid_configuration(backend, kwargs):
    with pytest.raises(ValueError):
        small(backend, **kwargs)


@pytest.mark.parametrize("u_shape,y_shape", [((4, SENSORS + 1), (5, 1)),
                                             ((4, SENSORS), (5, 2)),
                                             ((4, SENSORS), (5,)),
                                             ((0, SENSORS), (5, 1))])
def test_invalid_inputs(backend, u_shape, y_shape):
    with pytest.raises(ValueError):
        small(backend).predict(sample(u_shape), sample(y_shape))


def test_non_finite_input_rejected(backend):
    u = sample((2, SENSORS))
    u[0, 0] = np.nan
    with pytest.raises(ValueError):
        small(backend).predict(u, sample((3, 1)))


def test_batched_prediction_matches_full(backend):
    model = small(backend)
    u, y = sample((7, SENSORS)), sample((5, 1), 1)
    np.testing.assert_allclose(model.predict(u, y, batch_size=3), model.predict(u, y),
                               rtol=1e-5, atol=1e-6)


def test_parameter_count(backend):
    # branch: 8->16->8, trunk: 1->16->8, one bias
    expected = (8 * 16 + 16) + (16 * 8 + 8) + (1 * 16 + 16) + (16 * 8 + 8) + 1
    assert small(backend).n_params == expected


def test_save_load_roundtrip(backend, tmp_path):
    source, target = small(backend), small(backend, seed=1)
    u, y = sample((3, SENSORS)), sample((5, 1), 1)
    source.save_weights(str(tmp_path / "model"))
    target.load_weights(str(tmp_path / "model"))
    np.testing.assert_allclose(target.predict(u, y), source.predict(u, y))


def test_mismatched_checkpoint_leaves_model_untouched(backend, tmp_path):
    small(backend, latent_dim=4).save_weights(str(tmp_path / "other"))
    model = small(backend)
    u, y = sample((3, SENSORS)), sample((5, 1), 1)
    before = model.predict(u, y)
    with pytest.raises(ValueError):
        model.load_weights(str(tmp_path / "other"))
    np.testing.assert_array_equal(model.predict(u, y), before)


def train(backend, model, u, y, target, steps):
    """Train through the library Trainer, which works on every backend."""
    spec = ProblemSpec(pde_name="heat", model_arch="fno", backend_name=backend.name,
                       domain=DomainSpec(spatial_dims=1, bounds=[(0.0, 1.0)]),
                       max_epochs=steps, target_loss=-1.0,
                       use_lbfgs_phase=False, loss_strategy="fixed")
    config = AutoOptimizer(backend, verbose=False).analyse(spec)
    trainer = Trainer(backend, config, model, grid_inputs=backend.tensor(u),
                      grid_targets=backend.tensor(target), trunk_points=backend.tensor(y),
                      log_every=steps + 1)
    return trainer.train()


def test_training_learns_and_updates_every_parameter(backend):
    """G(u)(y) = mean(u) * y is learnable in a few hundred steps."""
    model = small(backend)
    u = sample((64, SENSORS))
    y = np.linspace(0, 1, 16, dtype=np.float32)[:, None]
    target = (u.mean(axis=1, keepdims=True) * y[:, 0])[:, None, :]
    model.predict(u[:1], y)  # creates the parameters on JAX
    before = [np.array(backend.to_numpy(p)) for p in model.parameters()]
    history = train(backend, model, u, y, target, 300)
    assert history.total_loss[-1] < 0.5 * history.total_loss[0]
    after = [np.asarray(backend.to_numpy(p)) for p in model.parameters()]
    assert all(not np.array_equal(a, b) for a, b in zip(after, before))
def small(backend, coord_dim=1, **kwargs):
    options = dict(latent_dim=8, branch_layers=(16,), trunk_layers=(16,))
    options.update(kwargs)
    torch.manual_seed(options.pop("seed", 0))
    return build_deeponet(backend, SENSORS, coord_dim, **options)


def sample(shape, seed=0):
    return np.random.default_rng(seed).normal(size=shape).astype(np.float32)


@pytest.mark.parametrize("channels,outputs", [(1, 1), (2, 3)])
def test_output_shape_and_channelled_input(backend, channels, outputs):
    model = small(backend, coord_dim=2, n_input_channels=channels, n_output_channels=outputs)
    u, y = sample((4, channels, SENSORS)), sample((5, 2), 1)
    result = model.predict(u, y)
    assert result.shape == (4, outputs, 5)
    np.testing.assert_allclose(model.predict(u.reshape(4, -1), y), result)


@pytest.mark.parametrize("kwargs", [{"latent_dim": 0}, {"latent_dim": 2.5},
                                    {"branch_layers": (16, 0)}, {"activation": "nope"}])
def test_invalid_configuration(backend, kwargs):
    with pytest.raises(ValueError):
        small(backend, **kwargs)


@pytest.mark.parametrize("u_shape,y_shape", [((4, SENSORS + 1), (5, 1)),
                                             ((4, SENSORS), (5, 2)),
                                             ((4, SENSORS), (5,)),
                                             ((0, SENSORS), (5, 1))])
def test_invalid_inputs(backend, u_shape, y_shape):
    with pytest.raises(ValueError):
        small(backend).predict(sample(u_shape), sample(y_shape))


def test_non_finite_input_rejected(backend):
    u = sample((2, SENSORS))
    u[0, 0] = np.nan
    with pytest.raises(ValueError):
        small(backend).predict(u, sample((3, 1)))


def test_batched_prediction_matches_full(backend):
    model = small(backend)
    u, y = sample((7, SENSORS)), sample((5, 1), 1)
    np.testing.assert_allclose(model.predict(u, y, batch_size=3), model.predict(u, y),
                               rtol=1e-5, atol=1e-6)


def test_parameter_count(backend):
    # branch: 8->16->8, trunk: 1->16->8, one bias
    expected = (8 * 16 + 16) + (16 * 8 + 8) + (1 * 16 + 16) + (16 * 8 + 8) + 1
    assert small(backend).n_params == expected


def test_every_parameter_receives_a_gradient(backend):
    model = small(backend)
    u, y = backend.tensor(sample((4, SENSORS))), backend.tensor(sample((5, 1), 1))
    (model.forward(u, y) ** 2).sum().backward()
    assert all(p.grad is not None for p in model.parameters())


def test_save_load_roundtrip(backend, tmp_path):
    source, target = small(backend), small(backend, seed=1)
    u, y = sample((3, SENSORS)), sample((5, 1), 1)
    source.save_weights(str(tmp_path / "model"))
    target.load_weights(str(tmp_path / "model"))
    np.testing.assert_allclose(target.predict(u, y), source.predict(u, y))


def test_mismatched_checkpoint_leaves_model_untouched(backend, tmp_path):
    small(backend, latent_dim=4).save_weights(str(tmp_path / "other"))
    model = small(backend)
    u, y = sample((3, SENSORS)), sample((5, 1), 1)
    before = model.predict(u, y)
    with pytest.raises(ValueError):
        model.load_weights(str(tmp_path / "other"))
    np.testing.assert_array_equal(model.predict(u, y), before)


def test_learns_a_linear_functional(backend):
    """G(u)(y) = mean(u) * y is learnable in a few hundred steps."""
    model = small(backend)
    u = backend.tensor(sample((64, SENSORS)))
    y = backend.tensor(np.linspace(0, 1, 16, dtype=np.float32)[:, None])
    target = u.mean(dim=1, keepdim=True) * y[:, 0]
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    losses = []
    for _ in range(300):
        optimizer.zero_grad()
        loss = ((model.forward(u, y)[:, 0] - target) ** 2).mean()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    assert losses[-1] < 0.1 * losses[0]