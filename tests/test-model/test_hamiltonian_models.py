"""Physics and pipeline checks for HNN and SympNet models."""
import numpy as np
import pytest
torch = pytest.importorskip("torch", reason="PyTorch is required for Hamiltonian model tests")

from physai.backends.torch_backend import TorchBackend
from physai.core.auto_optimizer import AutoOptimizer, DomainSpec, ProblemSpec
from physai.models import (
    HNN, LNN, SympNet, SympNetTrainer, build_hnn, build_lnn,
    pack_field_phase_space, unpack_field_phase_space,
)
from physai.trainer import Trainer


backend = TorchBackend()


@pytest.mark.parametrize("kind", ["G", "LA"])
def test_sympnet_map_is_symplectic_and_exactly_invertible(kind):
    model = SympNet(backend, dim=2, kind=kind, n_layers=4, seed=7)
    states = backend.tensor(torch.randn(5, 4))

    residual = model.symplectic_residual(np.array([0.2, -0.4, 0.1, 0.3]))
    recovered = model.inverse(model(model(states)))

    assert residual < 2e-3
    torch.testing.assert_close(model.inverse(model(states)), states, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(recovered, model(states), atol=2e-6, rtol=2e-6)


def test_hnn_canonical_signs_match_harmonic_oscillator():
    model = HNN(backend, (2, 8, 1))
    model.forward = lambda z: 0.5 * torch.sum(z.square(), dim=-1, keepdim=True)
    states = backend.tensor([[1.0, 2.0], [-0.5, 0.25]])

    field = model.model_fn(states)

    torch.testing.assert_close(field, backend.tensor([[2.0, -1.0], [0.25, 0.5]]))


def test_hnn_builds_and_trains_through_the_shared_trainer():
    domain = DomainSpec(spatial_dims=2, bounds=[(-2.0, 2.0), (-2.0, 2.0)])
    spec = ProblemSpec(
        pde_name="hamiltonian",
        domain=domain,
        model_arch="hnn",
        backend_name="torch",
        max_epochs=2,
        use_lbfgs_phase=False,
    )
    config = AutoOptimizer(backend, verbose=False, hardware="auto").analyse(spec)
    model = build_hnn(backend, layer_sizes=(2, 8, 1))
    states_np = np.array([
        [-1.0, 0.5], [-0.5, -0.25], [0.0, 0.0], [0.25, 0.75], [1.0, -0.5],
    ], dtype=np.float32)
    fields_np = np.stack([states_np[:, 1], -states_np[:, 0]], axis=-1)
    trainer = Trainer(
        backend,
        config,
        model,
        data_points=backend.tensor(states_np),
        data_values=backend.tensor(fields_np),
        log_every=1,
    )

    history = trainer.train()

    assert len(history.total_loss) == 2
    assert np.isfinite(history.total_loss).all()
    assert set(history.terms) == {"data"}


@pytest.mark.parametrize(
    ("timed", "expected"),
    [(False, -0.7), (True, -1.0)],
)
def test_lnn_euler_lagrange_acceleration_for_harmonic_oscillator(timed, expected):
    model = build_lnn(backend, dim=1, hidden_sizes=(8,), time_dependent=timed)
    if timed:
        # L = 1/2 v^2 + t v gives d/dt(dL/dv) = a + 1, hence a = -1.
        model.forward = lambda state: (
            0.5 * state[:, 1:2].square() + state[:, 2:3] * state[:, 1:2]
        )
        states = backend.tensor([[0.2, 0.5, 0.3], [-0.7, -0.2, 1.2]])
    else:
        # L = 1/2 v^2 - 1/2 q^2 produces q_ddot = -q.
        model.forward = lambda state: 0.5 * (
            state[:, 1:2].square() - state[:, 0:1].square()
        )
        states = backend.tensor([[0.7, 0.5], [-0.7, -0.2]])

    acceleration = model.model_fn(states)

    torch.testing.assert_close(acceleration[0, 0], backend.tensor(expected))
    assert acceleration.shape == (2, 1)


def test_lnn_builds_and_trains_through_the_shared_trainer():
    domain = DomainSpec(spatial_dims=2, bounds=[(-2.0, 2.0), (-2.0, 2.0)])
    spec = ProblemSpec(
        pde_name="lagrangian", domain=domain, model_arch="lnn",
        backend_name="torch", max_epochs=1, use_lbfgs_phase=False,
    )
    config = AutoOptimizer(backend, verbose=False, hardware="auto").analyse(spec)
    model = build_lnn(backend, layer_sizes=config.model.layer_sizes)
    states = backend.tensor(np.array([
        [-0.5, 0.2], [-0.2, -0.4], [0.3, 0.7], [0.8, -0.1],
    ], dtype=np.float32))
    accelerations = backend.tensor(-np.asarray(states.detach().cpu())[:, :1])
    trainer = Trainer(
        backend, config, model, data_points=states, data_values=accelerations,
        log_every=1,
    )

    history = trainer.train()

    assert len(history.total_loss) == 1
    assert np.isfinite(history.total_loss).all()
    assert config.model.arch == "lnn"
    assert set(history.terms) == {"data"}


@pytest.mark.parametrize("pde_name,model_arch", [
    ("hamiltonian", "pinn"), ("lagrangian", "pinn"),
])
def test_mechanics_auto_optimizer_requires_matching_explicit_architecture(pde_name, model_arch):
    domain = DomainSpec(spatial_dims=2, bounds=[(-1.0, 1.0), (-1.0, 1.0)])
    spec = ProblemSpec(pde_name=pde_name, domain=domain, model_arch=model_arch)

    with pytest.raises(ValueError, match="explicitly"):
        AutoOptimizer(backend, verbose=False, hardware="auto").analyse(spec)


def test_hnn_jax_training_initializes_from_supervised_states():
    pytest.importorskip("jax")
    from physai.backends.jax_backend import JAXBackend

    jax_backend = JAXBackend()
    domain = DomainSpec(spatial_dims=2, bounds=[(-1.0, 1.0), (-1.0, 1.0)])
    spec = ProblemSpec(
        pde_name="hamiltonian", domain=domain, model_arch="hnn",
        backend_name="jax", max_epochs=1, use_lbfgs_phase=False,
    )
    config = AutoOptimizer(jax_backend, verbose=False, hardware="auto").analyse(spec)
    model = build_hnn(jax_backend, dim=1, hidden_sizes=(4,))
    states_np = np.array([[-0.8, 0.1], [-0.2, 0.7], [0.3, -0.4], [0.9, 0.2]], dtype=np.float32)
    values_np = np.stack([states_np[:, 1], -states_np[:, 0]], axis=-1)
    trainer = Trainer(
        jax_backend, config, model,
        data_points=jax_backend.tensor(states_np),
        data_values=jax_backend.tensor(values_np),
        log_every=1,
    )

    history = trainer.train()

    assert len(history.total_loss) == 1
    assert np.isfinite(history.total_loss).all()
    assert trainer._jax_params is not None


def test_hnn_trainer_rejects_malformed_phase_space_data():
    domain = DomainSpec(spatial_dims=2, bounds=[(-1.0, 1.0), (-1.0, 1.0)])
    config = AutoOptimizer(backend, verbose=False, hardware="auto").analyse(ProblemSpec(
        pde_name="hamiltonian", domain=domain, model_arch="hnn", max_epochs=1,
    ))
    model = build_hnn(backend, dim=1, hidden_sizes=(4,))
    states = backend.tensor(np.zeros((3, 3), dtype=np.float32))
    values = backend.tensor(np.zeros((3, 3), dtype=np.float32))

    with pytest.raises(ValueError, match="HNN states must have shape"):
        Trainer(backend, config, model, data_points=states, data_values=values)


@pytest.mark.parametrize(
    ("pde_name", "domain", "model_arch", "message"),
    [
        ("hamiltonian", DomainSpec(spatial_dims=3, bounds=[(-1.0, 1.0)] * 3), "hnn", "even"),
        ("lagrangian", DomainSpec(spatial_dims=3, bounds=[(-1.0, 1.0)] * 3), "lnn", "even"),
        ("hamiltonian", DomainSpec(spatial_dims=2, bounds=[(-1.0, 1.0)] * 2, time_domain=(0.0, 1.0)), "hnn", "time"),
    ],
)
def test_auto_optimizer_rejects_invalid_mechanics_phase_spaces(pde_name, domain, model_arch, message):
    with pytest.raises(ValueError, match=message):
        AutoOptimizer(backend, verbose=False, hardware="auto").analyse(ProblemSpec(
            pde_name=pde_name, domain=domain, model_arch=model_arch,
        ))


def test_sympnet_validation_holds_out_whole_trajectories():
    model = SympNet(backend, dim=1, n_layers=2, seed=1)
    trajectories = np.zeros((4, 5, 2), dtype=np.float32)
    for index in range(4):
        trajectories[index, :, 0] = index + 1
        trajectories[index, :, 1] = -(index + 1)

    trainer = SympNetTrainer(
        model,
        trajectories=trajectories,
        rollout_steps=2,
        val_fraction=0.25,
        seed=5,
    )

    assert set(trainer._z0[:, 0]).isdisjoint(set(trainer._vz0[:, 0]))
    assert trainer._tgt.shape[1:] == (2, 2)


def test_sympnet_trainer_runs_optimization_epochs(tmp_path):
    model = SympNet(backend, dim=1, n_layers=2, seed=9)
    z_in = np.array([[-0.8, 0.3], [-0.2, 0.6], [0.4, -0.7], [0.9, 0.1]], dtype=np.float32)
    angle = 0.1
    rotation = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    z_out = z_in @ rotation.T
    trainer = SympNetTrainer(model, z_in=z_in, z_out=z_out, batch_size=2, seed=3)

    checkpoint = tmp_path / "checkpoints" / "sympnet.npz"
    history = trainer.train(epochs=2, save_path=checkpoint)

    assert len(history.total_loss) == 2
    assert np.isfinite(history.total_loss).all()
    assert checkpoint.is_file()
    with np.load(checkpoint) as saved:
        assert any(key.startswith("param::") for key in saved.files)
    assert trainer._step_count == 2


def test_sympnet_rollout_and_checkpoint_round_trip(tmp_path):
    model = SympNet(backend, dim=2, kind="LA", n_layers=3, seed=11)
    states = backend.tensor(torch.randn(3, 4))
    trajectory = model.rollout(states, 4)

    assert trajectory.shape == (5, 3, 4)
    torch.testing.assert_close(trajectory[0], states)
    torch.testing.assert_close(trajectory[-1], model.rollout(states, 4)[-1])

    checkpoint = tmp_path / "sympnet.npz"
    model.save(str(checkpoint))
    restored = SympNet(backend, dim=2, kind="LA", n_layers=3, seed=99)
    restored.load(str(checkpoint))
    torch.testing.assert_close(restored(states), model(states))


def test_semidiscrete_field_phase_space_helpers_round_trip():
    field = backend.tensor(torch.arange(24, dtype=torch.float32).reshape(3, 2, 4))
    momentum = -field

    packed = pack_field_phase_space(backend, field, momentum)
    restored_field, restored_momentum = unpack_field_phase_space(
        backend, packed, field_shape=(2, 4),
    )

    assert packed.shape == (3, 16)
    torch.testing.assert_close(restored_field, field)
    torch.testing.assert_close(restored_momentum, momentum)


def test_top_level_package_exports_new_variational_models():
    import physai

    for name in ("HNN", "LNN", "SympNet", "DeepRitz", "LagrangianFieldResidual"):
        assert hasattr(physai, name)
