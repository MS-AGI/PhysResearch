"""Energy and training checks for the Deep Ritz implementation."""
import numpy as np
import pytest
try:
    import torch  # only for the remaining torch-specific lines
except ImportError:
    torch = None

from _backends import _each_backend, assert_close, to_np  # noqa: F401
from physresearch.core.auto_optimizer import AutoOptimizer, DomainSpec, ProblemSpec
from physresearch.models import (
    DeepRitz, DeepRitzTrainer, LagrangianFieldResidual, build_deep_ritz,
    build_field_lnn, field_jacobian, poisson_energy_density,
)
from physresearch.trainer import Trainer


backend = None  # set per backend by _each_backend


def test_poisson_energy_density_has_the_weak_form_signs():
    model = DeepRitz(backend, (1, 8, 1))
    model.forward = lambda x: x * x
    points = backend.tensor([[0.25], [0.75]])
    source = lambda x: -2.0 * backend.ones((x.shape[0],), dtype=x.dtype)

    density = poisson_energy_density(backend, source)(model.model_fn, points)

    assert_close(backend, density, 4.0 * points[:, 0] * points[:, 0])


def test_deep_ritz_trainer_minimizes_energy_and_records_history(tmp_path):
    model = build_deep_ritz(backend, spatial_dim=1, hidden_sizes=(12,))
    x = np.linspace(0.0, 1.0, 32, dtype=np.float32)[:, None]
    boundary_x = np.array([[0.0], [1.0]], dtype=np.float32)
    boundary_y = np.zeros((2, 1), dtype=np.float32)
    source = lambda pts: backend.ones((pts.shape[0],), dtype=pts.dtype)
    trainer = DeepRitzTrainer(
        model,
        poisson_energy_density(backend, source),
        x,
        domain_volume=1.0,
        boundary_points=boundary_x,
        boundary_values=boundary_y,
        boundary_weight=10.0,
        batch_size=16,
        lr=1e-2,
        log_every=0,
        seed=3,
    )

    checkpoint = tmp_path / "checkpoints" / "deep_ritz.npz"
    history = trainer.train(epochs=3, save_path=checkpoint)

    assert len(history.total_loss) == 3
    assert np.isfinite(history.total_loss).all()
    assert set(history.terms) == {"energy", "boundary"}
    assert checkpoint.is_file()
    with np.load(checkpoint) as saved:
        assert any(key.startswith("param::") for key in saved.files)


def test_auto_optimizer_accepts_explicit_scalar_deep_ritz_configuration():
    domain = DomainSpec(spatial_dims=2, bounds=[(0.0, 1.0), (0.0, 1.0)])
    spec = ProblemSpec(
        pde_name="poisson",
        domain=domain,
        model_arch="deep_ritz",
        backend_name="torch",
        max_epochs=2,
    )

    config = AutoOptimizer(backend, verbose=False, hardware="auto").analyse(spec)
    model = build_deep_ritz(backend, spatial_dim=2, hidden_sizes=(8,))

    assert config.model.arch == "deep_ritz"
    assert model.model_fn(backend.zeros((3, 2))).shape == (3, 1)
    with pytest.raises(ValueError, match="DeepRitzTrainer"):
        Trainer(backend, config, model)


def test_tensor_field_shape_and_componentwise_jacobian():
    model = build_deep_ritz(
        backend, spatial_dim=2, hidden_sizes=(8,), field_shape=(2, 2),
    )
    model.forward = lambda x: backend.reshape(backend.stack((
        x[:, 0], x[:, 1], x[:, 0] * x[:, 1], x[:, 0] * x[:, 0],
    ), axis=-1), (-1, 2, 2))
    points = backend.tensor([[0.25, -0.5], [0.75, 0.2]])

    values = model.model_fn(points)
    jacobian = field_jacobian(model, points)
    expected = backend.tensor([
        [[[1.0, 0.0], [0.0, 1.0]], [[-0.5, 0.25], [0.5, 0.0]]],
        [[[1.0, 0.0], [0.0, 1.0]], [[0.2, 0.75], [1.5, 0.0]]],
    ])

    assert values.shape == (2, 2, 2)
    assert_close(backend, jacobian, expected)


def test_auto_optimizer_sizes_structured_deep_ritz_outputs():
    domain = DomainSpec(spatial_dims=2, bounds=[(0.0, 1.0), (0.0, 1.0)])
    spec = ProblemSpec(
        pde_name="poisson",
        domain=domain,
        model_arch="deep_ritz",
        field_shape=(2, 2),
    )

    config = AutoOptimizer(backend, verbose=False, hardware="auto").analyse(spec)
    model = build_deep_ritz(
        backend, 2, hidden_sizes=(8,), field_shape=config.model.field_shape,
    )

    assert config.model.layer_sizes[-1] == 4
    assert model.model_fn(backend.zeros((3, 2))).shape == (3, 2, 2)

    spinor_config = AutoOptimizer(backend, verbose=False, hardware="auto").analyse(ProblemSpec(
        pde_name="dirac",
        domain=domain,
        model_arch="deep_ritz",
    ))
    assert spinor_config.model.field_shape == (4,)
    assert spinor_config.model.layer_sizes[-1] == 4


def test_spinor_field_supports_arbitrary_coordinate_dimension_and_custom_energy():
    model = build_deep_ritz(
        backend, spatial_dim=5, hidden_sizes=(8,), field_shape=(2, 2),
    )
    points = backend.tensor(np.random.default_rng(0).random((6, 5), dtype=np.float32))

    def spinor_energy(model_fn, coordinates):
        jac = field_jacobian(model, coordinates)
        return backend.sum(jac * jac, axis=(1, 2, 3))

    trainer = DeepRitzTrainer(
        model, spinor_energy, points, domain_volume=2.0, log_every=0,
    )
    trainer.train(epochs=1)

    assert model.model_fn(points).shape == (6, 2, 2)
    assert np.isfinite(trainer.history.total_loss).all()


def test_builtin_poisson_density_rejects_structured_fields():
    model = build_deep_ritz(
        backend, spatial_dim=2, hidden_sizes=(8,), field_shape=(2,),
    )
    density = poisson_energy_density(backend)

    with pytest.raises(ValueError, match="one scalar field"):
        density(model.model_fn, backend.tensor(np.random.default_rng(1).random((3, 2), dtype=np.float32)))


def test_field_lagrangian_residual_computes_componentwise_euler_lagrange_equations():
    model = build_field_lnn(backend, coordinate_dim=2, field_shape=(2,), hidden_sizes=(8,))
    # Manufactured fields u=t^2 and v=x^2. For L=1/2 |grad(phi)|^2,
    # the residual is -Delta(phi), giving (-2, -2) in two coordinates.
    model.forward = lambda coordinates: backend.stack((
        coordinates[:, 0] * coordinates[:, 0], coordinates[:, 1] * coordinates[:, 1],
    ), axis=-1)
    residual = LagrangianFieldResidual(
        backend,
        lambda field, gradient, coordinates: 0.5 * backend.sum(gradient * gradient, axis=(1, 2)),
    )
    coordinates = backend.tensor([[0.2, -0.5], [0.7, 0.3]])

    values = residual(model.model_fn, coordinates)

    assert values.shape == (2, 2)
    assert_close(backend, values, -2.0 * backend.ones((2, 2)))


def test_field_lnn_trains_with_residual_based_trainer():
    domain = DomainSpec(spatial_dims=2, bounds=[(-1.0, 1.0), (-1.0, 1.0)])
    spec = ProblemSpec(
        pde_name="poisson", domain=domain, model_arch="field_lnn",
        field_shape=(2,), backend_name="torch", max_epochs=1,
        use_lbfgs_phase=False,
    )
    config = AutoOptimizer(backend, verbose=False, hardware="auto").analyse(spec)
    model = build_field_lnn(
        backend, coordinate_dim=2, field_shape=config.model.field_shape,
        hidden_sizes=(8,),
    )
    residual = LagrangianFieldResidual(
        backend,
        lambda field, gradient, coordinates: 0.5 * backend.sum(field * field, axis=1),
    )
    points = backend.tensor(np.random.default_rng(4).uniform(-1, 1, (5, 2)).astype(np.float32))
    trainer = Trainer(backend, config, model, residual, collocation_points=points, log_every=1)

    history = trainer.train()

    assert config.model.arch == "field_lnn"
    assert len(history.total_loss) == 1
    assert np.isfinite(history.total_loss).all()
    assert set(history.terms) == {"pde"}


def test_auto_optimizer_rejects_structured_field_shape_for_scalar_architectures():
    domain = DomainSpec(spatial_dims=2, bounds=[(0.0, 1.0), (0.0, 1.0)])

    # pinn, fno, deeponet and spectral_element take field_shape as flat output channels ...
    assert ProblemSpec(
        pde_name="poisson", domain=domain, model_arch="pinn", field_shape=(2, 2),
    ).field_shape == (2, 2)
    # ... only the scalar-output hnn / lnn models reject it.
    for arch in ("hnn", "lnn"):
        with pytest.raises(ValueError, match="scalar-output"):
            ProblemSpec(
                pde_name="poisson", domain=domain, model_arch=arch, field_shape=(2, 2),
            )