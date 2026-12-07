"""Solve -Delta u = f on a unit square with the Deep Ritz method.

The manufactured solution is u(x,y) = sin(pi*x) sin(pi*y), with zero
Dirichlet data and f = 2*pi**2*u. Run from the repository root:

    python examples/deep_ritz_poisson.py
"""
from __future__ import annotations

import numpy as np
import torch

from physai.backends.torch_backend import TorchBackend
from physai.core.auto_optimizer import AutoOptimizer, DomainSpec, ProblemSpec
from physai.models import DeepRitz, DeepRitzTrainer, poisson_energy_density


def main() -> None:
    backend = TorchBackend()
    rng = np.random.default_rng(27)
    domain = DomainSpec(spatial_dims=2, bounds=[(0.0, 1.0), (0.0, 1.0)])
    spec = ProblemSpec(
        pde_name="poisson",
        domain=domain,
        model_arch="deep_ritz",
        backend_name="torch",
        max_epochs=1500,
        use_lbfgs_phase=False,
    )
    config = AutoOptimizer(backend, verbose=False).analyse(spec)
    model = DeepRitz(
        backend,
        config.model.layer_sizes,
        activation=config.model.activation,
        use_residual=config.model.use_residual,
    )

    interior = rng.uniform(0.0, 1.0, size=(2048, 2)).astype(np.float32)
    edge_count = 128
    edge_t = rng.uniform(0.0, 1.0, size=(edge_count, 1))
    zeros = np.zeros_like(edge_t)
    ones = np.ones_like(edge_t)
    boundary = np.concatenate((
        np.concatenate((zeros, edge_t), axis=1),
        np.concatenate((ones, edge_t), axis=1),
        np.concatenate((edge_t, zeros), axis=1),
        np.concatenate((edge_t, ones), axis=1),
    ), axis=0).astype(np.float32)
    boundary_values = np.zeros((len(boundary), 1), dtype=np.float32)

    def source(points: torch.Tensor) -> torch.Tensor:
        x, y = points[:, 0], points[:, 1]
        return 2.0 * np.pi**2 * torch.sin(np.pi * x) * torch.sin(np.pi * y)

    trainer = DeepRitzTrainer(
        model,
        poisson_energy_density(backend, source),
        interior,
        domain_volume=1.0,
        boundary_points=boundary,
        boundary_values=boundary_values,
        boundary_weight=100.0,
        batch_size=512,
        lr=1e-3,
        log_every=100,
        seed=31,
    )
    history = trainer.train(epochs=spec.max_epochs)

    axis = np.linspace(0.0, 1.0, 81, dtype=np.float32)
    xx, yy = np.meshgrid(axis, axis, indexing="ij")
    grid = torch.tensor(np.stack((xx.ravel(), yy.ravel()), axis=-1))
    with torch.no_grad():
        predicted = model.model_fn(grid).cpu().numpy().reshape(xx.shape)
    exact = np.sin(np.pi * xx) * np.sin(np.pi * yy)
    relative_l2 = np.linalg.norm(predicted - exact) / np.linalg.norm(exact)
    print(f"Final energy objective: {history.total_loss[-1]:.6e}")
    print(f"Relative L2 error on evaluation grid: {relative_l2:.4%}")


if __name__ == "__main__":
    main()
