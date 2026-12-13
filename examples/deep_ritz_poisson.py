"""Solve -Delta u = f on a unit square with the Deep Ritz method.

The manufactured solution is u(x,y) = sin(pi*x) sin(pi*y), with zero
Dirichlet data and f = 2*pi**2*u. The boundary condition is enforced exactly
with u = x(1-x)y(1-y) N(x,y); a soft boundary penalty lets the optimiser lower
the energy below its true minimum -pi**2/4 by violating the boundary, which is
what produced a ~16% error. Run from the repository root:

    python examples/deep_ritz_poisson.py
"""
from __future__ import annotations

import numpy as np
import torch

from physai.backends.torch_backend import TorchBackend
from physai.core.auto_optimizer import AutoOptimizer, DomainSpec, ProblemSpec
from physai.models import DeepRitz, DeepRitzTrainer, poisson_energy_density
from physai.models.pinn import DirichletConstraint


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
    constraint = DirichletConstraint(
        distance_fn=lambda p: p[..., 0] * (1.0 - p[..., 0]) * p[..., 1] * (1.0 - p[..., 1]),
        boundary_fn=lambda p: torch.zeros_like(p[..., :1]),
    )
    model = DeepRitz(
        backend,
        config.model.layer_sizes,
        activation=config.model.activation,
        use_residual=config.model.use_residual,
        constraint=constraint,
    )

    interior = rng.uniform(0.0, 1.0, size=(2048, 2)).astype(np.float32)
    def source(points: torch.Tensor) -> torch.Tensor:
        x, y = points[:, 0], points[:, 1]
        return 2.0 * np.pi**2 * torch.sin(np.pi * x) * torch.sin(np.pi * y)

    trainer = DeepRitzTrainer(
        model,
        poisson_energy_density(backend, source),
        interior,
        domain_volume=1.0,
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
    print(f"Exact energy: {-np.pi**2 / 4:.6e}")
    print(f"Final energy objective: {history.total_loss[-1]:.6e}")
    print(f"Relative L2 error on evaluation grid: {relative_l2:.4%}")


if __name__ == "__main__":
    main()