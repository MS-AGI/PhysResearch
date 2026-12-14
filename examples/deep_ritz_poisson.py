"""Solve -Delta u = f on a unit square with the Deep Ritz method.

The manufactured solution is u(x,y) = sin(pi*x) sin(pi*y), with zero
Dirichlet data and f = 2*pi**2*u, so the exact minimum energy is -pi**2/4.
The boundary condition is enforced exactly with u = x(1-x)y(1-y) N(x,y); a soft
penalty lets the optimiser lower the energy below its true minimum by violating
the boundary. The energy integral uses a midpoint grid (deterministic quadrature),
so there is no Monte Carlo noise for a large network to overfit.

Network, learning rate, batch size and budget come from the hardware-aware
AutoOptimizer plan (examples/_common.py). Run from the repository root:

    python examples/deep_ritz_poisson.py
"""
from __future__ import annotations

import math

import numpy as np
import torch

from _common import report_result, MAX_EPOCHS, TARGET_LOSS, auto_setup, rel_l2
from physai.core.auto_optimizer import DomainSpec, ProblemSpec
from physai.models import DeepRitz, DeepRitzTrainer, poisson_energy_density
from physai.models.pinn import DirichletConstraint


def main() -> None:
    domain = DomainSpec(spatial_dims=2, bounds=[(0.0, 1.0), (0.0, 1.0)])
    spec = ProblemSpec(
        pde_name="poisson", domain=domain, model_arch="deep_ritz", backend_name="torch",
        target_loss=TARGET_LOSS, max_epochs=MAX_EPOCHS,
    )
    backend, config, dtype = auto_setup(spec)  # all hyper-parameters are auto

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

    # Midpoint grid with about the planned number of interior points (at least 128 x 128).
    n_side = max(128, math.isqrt(config.training.n_collocation) + 1)
    mid = (np.arange(n_side) + 0.5) / n_side
    gx, gy = np.meshgrid(mid, mid, indexing="ij")
    interior = np.stack((gx.ravel(), gy.ravel()), axis=-1).astype(dtype)

    def source(points: torch.Tensor) -> torch.Tensor:
        x, y = points[:, 0], points[:, 1]
        return 2.0 * np.pi**2 * torch.sin(np.pi * x) * torch.sin(np.pi * y)

    trainer = DeepRitzTrainer(
        model,
        poisson_energy_density(backend, source),
        interior,
        domain_volume=1.0,
        batch_size=config.training.batch_size,
        lr=config.training.learning_rate,
        log_every=500,
        seed=31,
    )
    history = trainer.train(epochs=spec.max_epochs)

    axis = np.linspace(0.0, 1.0, 81, dtype=dtype)
    xx, yy = np.meshgrid(axis, axis, indexing="ij")
    grid = backend.tensor(np.stack((xx.ravel(), yy.ravel()), axis=-1))
    with torch.no_grad():
        predicted = model.model_fn(grid).cpu().numpy().reshape(xx.shape)
    exact = np.sin(np.pi * xx) * np.sin(np.pi * yy)
    print(f"Exact energy:           {-math.pi**2 / 4:.6e}")
    print(f"Final energy objective: {history.total_loss[-1]:.6e}")
    print(f"Relative L2 error on evaluation grid: {rel_l2(predicted, exact):.4%}")
    report_result(history.total_loss[-1], rel_l2(predicted, exact), exact_energy=-math.pi**2 / 4)


if __name__ == "__main__":
    main()