"""Benchmark 3500-step Deep Ritz training on a manufactured Poisson solution."""
from __future__ import annotations

import argparse
import math
import time

import numpy as np
import torch

from physresearch.backends.torch_backend import TorchBackend
from physresearch.core.auto_optimizer import AutoOptimizer, DomainSpec, ProblemSpec
from physresearch.models import DeepRitz, DeepRitzTrainer, poisson_energy_density
from physresearch.models.pinn import DirichletConstraint


def run(steps: int, seed: int = 27) -> tuple[float, float, float]:
    backend = TorchBackend()
    torch.manual_seed(seed)
    domain = DomainSpec(spatial_dims=2, bounds=[(0.0, 1.0), (0.0, 1.0)])
    spec = ProblemSpec(
        pde_name="poisson",
        domain=domain,
        model_arch="deep_ritz",
        backend_name="torch",
        max_epochs=steps,
        target_loss=-1.0,
        use_lbfgs_phase=False,
    )
    config = AutoOptimizer(backend, verbose=False, hardware="auto").analyse(spec)
    model = DeepRitz(
        backend,
        config.model.layer_sizes,
        activation=config.model.activation,
        use_residual=config.model.use_residual,
        # u = x(1-x)y(1-y) N(x,y): zero Dirichlet data holds exactly, no penalty.
        constraint=DirichletConstraint(
            distance_fn=lambda p: p[..., 0] * (1.0 - p[..., 0]) * p[..., 1] * (1.0 - p[..., 1]),
            boundary_fn=lambda p: torch.zeros_like(p[..., :1]),
        ),
    )

    # Midpoint grid (deterministic quadrature), at least 128 x 128.
    n_side = max(128, math.isqrt(config.training.n_collocation) + 1)
    mid = (np.arange(n_side) + 0.5) / n_side
    gx, gy = np.meshgrid(mid, mid, indexing="ij")
    interior = np.stack((gx.ravel(), gy.ravel()), axis=-1).astype(np.float32)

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
        log_every=steps + 1,
        seed=31,
    )
    started = time.perf_counter()
    history = trainer.train(epochs=steps)
    elapsed = time.perf_counter() - started
    if len(history.total_loss) != steps or not np.isfinite(history.total_loss[-1]):
        raise RuntimeError(f"Deep Ritz benchmark did not complete {steps} finite-loss steps.")

    axis = np.linspace(0.0, 1.0, 81, dtype=np.float32)
    xx, yy = np.meshgrid(axis, axis, indexing="ij")
    grid = backend.tensor(np.stack((xx.ravel(), yy.ravel()), axis=-1))
    with torch.no_grad():
        predicted = model.model_fn(grid).cpu().numpy().reshape(xx.shape)
    exact = np.sin(np.pi * xx) * np.sin(np.pi * yy)
    relative_l2 = float(np.linalg.norm(predicted - exact) / np.linalg.norm(exact))
    if not np.isfinite(relative_l2):
        raise RuntimeError("Deep Ritz evaluation produced a non-finite relative L2 error.")
    return elapsed, float(history.total_loss[-1]), relative_l2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=3500)
    parser.add_argument("--seed", type=int, default=27)
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("--steps must be positive")

    elapsed, final_energy, relative_l2 = run(args.steps, args.seed)
    if args.steps >= 3500 and relative_l2 > 0.05:
        raise RuntimeError(f"Deep Ritz relative L2 error {relative_l2:.3g} exceeds 0.05.")
    print(
        f"backend=torch workload=deep-ritz-poisson steps={args.steps} "
        f"seconds={elapsed:.3f} steps_per_second={args.steps / elapsed:.2f} "
        f"final_energy={final_energy:.6g} exact_energy={-np.pi**2 / 4:.6g} seed={args.seed} relative_l2={relative_l2:.6g}"
    )


if __name__ == "__main__":
    main()