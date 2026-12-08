"""Recover heat diffusivity from synthetic temperature observations.

Run from the repository root. Runtime depends on your hardware:

    python examples/inverse_heat_diffusivity.py
"""
from __future__ import annotations

import argparse
import math
from dataclasses import replace

import numpy as np

from physai.backends.torch_backend import TorchBackend
from physai.core.auto_optimizer import AutoOptimizer, DomainSpec, ProblemSpec
from physai.core.inverse import TrainableCoefficient
from physai.core.pde_residual import HeatResidual
from physai.models.pinn import build_pinn
from physai.trainer import Trainer


def main(max_epochs: int = 5000) -> None:
    if max_epochs < 1:
        raise ValueError("max_epochs must be positive")
    backend = TorchBackend()
    rng = np.random.default_rng(42)
    alpha_true = 0.3
    alpha_initial = 0.1

    domain = DomainSpec(spatial_dims=1, bounds=[(0.0, 1.0)], time_domain=(0.0, 1.0))
    spec = ProblemSpec(
        pde_name="heat",
        domain=domain,
        model_arch="pinn",
        backend_name="torch",
        n_collocation=2048,
        n_bc_points=16,
        max_epochs=max_epochs,
        use_lbfgs_phase=False,
    )
    config = AutoOptimizer(backend, verbose=False).analyse(spec)
    # The coefficient is learned in log space, so it moves slowly at the default
    # AutoOptimizer rate (~9e-4); a larger rate lets alpha travel from 0.1 to 0.3.
    config = replace(config, training=replace(config.training, learning_rate=2e-3))
    # A Fourier-feature network can represent the data well, but only enough
    # collocation points keep it from satisfying the PDE at the sampled points
    # while violating it in between (which leaves alpha unidentified).
    model = build_pinn(backend, n_input=2, n_output=1, hidden_sizes=(64, 64, 64), use_fourier=True)

    collocation = rng.uniform(0.0, 1.0, size=(2048, 2)).astype(np.float32)
    observations = rng.uniform(0.0, 1.0, size=(128, 2)).astype(np.float32)
    observed_values = (
        np.exp(-alpha_true * math.pi**2 * observations[:, 1:2])
        * np.sin(math.pi * observations[:, 0:1])
    ).astype(np.float32)
    initial_points = np.column_stack((
        np.linspace(0.0, 1.0, 32, dtype=np.float32),
        np.zeros(32, dtype=np.float32),
    ))
    initial_values = np.sin(math.pi * initial_points[:, 0:1]).astype(np.float32)

    trainer = Trainer(
        backend,
        config,
        model,
        HeatResidual(backend, alpha=alpha_initial),
        collocation_points=backend.tensor(collocation),
        ic_points=backend.tensor(initial_points),
        ic_values=backend.tensor(initial_values),
        data_points=backend.tensor(observations),
        data_values=backend.tensor(observed_values),
        trainable_coefficients=[
            TrainableCoefficient("alpha", alpha_initial, positive=True),
        ],
        callbacks=[],
        log_every=1000,
    )
    trainer.train()
    print(f"True diffusivity:      {alpha_true:.4f}")
    print(f"Initial guess:         {alpha_initial:.4f}")
    print(f"Estimated diffusivity: {trainer.coefficients['alpha']:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-epochs", type=int, default=5000)
    args = parser.parse_args()
    if args.max_epochs < 1:
        parser.error("--max-epochs must be positive")
    main(max_epochs=args.max_epochs)