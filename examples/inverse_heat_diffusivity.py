"""Recover heat diffusivity from synthetic temperature observations.

Run from the repository root. Runtime depends on your hardware:

    python examples/inverse_heat_diffusivity.py
"""
from __future__ import annotations

import argparse
import math
from dataclasses import replace

import numpy as np

from _common import report_result, TARGET_LOSS, auto_setup, uniform_points
from physai.core.auto_optimizer import DomainSpec, ProblemSpec
from physai.core.inverse import TrainableCoefficient
from physai.core.pde_residual import HeatResidual
from physai.models.pinn import build_pinn
from physai.trainer import Trainer


INVERSE_EPOCHS = 3000


def main(max_epochs=INVERSE_EPOCHS) -> None:
    if max_epochs < 1:
        raise ValueError("max_epochs must be positive")
    rng = np.random.default_rng(42)
    alpha_true = 0.3
    alpha_initial = 0.1

    domain = DomainSpec(spatial_dims=1, bounds=[(0.0, 1.0)], time_domain=(0.0, 1.0))
    # Setup that identified alpha to 0.2975 (true 0.3) in earlier CI runs, now with the planned
    # L-BFGS phase left on to polish the estimate. The diffusivity is learned in log space with
    # the shared Adam rate, so the AutoOptimizer rate (~9e-4) moves it too slowly from 0.1 to 0.3
    # (needs |dlog alpha| = 1.1); a larger rate fixes that. A Fourier-feature network and enough
    # collocation points keep the PINN from satisfying the PDE only at the sampled points.
    spec = ProblemSpec(
        pde_name="heat", domain=domain, model_arch="pinn", backend_name="torch",
        n_collocation=2048, n_bc_points=16, target_loss=TARGET_LOSS, max_epochs=max_epochs,
    )
    backend, config, dtype = auto_setup(spec, verbose=False)
    config = replace(config, training=replace(config.training, learning_rate=2e-3))
    model = build_pinn(backend, n_input=2, n_output=1, hidden_sizes=(64, 64, 64), use_fourier=True)

    collocation = uniform_points(rng, [(0, 1), (0, 1)], 2048, dtype)
    observations = uniform_points(rng, [(0, 1), (0, 1)], 512, dtype)
    observed_values = (
        np.exp(-alpha_true * math.pi**2 * observations[:, 1:2])
        * np.sin(math.pi * observations[:, 0:1])
    ).astype(dtype)
    initial_points = np.column_stack((
        np.linspace(0.0, 1.0, 64, dtype=dtype),
        np.zeros(64, dtype=dtype),
    ))
    initial_values = np.sin(math.pi * initial_points[:, 0:1]).astype(dtype)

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
        coefficient_lr_scale=1.0,  # keep the 2e-3 shared rate that worked; the library default is 3x
        log_every=1000,
    )
    history = trainer.train()
    print(f"True diffusivity:      {alpha_true:.4f}")
    print(f"Initial guess:         {alpha_initial:.4f}")
    estimate = trainer.coefficients["alpha"]
    print(f"Estimated diffusivity: {estimate:.6f}")
    print(f"Relative error:        {abs(estimate - alpha_true) / alpha_true:.3e}")
    print(f"Final total loss:      {history.total_loss[-1]:.3e}")
    report_result(history.total_loss[-1], abs(estimate - alpha_true) / alpha_true, alpha=estimate)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-epochs", type=int, default=INVERSE_EPOCHS)
    args = parser.parse_args()
    if args.max_epochs < 1:
        parser.error("--max-epochs must be positive")
    main(max_epochs=args.max_epochs)