"""Benchmark HNN and SympNet training on the harmonic oscillator."""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from physai.backends.torch_backend import TorchBackend
from physai.core.auto_optimizer import AutoOptimizer, DomainSpec, ProblemSpec
from physai.models import HNN, SympNet, SympNetTrainer
from physai.trainer import Trainer


def run(steps: int) -> tuple[float, float, float, float]:
    backend = TorchBackend()
    rng = np.random.default_rng(17)
    torch.manual_seed(17)

    states = rng.uniform(-1.5, 1.5, size=(256, 2)).astype(np.float32)
    vector_fields = np.stack((states[:, 1], -states[:, 0]), axis=-1)
    permutation = rng.permutation(len(states))
    train_ids, validation_ids = permutation[32:], permutation[:32]
    problem = ProblemSpec(
        pde_name="hamiltonian",
        domain=DomainSpec(spatial_dims=2, bounds=[(-1.5, 1.5), (-1.5, 1.5)]),
        model_arch="hnn",
        backend_name="torch",
        max_epochs=steps,
        target_loss=-1.0,
        use_lbfgs_phase=False,
    )
    config = AutoOptimizer(backend, verbose=False).analyse(problem)
    hnn = HNN(
        backend,
        config.model.layer_sizes,
        activation=config.model.activation,
        use_residual=config.model.use_residual,
    )
    hnn_trainer = Trainer(
        backend,
        config,
        hnn,
        data_points=backend.tensor(states[train_ids]),
        data_values=backend.tensor(vector_fields[train_ids]),
        val_points=backend.tensor(states[validation_ids]),
        val_values=backend.tensor(vector_fields[validation_ids]),
        log_every=steps + 1,
    )

    hnn_started = time.perf_counter()
    hnn_history = hnn_trainer.train()
    hnn_elapsed = time.perf_counter() - hnn_started
    if len(hnn_history.total_loss) != steps or not np.isfinite(hnn_history.total_loss[-1]):
        raise RuntimeError(f"HNN benchmark did not complete {steps} finite-loss steps.")
    with torch.no_grad():
        validation_prediction = hnn.model_fn(backend.tensor(states[validation_ids]))
        validation_target = backend.tensor(vector_fields[validation_ids])
        validation_loss = float(
            torch.mean((validation_prediction - validation_target) ** 2).item()
        )

    dt, n_trajectories, n_times = 0.05, 16, 21
    trajectories = np.empty((n_trajectories, n_times, 2), dtype=np.float32)
    trajectories[:, 0, :] = rng.uniform(-1.0, 1.0, size=(n_trajectories, 2))
    cosine, sine = np.cos(dt), np.sin(dt)
    for index in range(n_times - 1):
        q, p = trajectories[:, index, 0], trajectories[:, index, 1]
        trajectories[:, index + 1, 0] = cosine * q + sine * p
        trajectories[:, index + 1, 1] = -sine * q + cosine * p

    sympnet = SympNet(backend, dim=1, kind="G", n_layers=6, width=32, seed=19)

    def hamiltonian(z: torch.Tensor) -> torch.Tensor:
        return 0.5 * torch.sum(z.square(), dim=-1)

    flow_trainer = SympNetTrainer(
        sympnet,
        trajectories=trajectories,
        rollout_steps=3,
        hamiltonian=hamiltonian,
        energy_weight=0.01,
        val_fraction=0.2,
        seed=23,
    )
    sympnet_started = time.perf_counter()
    flow_history = flow_trainer.train(steps, log_every=steps + 1)
    sympnet_elapsed = time.perf_counter() - sympnet_started
    if len(flow_history.total_loss) != steps or not np.isfinite(flow_history.total_loss[-1]):
        raise RuntimeError(f"SympNet benchmark did not complete {steps} finite-loss steps.")

    residual = sympnet.symplectic_residual([0.4, -0.7])
    if not np.isfinite(validation_loss) or not np.isfinite(residual):
        raise RuntimeError("Hamiltonian benchmark evaluation produced non-finite metrics.")
    return (
        hnn_elapsed,
        validation_loss,
        sympnet_elapsed,
        residual,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=3500)
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("--steps must be positive")

    hnn_elapsed, hnn_validation_loss, sympnet_elapsed, symplectic_residual = run(
        args.steps
    )
    print(
        f"backend=torch workload=hamiltonian-oscillator steps_per_model={args.steps} "
        f"hnn_seconds={hnn_elapsed:.3f} "
        f"hnn_steps_per_second={args.steps / hnn_elapsed:.2f} "
        f"hnn_validation_loss={hnn_validation_loss:.6g} "
        f"sympnet_seconds={sympnet_elapsed:.3f} "
        f"sympnet_steps_per_second={args.steps / sympnet_elapsed:.2f} "
        f"symplectic_residual={symplectic_residual:.6g}"
    )


if __name__ == "__main__":
    main()
