"""Benchmark HNN and SympNet training on the harmonic oscillator."""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from physresearch.backends.torch_backend import TorchBackend
from physresearch.core.auto_optimizer import AutoOptimizer, DomainSpec, ProblemSpec
from physresearch.models import HNN, SympNet, SympNetTrainer
from physresearch.trainer import Trainer


def run(steps: int, seed: int = 17) -> tuple[float, ...]:
    backend = TorchBackend()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    states = rng.uniform(-1.5, 1.5, size=(2048, 2)).astype(np.float32)
    vector_fields = np.stack((states[:, 1], -states[:, 0]), axis=-1)
    permutation = rng.permutation(len(states))
    train_ids, validation_ids = permutation[256:], permutation[:256]
    problem = ProblemSpec(
        pde_name="hamiltonian",
        domain=DomainSpec(spatial_dims=2, bounds=[(-1.5, 1.5), (-1.5, 1.5)]),
        model_arch="hnn",
        backend_name="torch",
        max_epochs=steps,
        target_loss=-1.0,
        use_lbfgs_phase=False,
    )
    config = AutoOptimizer(backend, verbose=False, hardware="auto").analyse(problem)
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

    dt, n_trajectories, n_times = 0.05, 32, 41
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
        batch_size=128,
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
    # Accuracy of the learned flow: 200 steps (t = 10) against the exact rotation.
    z0 = np.array([[0.4, -0.7]], dtype=np.float32)
    z = backend.tensor(z0)
    with torch.no_grad():
        rollout = [z]
        for _ in range(200):
            rollout.append(sympnet.forward(rollout[-1]))
    path = torch.cat(rollout).cpu().numpy()
    angle = dt * np.arange(201)
    exact = np.stack(
        (z0[0, 0] * np.cos(angle) + z0[0, 1] * np.sin(angle),
         -z0[0, 0] * np.sin(angle) + z0[0, 1] * np.cos(angle)),
        axis=-1,
    )
    rollout_error = float(np.linalg.norm(path - exact) / np.linalg.norm(exact))
    energy = 0.5 * np.sum(path**2, axis=-1)
    energy_drift = float(np.max(np.abs(energy - energy[0])) / energy[0])

    return (
        rollout_error,
        energy_drift,
        hnn_elapsed,
        validation_loss,
        sympnet_elapsed,
        residual,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=3500)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("--steps must be positive")

    rollout_error, energy_drift, hnn_elapsed, hnn_validation_loss, sympnet_elapsed, symplectic_residual = run(
        args.steps, args.seed
    )
    if args.steps >= 3500 and (hnn_validation_loss > 1e-4 or rollout_error > 0.065):
        raise RuntimeError(
            f"Accuracy check failed: HNN loss {hnn_validation_loss:.3g}, rollout error {rollout_error:.3g}."
        )
    print(
        f"backend=torch workload=hamiltonian-oscillator steps_per_model={args.steps} "
        f"hnn_seconds={hnn_elapsed:.3f} "
        f"hnn_steps_per_second={args.steps / hnn_elapsed:.2f} "
        f"hnn_validation_loss={hnn_validation_loss:.6g} "
        f"sympnet_seconds={sympnet_elapsed:.3f} "
        f"sympnet_steps_per_second={args.steps / sympnet_elapsed:.2f} "
        f"symplectic_residual={symplectic_residual:.6g} "
        f"rollout_relative_l2={rollout_error:.6g} energy_drift={energy_drift:.6g} seed={args.seed}"
    )


if __name__ == "__main__":
    main()