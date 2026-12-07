"""Train an HNN and a SympNet on the one-dimensional harmonic oscillator.

The reference system has canonical state ``z = [q, p]`` and Hamiltonian
``H = (q**2 + p**2) / 2``. Therefore ``q_dot = p`` and ``p_dot = -q``.

Run from the repository root with:

    python examples/hamiltonian_dynamics.py
"""
from __future__ import annotations

import numpy as np
import torch

from physai.backends.torch_backend import TorchBackend
from physai.core.auto_optimizer import AutoOptimizer, DomainSpec, ProblemSpec
from physai.models import HNN, SympNet, SympNetTrainer
from physai.trainer import Trainer


def main() -> None:
    backend = TorchBackend()
    rng = np.random.default_rng(17)

    # HNN learns H(z) through its canonical gradient, using observed vector
    # fields as supervised data in the normal Trainer/TrainingHistory path.
    states = rng.uniform(-1.5, 1.5, size=(256, 2)).astype(np.float32)
    vector_fields = np.stack([states[:, 1], -states[:, 0]], axis=-1)
    problem = ProblemSpec(
        pde_name="hamiltonian",
        domain=DomainSpec(spatial_dims=2, bounds=[(-1.5, 1.5), (-1.5, 1.5)]),
        model_arch="hnn",
        backend_name="torch",
        max_epochs=300,
        target_loss=1e-5,
        use_lbfgs_phase=False,
    )
    config = AutoOptimizer(backend, verbose=True).analyse(problem)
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
        data_points=backend.tensor(states),
        data_values=backend.tensor(vector_fields),
        log_every=50,
    )
    hnn_history = hnn_trainer.train()
    print(f"HNN final vector-field loss: {hnn_history.total_loss[-1]:.4e}")

    # SympNet learns the exact fixed-step flow map. The oscillator's map is
    # a phase-space rotation by dt, which is symplectic and energy-preserving.
    dt, n_trajectories, n_times = 0.05, 32, 41
    trajectories = np.empty((n_trajectories, n_times, 2), dtype=np.float32)
    trajectories[:, 0, :] = rng.uniform(-1.0, 1.0, size=(n_trajectories, 2))
    cosine, sine = np.cos(dt), np.sin(dt)
    for index in range(n_times - 1):
        q, p = trajectories[:, index, 0], trajectories[:, index, 1]
        trajectories[:, index + 1, 0] = cosine * q + sine * p
        trajectories[:, index + 1, 1] = -sine * q + cosine * p

    sympnet = SympNet(backend, dim=1, kind="G", n_layers=6, width=32, seed=19)
    hamiltonian = lambda z: 0.5 * torch.sum(z.square(), dim=-1)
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
    flow_history = flow_trainer.train(300, log_every=50)
    print(f"SympNet final multi-step loss: {flow_history.total_loss[-1]:.4e}")
    print(f"SympNet symplectic residual: {sympnet.symplectic_residual([0.4, -0.7]):.3e}")


if __name__ == "__main__":
    main()
