"""Train an HNN and a SympNet on the one-dimensional harmonic oscillator.

The reference system has canonical state ``z = [q, p]`` and Hamiltonian
``H = (q**2 + p**2) / 2``. Therefore ``q_dot = p`` and ``p_dot = -q``.

Run from the repository root with:

    python examples/hamiltonian_dynamics.py

Plots are saved to example_outputs/hamiltonian_dynamics/.
"""
from __future__ import annotations

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch

from physresearch import apply_precision
from physresearch.backends import get_backend
from physresearch.core.auto_optimizer import AutoOptimizer
from physresearch.visualization import plot_loss_history, plot_solution_1d
from physresearch.core.auto_optimizer import DomainSpec, ProblemSpec
from physresearch.models import HNN, SympNet, SympNetTrainer
from physresearch.trainer import Trainer

TARGET_LOSS = 1e-6
MAX_EPOCHS = 2000
OUT_DIR = Path("example_outputs") / "hamiltonian_dynamics"  # where the plots are written


def auto_setup(spec, backend_name="torch"):
    """Return (backend, config, numpy dtype), with AutoOptimizer planning for this machine."""
    backend = get_backend(backend_name)
    config = AutoOptimizer(backend, verbose=True, hardware="auto").analyse(spec)
    apply_precision(backend, config.training.dtype)  # before any model / point creation
    return backend, config, np.float64 if config.training.dtype == "float64" else np.float32


def report_result(loss, rel_err=None, **extra):
    """Print the one machine-readable line that the CI summary parses."""
    record = {"loss": float(loss), "rel_err": None if rel_err is None else float(rel_err)}
    record.update({key: float(value) for key, value in extra.items()})
    print("PHYSRESEARCH_RESULT " + json.dumps(record), flush=True)


def save_figure(fig, name):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    rng = np.random.default_rng(17)

    # HNN learns H(z) through its canonical gradient, using observed vector
    # fields as supervised data in the normal Trainer/TrainingHistory path.
    states_f64 = rng.uniform(-1.5, 1.5, size=(2048, 2))
    problem = ProblemSpec(
        pde_name="hamiltonian",
        domain=DomainSpec(spatial_dims=2, bounds=[(-1.5, 1.5), (-1.5, 1.5)]),
        model_arch="hnn",
        backend_name="torch",
        target_loss=TARGET_LOSS, max_epochs=MAX_EPOCHS,
    )
    backend, config, dtype = auto_setup(problem)  # all hyper-parameters are auto
    states = states_f64.astype(dtype)
    vector_fields = np.stack([states[:, 1], -states[:, 0]], axis=-1)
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
        log_every=250,
    )
    hnn_history = hnn_trainer.train()
    print(f"HNN final vector-field loss: {hnn_history.total_loss[-1]:.4e}")

    # SympNet learns the exact fixed-step flow map. The oscillator's map is
    # a phase-space rotation by dt, which is symplectic and energy-preserving.
    dt, n_trajectories, n_times = 0.05, 32, 41
    trajectories = np.empty((n_trajectories, n_times, 2), dtype=dtype)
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
    flow_history = flow_trainer.train(MAX_EPOCHS, log_every=250)
    print(f"SympNet final multi-step loss: {flow_history.total_loss[-1]:.4e}")
    print(f"SympNet symplectic residual: {sympnet.symplectic_residual([0.4, -0.7]):.3e}")
    save_figure(plot_loss_history(hnn_history)[0], "hnn_loss.png")
    save_figure(plot_loss_history(flow_history)[0], "sympnet_loss.png")
    n_steps = 250
    path = np.asarray(flow_trainer.rollout(np.array([[0.8, 0.0]], dtype=dtype), n_steps)).reshape(-1, 2)
    times = dt * np.arange(n_steps + 1)
    for column, label, truth in ((0, "q", 0.8 * np.cos(times)), (1, "p", -0.8 * np.sin(times))):
        fig, _ = plot_solution_1d(times, path[:, column], truth, xlabel="t", ylabel=label,
                                  title=f"SympNet rollout: {label}(t)")
        save_figure(fig, f"rollout_{label}.png")
    report_result(
        hnn_history.total_loss[-1], None,
        sympnet_loss=flow_history.total_loss[-1],
        symplectic_residual=sympnet.symplectic_residual([0.4, -0.7]),
    )


if __name__ == "__main__":
    main()
