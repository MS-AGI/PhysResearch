"""Fit a Schwarzschild exterior with the Einstein vacuum field residual.

Run from the repository root with:

    python examples/schwarzschild_einstein_residual.py

Plots are saved to example_outputs/schwarzschild_einstein_residual/.
"""
from __future__ import annotations

import json
from pathlib import Path
import matplotlib.pyplot as plt
import argparse

import numpy as np

from physresearch import apply_precision
from physresearch.backends import get_backend
from physresearch.core.auto_optimizer import AutoOptimizer
from physresearch.visualization import plot_loss_history, plot_solution_1d
from physresearch.core.auto_optimizer import DomainSpec, ProblemSpec
from physresearch.core.pde_residual import build_residual
from physresearch.models.pinn import OutputScaler, build_pinn
from physresearch.trainer import Trainer

TARGET_LOSS = 1e-6
OUT_DIR = Path("example_outputs") / "schwarzschild_einstein_residual"  # where the plots are written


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


def schwarzschild_metric(points, schwarzschild_radius=1.0):
    """Exact isotropic-coordinate vacuum metric for coordinates [t, x, y, z]."""
    radius = np.linalg.norm(points[:, 1:4], axis=1)
    q = schwarzschild_radius / (4.0 * radius)
    lapse = (1.0 - q) / (1.0 + q)
    spatial = (1.0 + q) ** 4
    # Symmetric 4-metric order: tt, tx, ty, tz, xx, xy, xz, yy, yz, zz.
    metric = np.zeros((len(points), 10), dtype=np.float64)
    metric[:, 0] = -(lapse**2)
    metric[:, 4] = spatial
    metric[:, 7] = spatial
    metric[:, 9] = spatial
    return metric


LO, HI = 0.5, 1.5  # Cartesian box; isotropic radius spans ~0.87 to ~2.6 (horizon at rs/4 = 0.25).


def main(max_epochs=500):
    """Train the Einstein vacuum residual in a Schwarzschild exterior region."""
    # The box is close enough to the hole that the metric varies strongly (g_tt from
    # about -0.31 to -0.68), so a constant guess is a poor fit and the test is meaningful.
    domain = DomainSpec(spatial_dims=3, bounds=[(LO, HI)] * 3, time_domain=(0.0, 0.1))
    # The Einstein residual needs a large tensor Jacobian per collocation point, so its cost is
    # dominated by compute, not memory: the point count and epoch budget are capped here. Network,
    # learning rate, schedule, L-BFGS and precision still come from the hardware-aware plan.
    spec = ProblemSpec(
        pde_name="einstein_field", model_arch="pinn", domain=domain, backend_name="torch",
        n_collocation=32, n_bc_points=0, max_epochs=max_epochs, target_loss=TARGET_LOSS,
    )
    backend, config, dtype = auto_setup(spec)
    model = build_pinn(
        backend, n_input=4, n_output=10,
        hidden_sizes=config.model.layer_sizes[1:-1],
        activation=config.model.activation,
        use_residual=config.model.use_residual,
        output_scaler=OutputScaler(
            backend,
            [0.5, 0.1, 0.1, 0.1, 1.0, 0.1, 0.1, 1.0, 0.1, 1.0],
            # Minkowski start: network must learn the 1/r structure itself.
            [-1.0, 0, 0, 0, 1.0, 0, 0, 1.0, 0, 1.0],
        ),
    )
    # This residual computes a large tensor Jacobian; forward-mode sweeps are
    # substantially cheaper here than reverse-mode sweeps over each component.
    residual = build_residual("einstein_field", backend, diff_mode="forward")
    rng = np.random.default_rng(9)

    def sample_spacetime(n):
        xyz = rng.uniform(LO, HI, size=(n, 3))
        t = rng.uniform(0.0, 0.1, size=(n, 1))
        return np.concatenate([t, xyz], axis=1).astype(dtype)

    coll = sample_spacetime(32)
    data_points = sample_spacetime(1024)
    trainer = Trainer(
        backend, config, model, residual, collocation_points=backend.tensor(coll),
        data_points=backend.tensor(data_points),
        data_values=backend.tensor(schwarzschild_metric(data_points).astype(dtype)),
    )
    history = trainer.train()

    heldout = sample_spacetime(128)
    predicted = np.asarray(backend.to_numpy(model.model_fn(backend.tensor(heldout))))
    expected = schwarzschild_metric(heldout)
    relative_l2 = float(
        np.linalg.norm(predicted - expected)
        / (np.linalg.norm(expected) + 1e-12)
    )
    # Sanity baseline: how well does the best constant metric do on the same points?
    train_mean = schwarzschild_metric(data_points).mean(axis=0)
    baseline = float(
        np.linalg.norm(np.tile(train_mean, (len(expected), 1)) - expected)
        / (np.linalg.norm(expected) + 1e-12)
    )
    print(f"Final total loss: {history.total_loss[-1]:.3e}")
    print(f"Held-out metric relative L2 error: {relative_l2:.3e}")
    report_result(history.total_loss[-1], relative_l2, constant_baseline=baseline)
    print(f"Constant-metric baseline error:    {baseline:.3e} (the model should beat this)")
    save_figure(plot_loss_history(history)[0], "loss.png")

    # g_tt and g_xx along x at y = z = 1, t = 0.05.
    x = np.linspace(LO, HI, 200)
    line = np.column_stack([np.full(x.size, 0.05), x, np.ones(x.size), np.ones(x.size)]).astype(dtype)
    fitted = np.asarray(backend.to_numpy(model.model_fn(backend.tensor(line))))
    truth = schwarzschild_metric(line)
    for column, label in ((0, "g_tt"), (4, "g_xx")):
        fig, _ = plot_solution_1d(x, fitted[:, column], truth[:, column], ylabel=label,
                                  title=f"Schwarzschild {label}")
        save_figure(fig, f"{label}.png")
    return trainer, history, relative_l2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-epochs", type=int, default=500)
    main(max_epochs=parser.parse_args().max_epochs)
