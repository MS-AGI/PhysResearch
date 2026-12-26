"""Learn the antiderivative operator v -> u (u' = v, u(0) = 0) with a DeepONet.

Run:  python examples/deeponet_antiderivative.py [--backend torch|jax|tensorflow|paddle]

Training settings (learning rate, batch size, precision) come from AutoOptimizer.

Plots are saved to example_outputs/deeponet_antiderivative/.
"""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import argparse

import numpy as np

from physresearch import apply_precision
from physresearch.backends import get_backend
from physresearch.core.auto_optimizer import AutoOptimizer
from physresearch.visualization import plot_loss_history, plot_solution_1d
from physresearch import build_deeponet
from physresearch.core.auto_optimizer import DomainSpec, ProblemSpec
from physresearch.trainer import Trainer

OUT_DIR = Path("example_outputs") / "deeponet_antiderivative"  # where the plots are written


def auto_setup(spec, backend_name="torch"):
    """Return (backend, config, numpy dtype), with AutoOptimizer planning for this machine."""
    backend = get_backend(backend_name)
    config = AutoOptimizer(backend, verbose=True, hardware="auto").analyse(spec)
    apply_precision(backend, config.training.dtype)  # before any model / point creation
    return backend, config, np.float64 if config.training.dtype == "float64" else np.float32


def rel_l2(prediction, exact):
    prediction, exact = np.asarray(prediction, float), np.asarray(exact, float)
    return float(np.linalg.norm(prediction - exact) / (np.linalg.norm(exact) + 1e-300))


def report_result(loss, rel_err=None, **extra):
    """Print the one machine-readable line that the CI summary parses."""
    record = {"loss": float(loss), "rel_err": None if rel_err is None else float(rel_err)}
    record.update({key: float(value) for key, value in extra.items()})
    print("PHYSRESEARCH_RESULT " + json.dumps(record), flush=True)


def save_figure(fig, name):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / name, dpi=150, bbox_inches="tight")
    plt.close(fig)

N_SENSORS = 64


def make_data(n, x, seed, dtype):
    """Random sine series and their exact antiderivatives, each [n, len(x)]."""
    k = np.pi * np.arange(1, 5)
    a = np.random.default_rng(seed).normal(size=(n, 4)) / np.arange(1, 5)
    v = a @ np.sin(np.outer(k, x))
    u = (a / k) @ (1.0 - np.cos(np.outer(k, x)))
    return v.astype(dtype), u.astype(dtype)


def run(steps=2000, backend_name="torch"):
    # AutoOptimizer has no DeepONet architecture; the "fno" operator-learning spec
    # is used only to plan the training settings.
    spec = ProblemSpec(pde_name="heat", model_arch="fno", backend_name=backend_name,
                       domain=DomainSpec(spatial_dims=1, bounds=[(0.0, 1.0)]),
                       max_epochs=steps, target_loss=-1.0,
                       use_lbfgs_phase=False, loss_strategy="fixed")
    backend, config, dtype = auto_setup(spec, backend_name)
    backend.seed(0)
    x = np.linspace(0.0, 1.0, N_SENSORS)
    v, u = make_data(512, x, 0, dtype)
    v_test, u_test = make_data(128, x, 1, dtype)
    y = x[:, None].astype(dtype)
    model = build_deeponet(backend, N_SENSORS, 1)
    trainer = Trainer(backend, config, model, grid_inputs=backend.tensor(v),
                      grid_targets=backend.tensor(u[:, None, :]),
                      trunk_points=backend.tensor(y), log_every=500)
    history = trainer.train()
    pred = model.predict(v_test, y)[:, 0]
    save_figure(plot_loss_history(history)[0], "loss.png")

    fig, _ = plot_solution_1d(x, pred[0], u_test[0], title="DeepONet: antiderivative of a test input")
    save_figure(fig, "solution.png")
    return float(history.total_loss[-1]), rel_l2(pred, u_test)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="torch", choices=("torch", "jax", "tensorflow", "paddle"))
    final_loss, err = run(backend_name=parser.parse_args().backend)
    print(f"final loss: {final_loss:.3e}, test relative L2 error: {err:.3e}")
    report_result(final_loss, err)
