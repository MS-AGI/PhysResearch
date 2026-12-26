"""Solve u'(t) = -int_0^t u(s) ds, u(0) = 1 (exact: cos t) with a PINN.

The classical solver runs alongside as an independent reference.
Run:  python examples/volterra_integro_differential.py [--backend torch|jax|tensorflow|paddle]

Network, point counts and training settings come from AutoOptimizer.

Plots are saved to example_outputs/volterra_integro_differential/.
"""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import argparse

import numpy as np

from physresearch import apply_precision
from physresearch.backends import get_backend
from physresearch.core.auto_optimizer import AutoOptimizer
from physresearch.models.pinn import PINN
from physresearch.visualization import plot_loss_history, plot_solution_1d
from physresearch.core.auto_optimizer import DomainSpec, ProblemSpec
from physresearch.integro import IntegroDifferentialResidual, solve_volterra_ide
from physresearch.trainer import Trainer

OUT_DIR = Path("example_outputs") / "volterra_integro_differential"  # where the plots are written


def auto_setup(spec, backend_name="torch"):
    """Return (backend, config, numpy dtype), with AutoOptimizer planning for this machine."""
    backend = get_backend(backend_name)
    config = AutoOptimizer(backend, verbose=True, hardware="auto").analyse(spec)
    apply_precision(backend, config.training.dtype)  # before any model / point creation
    return backend, config, np.float64 if config.training.dtype == "float64" else np.float32


def pinn_from_config(backend, config):
    """PINN with exactly the architecture AutoOptimizer chose."""
    return PINN(backend, layer_sizes=config.model.layer_sizes, activation=config.model.activation,
                use_residual=config.model.use_residual)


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

T_END = 3.0


def run(steps=3000, backend_name="torch"):
    # t is the only input column, so it is declared as the single axis of the domain
    spec = ProblemSpec(pde_name="integro_differential", model_arch="pinn", backend_name=backend_name,
                       domain=DomainSpec(spatial_dims=1, bounds=[(0.0, T_END)]),
                       max_epochs=steps, target_loss=-1.0)
    backend, config, dtype = auto_setup(spec, backend_name)
    backend.seed(0)
    model = pinn_from_config(backend, config)
    residual = IntegroDifferentialResidual(
        backend, lambda t, s, u: u, kind="volterra", lam=-1.0, n_quad=24
    )
    rng = np.random.default_rng(0)
    n = min(config.training.n_collocation, 512)  # a 1-D problem needs few points
    coll = rng.uniform(0.0, T_END, (n, 1)).astype(dtype)
    trainer = Trainer(backend, config, model, residual, collocation_points=backend.tensor(coll),
                      ic_points=backend.tensor(np.zeros((1, 1), dtype)),
                      ic_values=backend.tensor(np.ones((1, 1), dtype)), log_every=500)
    history = trainer.train()
    t = np.linspace(0.0, T_END, 200, dtype=dtype)[:, None]
    pred = np.asarray(backend.to_numpy(model.model_fn(backend.tensor(t)))).reshape(-1)
    save_figure(plot_loss_history(history)[0], "loss.png")

    fig, _ = plot_solution_1d(t[:, 0], pred, np.cos(t[:, 0]), xlabel="t", ylabel="u(t)",
                              title="Volterra integro-differential equation")
    save_figure(fig, "solution.png")
    return float(history.total_loss[-1]), rel_l2(pred, np.cos(t[:, 0]))


def classical_error():
    ref = solve_volterra_ide(lambda t, u, integral: -integral, lambda t, s, u: u,
                             (0.0, T_END), 1.0, n_steps=200)
    return rel_l2(ref["u"], np.cos(ref["t"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="torch", choices=("torch", "jax", "tensorflow", "paddle"))
    final_loss, err = run(backend_name=parser.parse_args().backend)
    reference_err = classical_error()
    print(f"PINN relative L2 error: {err:.3e}; classical solver: {reference_err:.3e}")
    report_result(final_loss, err, classical_rel_err=reference_err)
