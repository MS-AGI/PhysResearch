"""Static electric field of a smooth charge distribution ("maxwell_electrostatic").

Solves div E = rho / eps0 and curl E = 0 on the unit square, outputs [Ex, Ey, Ez].
With the potential phi = sin(pi x) sin(pi y):  E = -grad(phi),
rho = 2 pi^2 eps0 phi. Boundary data are taken from the exact field.

Run:  python examples/maxwell_electrostatic.py

Plots are saved to example_outputs/maxwell_electrostatic/.
"""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from physresearch import apply_precision
from physresearch.backends import get_backend
from physresearch.core.auto_optimizer import AutoOptimizer
from physresearch.models.pinn import PINN
from physresearch.visualization import plot_loss_history, plot_solution_2d_comparison
from physresearch.core.auto_optimizer import DomainSpec, ProblemSpec
from physresearch.core.pde_residual import build_residual
from physresearch.trainer import Trainer

MAX_EPOCHS = 2000
OUT_DIR = Path("example_outputs") / "maxwell_electrostatic"  # where the plots are written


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


def uniform_points(rng, bounds, n, dtype):
    """n uniform samples in the box bounds -> array [n, len(bounds)]."""
    return np.column_stack([rng.uniform(lo, hi, n) for lo, hi in bounds]).astype(dtype)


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


def exact(p):
    x, y = np.pi * p[:, 0], np.pi * p[:, 1]
    ex = -np.pi * np.cos(x) * np.sin(y)
    ey = -np.pi * np.sin(x) * np.cos(y)
    return np.stack([ex, ey, 0 * x], axis=1).astype(p.dtype)


def run(steps=MAX_EPOCHS, backend_name="torch"):
    spec = ProblemSpec(pde_name="maxwell_electrostatic", model_arch="pinn", backend_name=backend_name,
                       domain=DomainSpec(spatial_dims=2, bounds=[(0.0, 1.0)] * 2),
                       max_epochs=steps, target_loss=-1.0)
    backend, config, dtype = auto_setup(spec, backend_name)
    backend.seed(0)
    model = pinn_from_config(backend, config)

    def charge(p):
        return 2 * np.pi**2 * backend.sin(np.pi * p[..., 0]) * backend.sin(np.pi * p[..., 1])

    rng = np.random.default_rng(0)
    coll = uniform_points(rng, [(0, 1)] * 2, config.training.n_collocation, dtype)
    n = config.training.n_bc_points
    edge = uniform_points(rng, [(0, 1)] * 2, n, dtype)
    edge[np.arange(n), np.arange(n) % 2] = (np.arange(n) // 2) % 2

    T = backend.tensor
    trainer = Trainer(backend, config, model,
                      build_residual("maxwell_electrostatic", backend, rho_fn=charge),
                      collocation_points=T(coll), bc_points=T(edge), bc_values=T(exact(edge)),
                      log_every=500)
    history = trainer.train()

    test = uniform_points(np.random.default_rng(1), [(0, 1)] * 2, 4000, dtype)
    pred = np.asarray(backend.to_numpy(model.model_fn(T(test))))
    save_figure(plot_loss_history(history)[0], "loss.png")

    axis = np.linspace(0.0, 1.0, 81, dtype=dtype)
    xx, yy = np.meshgrid(axis, axis)
    queries = np.column_stack([xx.ravel(), yy.ravel()]).astype(dtype)
    fields = np.asarray(backend.to_numpy(model.model_fn(T(queries))))
    truth = exact(queries)
    for column, label in enumerate(("Ex", "Ey")):
        fig, _ = plot_solution_2d_comparison(axis, axis, fields[:, column].reshape(xx.shape),
                                             truth[:, column].reshape(xx.shape), title=label)
        save_figure(fig, f"{label}.png")
    return float(history.total_loss[-1]), rel_l2(pred, exact(test))


if __name__ == "__main__":
    loss, error = run()
    print("relative L2 error (E):", error)
    report_result(loss, error)
