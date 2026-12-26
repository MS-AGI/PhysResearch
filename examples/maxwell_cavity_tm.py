"""TM mode of a square cavity, using the built-in reduced Maxwell system ("maxwell_tm").

Outputs are [Ez, Bx, By] on [x, y, t] with c = 1. Exact standing wave, w = pi sqrt(2):

    Ez =  sin(pi x) sin(pi y) cos(w t)
    Bx = -(pi/w) sin(pi x) cos(pi y) sin(w t)
    By =  (pi/w) cos(pi x) sin(pi y) sin(w t)

The boundary data for all three fields are taken from this solution.
Run:  python examples/maxwell_cavity_tm.py

Plots are saved to example_outputs/maxwell_cavity_tm/.
"""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from physresearch import apply_precision
from physresearch.backends import get_backend
from physresearch.core.auto_optimizer import AutoOptimizer
from physresearch.models.pinn import PINN
from physresearch.visualization import plot_loss_history
from physresearch.visualization_nd import animate_nd_field
from physresearch.core.auto_optimizer import DomainSpec, ProblemSpec
from physresearch.core.pde_residual import build_residual
from physresearch.trainer import Trainer

MAX_EPOCHS = 2000
OUT_DIR = Path("example_outputs") / "maxwell_cavity_tm"  # where the plots are written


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

T_END = 0.5
W = np.pi * np.sqrt(2.0)


def exact(p):
    x, y, t = p[:, 0], p[:, 1], p[:, 2]
    ez = np.sin(np.pi * x) * np.sin(np.pi * y) * np.cos(W * t)
    bx = -np.pi / W * np.sin(np.pi * x) * np.cos(np.pi * y) * np.sin(W * t)
    by = np.pi / W * np.cos(np.pi * x) * np.sin(np.pi * y) * np.sin(W * t)
    return np.stack([ez, bx, by], axis=1).astype(p.dtype)


def run(steps=MAX_EPOCHS, backend_name="torch"):
    domain = DomainSpec(spatial_dims=2, bounds=[(0.0, 1.0)] * 2, time_domain=(0.0, T_END))
    spec = ProblemSpec(pde_name="maxwell_tm", model_arch="pinn", backend_name=backend_name,
                       domain=domain, max_epochs=steps, target_loss=-1.0)
    backend, config, dtype = auto_setup(spec, backend_name)
    backend.seed(0)
    model = pinn_from_config(backend, config)
    box = [(0, 1), (0, 1), (0, T_END)]

    rng = np.random.default_rng(0)
    coll = uniform_points(rng, box, config.training.n_collocation, dtype)
    n = config.training.n_bc_points
    initial = uniform_points(rng, box, n, dtype)
    initial[:, 2] = 0
    wall = uniform_points(rng, box, n, dtype)
    wall[np.arange(n), np.arange(n) % 2] = (np.arange(n) // 2) % 2  # snap x or y to 0 or 1

    T = backend.tensor
    trainer = Trainer(backend, config, model, build_residual("maxwell_tm", backend),
                      collocation_points=T(coll), ic_points=T(initial), ic_values=T(exact(initial)),
                      bc_points=T(wall), bc_values=T(exact(wall)), log_every=500)
    history = trainer.train()

    test = uniform_points(np.random.default_rng(1), box, 4000, dtype)
    pred = np.asarray(backend.to_numpy(model.model_fn(T(test))))
    save_figure(plot_loss_history(history)[0], "loss.png")

    axis = np.linspace(0.0, 1.0, 51, dtype=dtype)
    times = np.linspace(0.0, T_END, 30, dtype=dtype)
    yy, xx, tt = np.meshgrid(axis, axis, times, indexing="ij")
    queries = np.column_stack([xx.ravel(), yy.ravel(), tt.ravel()]).astype(dtype)
    fields = np.asarray(backend.to_numpy(model.model_fn(T(queries))))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for label, values in (("prediction", fields), ("exact", exact(queries))):
        animate_nd_field(values[:, 0].reshape(xx.shape), keep_axes=(0, 1), sweep_axis=2,
                         axis_names=("y", "x", "t"), coords=(axis, axis, times),
                         title=f"Cavity Ez, {label}", save_path=str(OUT_DIR / f"Ez_{label}.gif"))
    plt.close("all")
    return float(history.total_loss[-1]), rel_l2(pred, exact(test))


if __name__ == "__main__":
    loss, error = run()
    print("relative L2 error (Ez, Bx, By):", error)
    report_result(loss, error)
