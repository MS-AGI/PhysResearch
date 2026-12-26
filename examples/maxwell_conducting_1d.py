"""A wave decaying in a conducting medium, using "maxwell_1d" with sigma > 0.

Outputs are [Ey, Bz] on [x, t], periodic on [-1, 1], c = eps0 = 1.
Exact solution with k = pi, g = sigma / 2, w = sqrt(k^2 - g^2):

    Ey =  exp(-g t) (cos(w t) - (g/w) sin(w t)) sin(k x)
    Bz = -(k/w) exp(-g t) sin(w t) cos(k x)

Run:  python examples/maxwell_conducting_1d.py

Plots are saved to example_outputs/maxwell_conducting_1d/.
"""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from physresearch import apply_precision
from physresearch.backends import get_backend
from physresearch.core.auto_optimizer import AutoOptimizer
from physresearch.models.pinn import PINN
from physresearch.visualization import plot_loss_history, animate_1d_solution
from physresearch.core.auto_optimizer import DomainSpec, ProblemSpec
from physresearch.core.pde_residual import build_residual
from physresearch.geometry import BoundaryConditionSet, box, face_region
from physresearch.trainer import Trainer

MAX_EPOCHS = 2000
OUT_DIR = Path("example_outputs") / "maxwell_conducting_1d"  # where the plots are written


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

SIGMA, K, T_END = 1.0, np.pi, 1.0


def exact(p):
    x, t = p[:, 0], p[:, 1]
    g = SIGMA / 2
    w = np.sqrt(K**2 - g**2)
    ey = np.exp(-g * t) * (np.cos(w * t) - g / w * np.sin(w * t)) * np.sin(K * x)
    bz = -(K / w) * np.exp(-g * t) * np.sin(w * t) * np.cos(K * x)
    return np.stack([ey, bz], axis=1).astype(p.dtype)


def run(steps=MAX_EPOCHS, backend_name="torch"):
    domain = DomainSpec(spatial_dims=1, bounds=[(-1.0, 1.0)], time_domain=(0.0, T_END))
    spec = ProblemSpec(pde_name="maxwell_1d", model_arch="pinn", backend_name=backend_name,
                       domain=domain, max_epochs=steps, target_loss=-1.0)
    backend, config, dtype = auto_setup(spec, backend_name)
    backend.seed(0)
    model = pinn_from_config(backend, config)

    rng = np.random.default_rng(0)
    coll = uniform_points(rng, [(-1, 1), (0, T_END)], config.training.n_collocation, dtype)
    initial = uniform_points(rng, [(-1, 1), (0, T_END)], config.training.n_bc_points, dtype)
    initial[:, 1] = 0

    periodic = BoundaryConditionSet(box(domain.bounds))
    periodic.add("periodic", region=face_region(axis=0, side="min"),
                 pair_region=face_region(axis=0, side="max"),
                 pair_map=lambda x: x + np.array([2.0]), name="periodic_x")

    T = backend.tensor
    trainer = Trainer(backend, config, model, build_residual("maxwell_1d", backend, sigma=SIGMA),
                      collocation_points=T(coll), boundary_conditions=periodic,
                      ic_points=T(initial), ic_values=T(exact(initial)), log_every=500)
    history = trainer.train()

    test = uniform_points(np.random.default_rng(1), [(-1, 1), (0, T_END)], 4000, dtype)
    pred = np.asarray(backend.to_numpy(model.model_fn(T(test))))
    save_figure(plot_loss_history(history)[0], "loss.png")

    x = np.linspace(-1.0, 1.0, 200, dtype=dtype)
    times = np.linspace(0.0, T_END, 50, dtype=dtype)
    queries = np.column_stack([np.tile(x, len(times)), np.repeat(times, len(x))])
    fields = np.asarray(backend.to_numpy(model.model_fn(T(queries))))
    truth = exact(queries)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for column, label in enumerate(("Ey", "Bz")):
        animate_1d_solution(x, fields[:, column].reshape(len(times), len(x)),
                            reference_frames=truth[:, column].reshape(len(times), len(x)),
                            param_values=times, ylabel=label, title="Wave in a conductor",
                            save_path=str(OUT_DIR / f"{label}.gif"))
    plt.close("all")
    return float(history.total_loss[-1]), rel_l2(pred, exact(test))


if __name__ == "__main__":
    loss, error = run()
    print("relative L2 error (Ey, Bz):", error)
    report_result(loss, error)
