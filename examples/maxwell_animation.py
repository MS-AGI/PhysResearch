"""Train a user-registered 1-D vacuum Maxwell PINN and animate its Ey field.

Run from the repository root with:

    python examples/maxwell_animation.py

Plots are saved to example_outputs/maxwell_animation/.
"""
from __future__ import annotations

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
from physresearch.core.pde_residual import PDEResidual, build_residual, register_pde
from physresearch.geometry import BoundaryConditionSet, box, face_region
from physresearch.trainer import Trainer

TARGET_LOSS = 1e-6
MAX_EPOCHS = 2000
OUT_DIR = Path("example_outputs") / "maxwell_animation"  # where the plots are written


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


class Maxwell1DVacuum(PDEResidual):
    """One-dimensional vacuum Maxwell system with fields [Ex, Ey, Ez, Bx, By, Bz]."""

    def __init__(self, backend, c=1.0, *, diff_mode="reverse"):
        super().__init__(backend, c=c, diff_mode=diff_mode)
        self.c = c

    def __call__(self, model_fn, points):
        b = self.backend
        grads = [
            b.grad(lambda q, j=j: b.sum(model_fn(q)[..., j]), mode=self.diff_mode)(points)
            for j in range(6)
        ]
        ex_x, ex_t = grads[0][..., 0], grads[0][..., -1]
        ey_x, ey_t = grads[1][..., 0], grads[1][..., -1]
        ez_x, ez_t = grads[2][..., 0], grads[2][..., -1]
        bx_x, bx_t = grads[3][..., 0], grads[3][..., -1]
        by_x, by_t = grads[4][..., 0], grads[4][..., -1]
        bz_x, bz_t = grads[5][..., 0], grads[5][..., -1]
        # Faraday's law, Ampere's law in vacuum, and the 1-D divergence constraints.
        return b.stack([
            ex_t, ey_t + self.c**2 * bz_x, ez_t - self.c**2 * by_x,
            bx_t, by_t - ez_x, bz_t + ey_x, ex_x, bx_x,
        ], axis=-1)


def main():
    """Register, train, and animate a periodic transverse Maxwell wave."""
    c = 1.0
    register_pde("maxwell_1d_vacuum", Maxwell1DVacuum, meta={
        "order": 1, "nonlinear": False, "n_components": 6,
        "stiff": False, "spectral_bias": "mixed", "recommended_arch": "pinn",
    })

    domain = DomainSpec(spatial_dims=1, bounds=[(-1.0, 1.0)], time_domain=(0.0, 0.5))
    spec = ProblemSpec(
        pde_name="maxwell_1d_vacuum", domain=domain, model_arch="pinn",
        backend_name="torch", target_loss=TARGET_LOSS, max_epochs=MAX_EPOCHS,
    )
    backend, config, dtype = auto_setup(spec)  # network, points, lr, L-BFGS, precision: all auto
    model = pinn_from_config(backend, config)
    residual = build_residual("maxwell_1d_vacuum", backend, c=c)

    rng = np.random.default_rng(7)
    coll = uniform_points(rng, [(-1, 1), (0, 0.5)], config.training.n_collocation, dtype)
    initial_x = rng.uniform(-1, 1, config.training.n_bc_points).astype(dtype)
    ic_points = np.column_stack([initial_x, np.zeros_like(initial_x)])
    ic_values = np.zeros((len(initial_x), 6), dtype=dtype)
    ic_values[:, 1] = np.sin(np.pi * initial_x)
    ic_values[:, 5] = ic_values[:, 1] / c

    periodic = BoundaryConditionSet(box(domain.bounds))
    periodic.add(
        "periodic", region=face_region(axis=0, side="min"),
        pair_region=face_region(axis=0, side="max"),
        pair_map=lambda x: x + np.array([2.0]), name="periodic_x",
    )
    trainer = Trainer(
        backend, config, model, residual, collocation_points=backend.tensor(coll),
        boundary_conditions=periodic, ic_points=backend.tensor(ic_points),
        ic_values=backend.tensor(ic_values),
    )
    history = trainer.train()

    x = np.linspace(-1, 1, 200, dtype=dtype)
    times = np.linspace(0, 0.5, 50, dtype=dtype)
    queries = np.column_stack([np.tile(x, len(times)), np.repeat(times, len(x))])
    fields = backend.to_numpy(trainer.predict(backend.tensor(queries)))
    frames = fields[:, 1].reshape(len(times), len(x))
    # Exact right-moving wave: Ey = Bz*c = sin(pi (x - c t)).
    exact = np.sin(np.pi * (x[None, :] - c * times[:, None]))
    print("final total loss:", history.total_loss[-1])
    print("Ey relative L2 error:", rel_l2(frames, exact))
    report_result(history.total_loss[-1], rel_l2(frames, exact))
    save_figure(plot_loss_history(history)[0], "loss.png")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    animation = animate_1d_solution(x, frames, reference_frames=exact, param_values=times,
                                    ylabel="Ey", save_path=str(OUT_DIR / "Ey.gif"))
    plt.close("all")
    return trainer, animation


if __name__ == "__main__":
    main()
