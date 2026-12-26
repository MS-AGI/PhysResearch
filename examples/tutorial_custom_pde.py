"""Tutorial 2: register your own equation. Explained step by step in docs/tutorial2.md.

Run:  python examples/tutorial_custom_pde.py

Plots are saved to example_outputs/tutorial_custom_pde/.
"""

# --- 1. Imports ---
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

# --- Helpers (this script needs no other file) ---
TARGET_LOSS = 1e-6
MAX_EPOCHS = 2000
OUT_DIR = Path("example_outputs") / "tutorial_custom_pde"  # where the plots are written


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

# --- 2. Write the residual ---
class AdvectionDiffusion1D(PDEResidual):
    """u_t + v u_x - D u_xx = 0, with point columns [x, t]."""

    def __init__(self, backend, v=1.0, D=0.1, *, diff_mode="reverse"):
        super().__init__(backend, v=v, D=D, diff_mode=diff_mode)
        self.v, self.D = v, D

    def __call__(self, model_fn, points):
        b = self.backend

        def first_derivatives(q):  # columns: du/dx, du/dt
            return b.grad(lambda z: b.sum(model_fn(z)[..., 0]), mode=self.diff_mode)(q)

        du = first_derivatives(points)
        u_x, u_t = du[..., 0], du[..., 1]
        u_xx = b.grad(lambda q: b.sum(first_derivatives(q)[..., 0]), mode=self.diff_mode)(points)[..., 0]
        return u_t + self.v * u_x - self.D * u_xx

# --- 3. Register it ---
register_pde("advection_diffusion_1d", AdvectionDiffusion1D, meta={
    "order": 2, "nonlinear": False, "n_components": 1,
    "stiff": False, "spectral_bias": "mixed", "recommended_arch": "pinn"})

# --- 4. Describe the problem ---
L, T_END, v, D = 2 * np.pi, 1.0, 1.0, 0.1
domain = DomainSpec(spatial_dims=1, bounds=[(0.0, L)], time_domain=(0.0, T_END))
spec = ProblemSpec(pde_name="advection_diffusion_1d", domain=domain, model_arch="pinn",
                   backend_name="torch", target_loss=TARGET_LOSS, max_epochs=MAX_EPOCHS)
backend, config, dtype = auto_setup(spec)
model = pinn_from_config(backend, config)
residual = build_residual("advection_diffusion_1d", backend, v=v, D=D)

# --- 5. Points and boundary condition ---
rng = np.random.default_rng(1)
coll = uniform_points(rng, [(0, L), (0, T_END)], config.training.n_collocation, dtype)
x0 = rng.uniform(0, L, config.training.n_bc_points).astype(dtype)
ic_pts = np.column_stack([x0, np.zeros_like(x0)])
ic_val = np.sin(x0)[:, None]

periodic = BoundaryConditionSet(box(domain.bounds))
periodic.add("periodic", region=face_region(axis=0, side="min"),
             pair_region=face_region(axis=0, side="max"),
             pair_map=lambda x: x + np.array([L]), name="periodic_x")

# --- 6. Train ---
T = backend.tensor
trainer = Trainer(backend, config, model, residual, collocation_points=T(coll),
                  boundary_conditions=periodic, ic_points=T(ic_pts), ic_values=T(ic_val),
                  log_every=500)
history = trainer.train()

# --- 7. Check the answer ---
xs, ts = np.meshgrid(np.linspace(0, L, 101), np.linspace(0, T_END, 51))
pts = np.column_stack([xs.ravel(), ts.ravel()]).astype(dtype)
pred = np.asarray(backend.to_numpy(model.model_fn(T(pts)))).reshape(-1)
exact = np.exp(-D * pts[:, 1]) * np.sin(pts[:, 0] - v * pts[:, 1])
print("final total loss:", history.total_loss[-1])
print("relative L2 error:", rel_l2(pred, exact))
report_result(history.total_loss[-1], rel_l2(pred, exact))

# --- 8. Plot ---
save_figure(plot_loss_history(history)[0], "loss.png")
OUT_DIR.mkdir(parents=True, exist_ok=True)
animate_1d_solution(xs[0], pred.reshape(xs.shape), reference_frames=exact.reshape(xs.shape),
                    param_values=ts[:, 0], title="Advection-diffusion",
                    save_path=str(OUT_DIR / "solution.gif"))
plt.close("all")
