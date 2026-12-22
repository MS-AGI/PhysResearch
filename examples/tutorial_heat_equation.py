"""Tutorial 1: the 1-D heat equation. Explained step by step in docs/tutorial1.md.

Run:  python examples/tutorial_heat_equation.py
"""

# --- 1. Imports ---
import numpy as np

from _common import MAX_EPOCHS, TARGET_LOSS, auto_setup, pinn_from_config, rel_l2, report_result, uniform_points
from physai.core.auto_optimizer import DomainSpec, ProblemSpec
from physai.core.pde_residual import HeatResidual
from physai.trainer import Trainer
from physai.visualization import plot_loss_history, plot_solution_2d

# --- 2. Describe the problem ---
alpha = 0.1
domain = DomainSpec(spatial_dims=1, bounds=[(0.0, 1.0)], time_domain=(0.0, 1.0))
spec = ProblemSpec(pde_name="heat", model_arch="pinn", domain=domain, backend_name="torch",
                   target_loss=TARGET_LOSS, max_epochs=MAX_EPOCHS)
backend, config, dtype = auto_setup(spec)
model = pinn_from_config(backend, config)

# --- 3. Make the training points ---
rng = np.random.default_rng(0)
n_coll, n_bc = config.training.n_collocation, config.training.n_bc_points

# inside the domain: where the PDE must hold
coll = uniform_points(rng, [(0, 1), (0, 1)], n_coll, dtype)

# starting condition: u(x, 0) = sin(pi x)
x0 = rng.uniform(0, 1, n_bc).astype(dtype)
ic_pts = np.column_stack([x0, np.zeros_like(x0)])
ic_val = np.sin(np.pi * x0)[:, None]

# boundary: u = 0 at x = 0 and x = 1
tb = rng.uniform(0, 1, n_bc).astype(dtype)
xb = (np.arange(n_bc) % 2).astype(dtype)
bc_pts = np.column_stack([xb, tb])
bc_val = np.zeros((n_bc, 1), dtype)

# --- 4. Train ---
T = backend.tensor
trainer = Trainer(backend, config, model, HeatResidual(backend, alpha=alpha),
                  collocation_points=T(coll), bc_points=T(bc_pts), bc_values=T(bc_val),
                  ic_points=T(ic_pts), ic_values=T(ic_val), log_every=500)
history = trainer.train()

# --- 5. Check the answer ---
xs, ts = np.meshgrid(np.linspace(0, 1, 101), np.linspace(0, 1, 101))
pts = np.column_stack([xs.ravel(), ts.ravel()]).astype(dtype)
pred = np.asarray(backend.to_numpy(model.model_fn(T(pts)))).reshape(-1)
exact = np.exp(-alpha * np.pi**2 * pts[:, 1]) * np.sin(np.pi * pts[:, 0])
print("final total loss:", history.total_loss[-1])
print("relative L2 error:", rel_l2(pred, exact))
report_result(history.total_loss[-1], rel_l2(pred, exact))

# --- 6. Plot ---
fig, ax = plot_loss_history(history)
fig.savefig("loss.png", dpi=150)
fig, ax = plot_solution_2d(xs, ts, pred.reshape(xs.shape), xlabel="x", ylabel="t", clabel="u")
fig.savefig("solution.png", dpi=150)