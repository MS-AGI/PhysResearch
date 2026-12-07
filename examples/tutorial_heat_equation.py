"""Tutorial 1: 1-D heat equation u_t = alpha u_xx on [0,1]; u(0,t)=u(1,t)=0; u(x,0)=sin(pi x).

See docs/tutorial1.md. Run:  python examples/tutorial_heat_equation.py
"""
import numpy as np
from physai.backends import get_backend
from physai.core.auto_optimizer import AutoOptimizer, DomainSpec, ProblemSpec
from physai.core.pde_residual import HeatResidual
from physai.models.pinn import PINN
from physai.trainer import Trainer

alpha = 0.1
backend = get_backend("torch", device="cpu")

domain = DomainSpec(spatial_dims=1, bounds=[(0.0, 1.0)], time_domain=(0.0, 1.0))
spec = ProblemSpec(pde_name="heat", model_arch="pinn", domain=domain, backend_name="torch",
                   n_collocation=1024, n_bc_points=128, max_epochs=3000, use_lbfgs_phase=False)
config = AutoOptimizer(backend, verbose=False).analyse(spec)
model = PINN(backend, layer_sizes=config.model.layer_sizes, activation=config.model.activation)

rng = np.random.default_rng(0)
coll = np.column_stack([rng.uniform(0, 1, 1024), rng.uniform(0, 1, 1024)]).astype(np.float32)
x0 = rng.uniform(0, 1, 128).astype(np.float32)
ic_pts = np.column_stack([x0, np.zeros_like(x0)]).astype(np.float32)
ic_val = np.sin(np.pi * x0)[:, None].astype(np.float32)
tb = rng.uniform(0, 1, 128).astype(np.float32)
bc_pts = np.column_stack([np.repeat([0.0, 1.0], 64), tb]).astype(np.float32)
bc_val = np.zeros((128, 1), np.float32)

T = backend.tensor
trainer = Trainer(backend, config, model, HeatResidual(backend, alpha=alpha),
                  collocation_points=T(coll), bc_points=T(bc_pts), bc_values=T(bc_val),
                  ic_points=T(ic_pts), ic_values=T(ic_val), log_every=500)
history = trainer.train()

xs, ts = np.meshgrid(np.linspace(0, 1, 101), np.linspace(0, 1, 101))
pts = np.column_stack([xs.ravel(), ts.ravel()]).astype(np.float32)
pred = np.asarray(backend.to_numpy(model.model_fn(T(pts)))).reshape(-1)
exact = (np.exp(-alpha * np.pi**2 * pts[:, 1]) * np.sin(np.pi * pts[:, 0]))
print("relative L2 error:", np.linalg.norm(pred - exact) / np.linalg.norm(exact))

from physai.visualization import plot_loss_history, plot_solution_2d
fig, ax = plot_loss_history(history); fig.savefig("loss.png", dpi=150)
fig, ax = plot_solution_2d(xs, ts, pred.reshape(xs.shape), xlabel="x", ylabel="t", clabel="u"); fig.savefig("solution.png", dpi=150)
print("plots ok")