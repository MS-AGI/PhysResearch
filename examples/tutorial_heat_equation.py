"""Tutorial 1: 1-D heat equation u_t = alpha u_xx on [0,1]; u(0,t)=u(1,t)=0; u(x,0)=sin(pi x).

See docs/tutorial1.md. Run:  python examples/tutorial_heat_equation.py

Network, point counts, learning rate, L-BFGS phase and precision all come from the
hardware-aware AutoOptimizer plan (see examples/_common.py).
"""
import numpy as np

from _common import MAX_EPOCHS, TARGET_LOSS, auto_setup, pinn_from_config, rel_l2, uniform_points, report_result
from physai.core.auto_optimizer import DomainSpec, ProblemSpec
from physai.core.pde_residual import HeatResidual
from physai.trainer import Trainer

alpha = 0.1
domain = DomainSpec(spatial_dims=1, bounds=[(0.0, 1.0)], time_domain=(0.0, 1.0))
spec = ProblemSpec(pde_name="heat", model_arch="pinn", domain=domain, backend_name="torch",
                   target_loss=TARGET_LOSS, max_epochs=MAX_EPOCHS)
backend, config, dtype = auto_setup(spec)
model = pinn_from_config(backend, config)

rng = np.random.default_rng(0)
n_coll, n_bc = config.training.n_collocation, config.training.n_bc_points
coll = uniform_points(rng, [(0, 1), (0, 1)], n_coll, dtype)
x0 = rng.uniform(0, 1, n_bc).astype(dtype)
ic_pts = np.column_stack([x0, np.zeros_like(x0)])
ic_val = np.sin(np.pi * x0)[:, None]
tb = rng.uniform(0, 1, n_bc).astype(dtype)
bc_pts = np.column_stack([np.repeat([0.0, 1.0], [n_bc // 2, n_bc - n_bc // 2]).astype(dtype), tb])
bc_val = np.zeros((n_bc, 1), dtype)

T = backend.tensor
trainer = Trainer(backend, config, model, HeatResidual(backend, alpha=alpha),
                  collocation_points=T(coll), bc_points=T(bc_pts), bc_values=T(bc_val),
                  ic_points=T(ic_pts), ic_values=T(ic_val), log_every=500)
history = trainer.train()

xs, ts = np.meshgrid(np.linspace(0, 1, 101), np.linspace(0, 1, 101))
pts = np.column_stack([xs.ravel(), ts.ravel()]).astype(dtype)
pred = np.asarray(backend.to_numpy(model.model_fn(T(pts)))).reshape(-1)
exact = (np.exp(-alpha * np.pi**2 * pts[:, 1]) * np.sin(np.pi * pts[:, 0]))
print("final total loss:", history.total_loss[-1])
print("relative L2 error:", rel_l2(pred, exact))
report_result(history.total_loss[-1], rel_l2(pred, exact))

from physai.visualization import plot_loss_history, plot_solution_2d
fig, ax = plot_loss_history(history); fig.savefig("loss.png", dpi=150)
fig, ax = plot_solution_2d(xs, ts, pred.reshape(xs.shape), xlabel="x", ylabel="t", clabel="u"); fig.savefig("solution.png", dpi=150)
print("plots ok")