"""Tutorial 2: register your own equation, advection-diffusion u_t + v u_x = D u_xx, periodic in x.

See docs/tutorial2.md. Run:  python examples/tutorial_custom_pde.py
"""
import numpy as np
from physai.backends import get_backend
from physai.core.auto_optimizer import AutoOptimizer, DomainSpec, ProblemSpec
from physai.core.pde_residual import PDEResidual, build_residual, register_pde
from physai.geometry import BoundaryConditionSet, box, face_region
from physai.models.pinn import build_pinn
from physai.trainer import Trainer

L = 2 * np.pi

class AdvectionDiffusion1D(PDEResidual):
    """u_t + v u_x - D u_xx = 0.  points columns: [x, t]."""
    def __init__(self, backend, v=1.0, D=0.1, *, diff_mode="reverse"):
        super().__init__(backend, v=v, D=D, diff_mode=diff_mode)
        self.v, self.D = v, D

    def __call__(self, model_fn, points):
        b = self.backend
        grad_u = lambda q: b.grad(lambda z: b.sum(model_fn(z)[..., 0]), mode=self.diff_mode)(q)
        g = grad_u(points)
        u_x, u_t = g[..., 0], g[..., -1]
        u_xx = b.grad(lambda q: b.sum(grad_u(q)[..., 0]), mode=self.diff_mode)(points)[..., 0]
        return u_t + self.v * u_x - self.D * u_xx      # one scalar equation -> shape (N,)

register_pde("advection_diffusion_1d", AdvectionDiffusion1D, meta={
    "order": 2, "nonlinear": False, "n_components": 1,
    "stiff": False, "spectral_bias": "mixed", "recommended_arch": "pinn"})

v, D, T = 1.0, 0.1, 1.0
backend = get_backend("torch", device="cpu")
domain = DomainSpec(spatial_dims=1, bounds=[(0.0, L)], time_domain=(0.0, T))
spec = ProblemSpec(pde_name="advection_diffusion_1d", domain=domain, backend_name="torch",
                   n_collocation=1024, n_bc_points=128, max_epochs=3000, use_lbfgs_phase=False)
config = AutoOptimizer(backend, verbose=False).analyse(spec)
model = build_pinn(backend, n_input=2, n_output=1, hidden_sizes=(64, 64, 64), use_fourier=True)
residual = build_residual("advection_diffusion_1d", backend, v=v, D=D)

rng = np.random.default_rng(1)
coll = np.column_stack([rng.uniform(0, L, 1024), rng.uniform(0, T, 1024)]).astype(np.float32)
x0 = rng.uniform(0, L, 256).astype(np.float32)
ic_pts = np.column_stack([x0, np.zeros_like(x0)]).astype(np.float32)
ic_val = np.sin(x0)[:, None].astype(np.float32)

periodic = BoundaryConditionSet(box(domain.bounds))
periodic.add("periodic", region=face_region(axis=0, side="min"),
             pair_region=face_region(axis=0, side="max"),
             pair_map=lambda x: x + np.array([L]), name="periodic_x")

T_ = backend.tensor
trainer = Trainer(backend, config, model, residual, collocation_points=T_(coll),
                  boundary_conditions=periodic, ic_points=T_(ic_pts), ic_values=T_(ic_val), log_every=500)
trainer.train()

xs, ts = np.meshgrid(np.linspace(0, L, 101), np.linspace(0, T, 51))
pts = np.column_stack([xs.ravel(), ts.ravel()]).astype(np.float32)
pred = np.asarray(backend.to_numpy(model.model_fn(T_(pts)))).reshape(-1)
exact = np.exp(-D * pts[:, 1]) * np.sin(pts[:, 0] - v * pts[:, 1])
print("relative L2 error:", np.linalg.norm(pred - exact) / np.linalg.norm(exact))