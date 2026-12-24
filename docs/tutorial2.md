# Tutorial 2: your own equation

If an equation is not [built in](reference.md), write it as "expression = 0" and register it.
We use advection-diffusion, a wave that moves and fades:

```
u_t + v u_x - D u_xx = 0     x in [0, 2 pi] (periodic), t in [0, 1]
u(x, 0) = sin x

exact:  u(x, t) = exp(-D t) sin(x - v t)
```

The code blocks below, in order, are the whole of
[`examples/tutorial_custom_pde.py`](https://github.com/MS-AGI/PhysResearch/blob/main/examples/tutorial_custom_pde.py).

```bash
python examples/tutorial_custom_pde.py
```

## 1. Imports

These are the same helpers as in [Tutorial 1](tutorial1.md), plus the registry and boundary tools.

```python
import numpy as np

from _common import MAX_EPOCHS, TARGET_LOSS, auto_setup, pinn_from_config, rel_l2, report_result, uniform_points
from physresearch.core.auto_optimizer import DomainSpec, ProblemSpec
from physresearch.core.pde_residual import PDEResidual, build_residual, register_pde
from physresearch.geometry import BoundaryConditionSet, box, face_region
from physresearch.trainer import Trainer
```

## 2. Write the residual

A residual is a class whose `__call__` returns the left-hand side at every point. It should be zero for a true solution.

```python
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
```

Use `backend` functions such as `b.grad` and `b.sum`, not NumPy, so the same class works on every backend. For several equations, return them with `b.stack([...], axis=-1)`.

## 3. Register it

`meta` tells `AutoOptimizer` what kind of equation this is.

```python
register_pde("advection_diffusion_1d", AdvectionDiffusion1D, meta={
    "order": 2, "nonlinear": False, "n_components": 1,
    "stiff": False, "spectral_bias": "mixed", "recommended_arch": "pinn"})
```

`order` is the highest derivative and `n_components` the number of unknown fields. Wrong values give a badly tuned run rather than an error.

## 4. Describe the problem

From here on your equation behaves like a built-in one.

```python
L, T_END, v, D = 2 * np.pi, 1.0, 1.0, 0.1
domain = DomainSpec(spatial_dims=1, bounds=[(0.0, L)], time_domain=(0.0, T_END))
spec = ProblemSpec(pde_name="advection_diffusion_1d", domain=domain, model_arch="pinn",
                   backend_name="torch", target_loss=TARGET_LOSS, max_epochs=MAX_EPOCHS)
backend, config, dtype = auto_setup(spec)
model = pinn_from_config(backend, config)
residual = build_residual("advection_diffusion_1d", backend, v=v, D=D)
```

## 5. Points and boundary condition

`periodic` means the value at the left end equals the value at the right end.

```python
rng = np.random.default_rng(1)
coll = uniform_points(rng, [(0, L), (0, T_END)], config.training.n_collocation, dtype)
x0 = rng.uniform(0, L, config.training.n_bc_points).astype(dtype)
ic_pts = np.column_stack([x0, np.zeros_like(x0)])
ic_val = np.sin(x0)[:, None]

periodic = BoundaryConditionSet(box(domain.bounds))
periodic.add("periodic", region=face_region(axis=0, side="min"),
             pair_region=face_region(axis=0, side="max"),
             pair_map=lambda x: x + np.array([L]), name="periodic_x")
```

## 6. Train

The periodic condition appears in the log as `periodic_x`.

```python
T = backend.tensor
trainer = Trainer(backend, config, model, residual, collocation_points=T(coll),
                  boundary_conditions=periodic, ic_points=T(ic_pts), ic_values=T(ic_val),
                  log_every=500)
history = trainer.train()
```

## 7. Check the answer

```python
xs, ts = np.meshgrid(np.linspace(0, L, 101), np.linspace(0, T_END, 51))
pts = np.column_stack([xs.ravel(), ts.ravel()]).astype(dtype)
pred = np.asarray(backend.to_numpy(model.model_fn(T(pts)))).reshape(-1)
exact = np.exp(-D * pts[:, 1]) * np.sin(pts[:, 0] - v * pts[:, 1])
print("final total loss:", history.total_loss[-1])
print("relative L2 error:", rel_l2(pred, exact))
report_result(history.total_loss[-1], rel_l2(pred, exact))
```

This is a measurement of one run, not a promised accuracy.

## Prefer LaTeX?

`register_latex_pde(...)` turns a LaTeX equation into a registered residual. See
[`maxwell_latex_register.py`](https://github.com/MS-AGI/PhysResearch/blob/main/examples/maxwell_latex_register.py).
For Maxwell's equations you do not need to write anything: they are built in
(see the [equation table](equations.md#maxwell-options)).