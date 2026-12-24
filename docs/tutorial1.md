# Tutorial 1: the heat equation

We solve a problem whose exact answer is known, so you can see how accurate the result is:

```
u_t = 0.1 u_xx            on x in [0, 1], t in [0, 1]
u(0, t) = u(1, t) = 0     (both ends held at zero)
u(x, 0) = sin(pi x)       (starting temperature)

exact:  u(x, t) = exp(-0.1 pi^2 t) sin(pi x)
```

The code blocks below, in order, are the whole of
[`examples/tutorial_heat_equation.py`](https://github.com/MS-AGI/PhysResearch/blob/main/examples/tutorial_heat_equation.py).
Run it from the repository root:

```bash
python examples/tutorial_heat_equation.py
```

## 1. Imports

`_common.py` sits next to the script and holds a few helpers shared by all examples.

```python
import numpy as np

from _common import MAX_EPOCHS, TARGET_LOSS, auto_setup, pinn_from_config, rel_l2, report_result, uniform_points
from physresearch.core.auto_optimizer import DomainSpec, ProblemSpec
from physresearch.core.pde_residual import HeatResidual
from physresearch.trainer import Trainer
from physresearch.visualization import plot_loss_history, plot_solution_2d
```

## 2. Describe the problem

You state only the physics: the equation, the domain and how long to train.

```python
alpha = 0.1
domain = DomainSpec(spatial_dims=1, bounds=[(0.0, 1.0)], time_domain=(0.0, 1.0))
spec = ProblemSpec(pde_name="heat", model_arch="pinn", domain=domain, backend_name="torch",
                   target_loss=TARGET_LOSS, max_epochs=MAX_EPOCHS)
backend, config, dtype = auto_setup(spec)
model = pinn_from_config(backend, config)
```

`auto_setup` asks `AutoOptimizer` to choose the network size, number of points, learning rate and precision for your machine. `config` holds those choices; print it to see them.

## 3. Make the training points

Every point is a row `[x, t]`: space first, time last.

```python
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
```

## 4. Train

`HeatResidual` is the built-in equation `u_t - alpha * u_xx`. Training makes it, the starting condition and the boundary condition all small.

```python
T = backend.tensor
trainer = Trainer(backend, config, model, HeatResidual(backend, alpha=alpha),
                  collocation_points=T(coll), bc_points=T(bc_pts), bc_values=T(bc_val),
                  ic_points=T(ic_pts), ic_values=T(ic_val), log_every=500)
history = trainer.train()
```

The log shows the total loss and each part (`pde`, `bc`, `ic`).

## 5. Check the answer

Compare with the exact solution on a fine grid.

```python
xs, ts = np.meshgrid(np.linspace(0, 1, 101), np.linspace(0, 1, 101))
pts = np.column_stack([xs.ravel(), ts.ravel()]).astype(dtype)
pred = np.asarray(backend.to_numpy(model.model_fn(T(pts)))).reshape(-1)
exact = np.exp(-alpha * np.pi**2 * pts[:, 1]) * np.sin(np.pi * pts[:, 0])
print("final total loss:", history.total_loss[-1])
print("relative L2 error:", rel_l2(pred, exact))
report_result(history.total_loss[-1], rel_l2(pred, exact))
```

The printed error is what this run achieved, not a guarantee. If the loss is still falling, train longer. `report_result` prints one line that the CI summary reads.

## 6. Plot

This saves `loss.png` and `solution.png` in the current folder.

```python
fig, ax = plot_loss_history(history)
fig.savefig("loss.png", dpi=150)
fig, ax = plot_solution_2d(xs, ts, pred.reshape(xs.shape), xlabel="x", ylabel="t", clabel="u")
fig.savefig("solution.png", dpi=150)
```

## Next

* Write your own equation: [Tutorial 2](tutorial2.md).
* Other shapes and boundary conditions: [Boundaries and geometry](guide_b_and_g.md).
* Check a solution more carefully: [Validating a solution](guide_val.md).
* Find an unknown coefficient: [Inverse problems](guide_inv.md).
* All runnable scripts: [Examples](examples.md).