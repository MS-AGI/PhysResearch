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

```python
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from physresearch import apply_precision
from physresearch.backends import get_backend
from physresearch.core.auto_optimizer import AutoOptimizer
from physresearch.models.pinn import PINN
from physresearch.visualization import plot_loss_history, plot_solution_2d, animate_1d_solution
from physresearch.core.auto_optimizer import DomainSpec, ProblemSpec
from physresearch.core.pde_residual import HeatResidual
from physresearch.trainer import Trainer
from physresearch.visualization import plot_loss_history, plot_solution_2d
```

The helpers below set up the run, sample points, measure the error and save figures. They are part of the script, so it needs no other file.

```python
TARGET_LOSS = 1e-6
MAX_EPOCHS = 2000
OUT_DIR = Path("example_outputs") / "tutorial_heat_equation"  # where the plots are written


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

This saves `loss.png`, `solution.png` and `temperature.gif` in `example_outputs/tutorial_heat_equation/`.

```python
save_figure(plot_loss_history(history)[0], "loss.png")
fig, ax = plot_solution_2d(xs, ts, pred.reshape(xs.shape), xlabel="x", ylabel="t", clabel="u")
save_figure(fig, "solution.png")
animate_1d_solution(xs[0], pred.reshape(xs.shape), reference_frames=exact.reshape(xs.shape),
                    param_values=ts[:, 0], title="Heat equation",
                    save_path=str(OUT_DIR / "temperature.gif"))
plt.close("all")
```

## Next

* Write your own equation: [Tutorial 2](tutorial2.md).
* Other shapes and boundary conditions: [Boundaries and geometry](guide_b_and_g.md).
* Check a solution more carefully: [Validating a solution](guide_val.md).
* Find an unknown coefficient: [Inverse problems](guide_inv.md).
* All runnable scripts: [Examples](examples.md).