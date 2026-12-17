# Tutorial 1: the heat equation, end to end

We solve a problem with a known exact answer so that you can see exactly how
accurate the method is:

```
∂u/∂t = α ∂²u/∂x²      on x ∈ [0, 1], t ∈ [0, 1]
u(0, t) = u(1, t) = 0                  (boundary: ends held at zero)
u(x, 0) = sin(πx)                      (initial condition)
```

with α = 0.1. The exact solution is  u(x, t) = e^(−απ²t) sin(πx).

Everything below is one script. The whole thing is in
[`examples/tutorial_heat_equation.py`](https://github.com/MS-AGI/PhysAI/blob/main/examples/tutorial_heat_equation.py);
we walk through it in pieces.

## 1. Pick a backend

```python
from physai.backends import get_backend
backend = get_backend("torch", device="cpu")
```

The backend is the numerical engine. Use `"cpu"` to start; `"cuda"` if you have
a GPU.

## 2. Describe the problem to `AutoOptimizer`

```python
from physai.core.auto_optimizer import AutoOptimizer, DomainSpec, ProblemSpec

domain = DomainSpec(spatial_dims=1, bounds=[(0.0, 1.0)], time_domain=(0.0, 1.0))
spec = ProblemSpec(pde_name="heat", model_arch="pinn", domain=domain,
                   backend_name="torch", n_collocation=1024, n_bc_points=128,
                   max_epochs=3000, use_lbfgs_phase=False)
config = AutoOptimizer(backend, verbose=False).analyse(spec)
```

* `DomainSpec`: one spatial dimension on [0, 1], time from 0 to 1.
* `ProblemSpec`: *which* equation (`"heat"`, from the
  [registry](reference.md)), and how much effort to spend.
  `n_collocation` is the number of interior points where the PDE is enforced;
  `max_epochs` is the number of optimiser steps.
* `AutoOptimizer.analyse` returns a `config` holding its choices: network size,
  learning rate, loss weights, schedule. Print `config` to see them. You can
  override any of it.

## 3. Build the network and the residual

```python
from physai.models.pinn import PINN
from physai.core.pde_residual import HeatResidual

model = PINN(backend, layer_sizes=config.model.layer_sizes,
             activation=config.model.activation)
residual = HeatResidual(backend, alpha=0.1)
```

`HeatResidual` encodes `∂u/∂t − α Δu`. Its input columns are `[x, t]`.

## 4. Sample points

```python
import numpy as np
rng = np.random.default_rng(0)

# interior: random points in the space-time rectangle
coll = np.column_stack([rng.uniform(0, 1, 1024), rng.uniform(0, 1, 1024)]).astype(np.float32)

# initial condition: u(x, 0) = sin(pi x)
x0 = rng.uniform(0, 1, 128).astype(np.float32)
ic_pts = np.column_stack([x0, np.zeros_like(x0)]).astype(np.float32)
ic_val = np.sin(np.pi * x0)[:, None].astype(np.float32)

# boundary: u = 0 at x = 0 and x = 1, at random times
tb = rng.uniform(0, 1, 128).astype(np.float32)
bc_pts = np.column_stack([np.repeat([0.0, 1.0], 64), tb]).astype(np.float32)
bc_val = np.zeros((128, 1), np.float32)
```

Note the column order, `[x, t]`: space first, time last. Values have one
column per field.

## 5. Train

```python
from physai.trainer import Trainer
T = backend.tensor
trainer = Trainer(backend, config, model, residual,
                  collocation_points=T(coll),
                  bc_points=T(bc_pts), bc_values=T(bc_val),
                  ic_points=T(ic_pts), ic_values=T(ic_val), log_every=500)
history = trainer.train()
```

The log shows the total loss and each term. Watch all three:

```
step ... | loss=... | pde=...  bc=...  ic=...
...
```

At the start the initial-condition term dominates (the network knows nothing
yet); by the end all three are small.

## 6. Check the answer against the exact solution

```python
xs, ts = np.meshgrid(np.linspace(0, 1, 101), np.linspace(0, 1, 101))
pts = np.column_stack([xs.ravel(), ts.ravel()]).astype(np.float32)
pred  = np.asarray(backend.to_numpy(model.model_fn(T(pts)))).reshape(-1)
exact = np.exp(-0.1 * np.pi**2 * pts[:, 1]) * np.sin(np.pi * pts[:, 0])
print("relative L2 error:", np.linalg.norm(pred - exact) / np.linalg.norm(exact))
```

The script prints the measured relative L2 error for that run. It is not a
guaranteed accuracy: model initialization and the sampled training points can
change the result. Increase the training budget if the loss is still falling,
and validate the result independently. A spectral solver may achieve much
higher accuracy at lower cost on this simple forward problem; PINNs are useful
for different tradeoffs ([Concepts](concepts.md#cost)).

## 7. Plot

```python
from physai.visualization import plot_loss_history, plot_solution_2d
fig, ax = plot_loss_history(history);                       fig.savefig("loss.png", dpi=150)
fig, ax = plot_solution_2d(xs, ts, pred.reshape(xs.shape),
                           xlabel="x", ylabel="t", clabel="u"); fig.savefig("solution.png", dpi=150)
```

## Where to go next

* Make it harder, or change the equation: [Tutorial 2](tutorial2.md).
* Not a rectangle? [Boundary conditions and geometry](guide_b_and_g.md).
* Check more carefully: [Validating a solution](guide_val.md).
* Unknown α? [Inverse problems](guide_inv.md).
* Browse the [complete runnable examples list](examples.md), including the
  heat-equation script linked above.