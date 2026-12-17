# Tutorial 2: register your own equation

The built-in list ([equation reference](reference.md)) is a
convenience, not a limit. Any equation you can write as "expression = 0" can be
used, with `AutoOptimizer`, the trainer and the visualisation tools, once you
register it. Here we do advection–diffusion with a drift velocity v:

```
∂u/∂t + v ∂u/∂x − D ∂²u/∂x² = 0,    x ∈ [0, 2π] periodic,   u(x, 0) = sin x
```

The exact solution is  u = e^(−Dt) sin(x − vt): a decaying travelling wave.
Full script: [`examples/tutorial_custom_pde.py`](https://github.com/MS-AGI/PhysAI/blob/main/examples/tutorial_custom_pde.py).

## 1. Write the residual

A residual is a class with a `__call__(model_fn, points)` that returns the
left-hand side minus the right-hand side at each point.

```python
from physai.core.pde_residual import PDEResidual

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
        return u_t + self.v * u_x - self.D * u_xx
```

How derivatives work: `b.grad(f)(points)` returns ∂f/∂(each input column).
Summing the network output over points first (`b.sum(...)`) lets one backward
pass give the derivative at every point, because each point only influences its
own output. Column `0` is x and the last column is t. For a second derivative,
differentiate the first derivative again, as `u_xx` does.

Use `backend.*` operations (`b.sum`, `b.stack`, …), not NumPy or torch directly,
so the same residual works on every backend.

**Several equations or fields.** Return `b.stack([eq1, eq2, …], axis=-1)`,
and read field `j` as `model_fn(z)[..., j]`. See
[`maxwell_animation.py`](https://github.com/MS-AGI/PhysAI/blob/main/examples/maxwell_animation.py) (six fields, eight
equations).

## 2. Register it

```python
from physai.core.pde_residual import register_pde

register_pde("advection_diffusion_1d", AdvectionDiffusion1D, meta={
    "order": 2, "nonlinear": False, "n_components": 1,
    "stiff": False, "spectral_bias": "mixed", "recommended_arch": "pinn"})
```

`meta` is what `AutoOptimizer` uses to choose settings: the highest derivative
order, whether the equation is nonlinear or stiff, the number of output
fields, and the architecture to prefer. Be honest here; wrong metadata gives a
badly tuned run, not an error.

## 3. Use it like a built-in

```python
domain = DomainSpec(spatial_dims=1, bounds=[(0.0, L)], time_domain=(0.0, T))
spec = ProblemSpec(pde_name="advection_diffusion_1d", domain=domain,
                   backend_name="torch", n_collocation=1024, n_bc_points=128,
                   max_epochs=3000, use_lbfgs_phase=False)
config = AutoOptimizer(backend, verbose=False).analyse(spec)
model = build_pinn(backend, n_input=2, n_output=1, hidden_sizes=(64, 64, 64), use_fourier=True)
residual = build_residual("advection_diffusion_1d", backend, v=v, D=D)
```

`use_fourier=True` gives the network sine/cosine inputs, which helps with
oscillatory solutions like this one.

## 4. Periodic boundary, initial condition, train

```python
periodic = BoundaryConditionSet(box(domain.bounds))
periodic.add("periodic", region=face_region(axis=0, side="min"),
             pair_region=face_region(axis=0, side="max"),
             pair_map=lambda x: x + np.array([L]), name="periodic_x")

T_ = backend.tensor
trainer = Trainer(backend, config, model, residual, collocation_points=T_(coll),
                  boundary_conditions=periodic, ic_points=T_(ic_pts), ic_values=T_(ic_val))
trainer.train()
```

The periodic condition is its own term in the log, `periodic_x=…`.

## 5. Check against the exact solution

The linked script prints the relative L2 error for its run. Treat this as a
measured diagnostic, not a promised accuracy; if the loss is still falling,
the training run has not established convergence. The example uses 3000
epochs, but you may need a different budget or configuration for your problem.

## Alternative: write the equation in LaTeX

For equations you would rather type than code, `register_latex_pde(...)` and
`build_latex_residual(...)` turn LaTeX into a registered residual. See the
"Register a PDE from LaTeX" section of the README and
[`maxwell_latex_register.py`](https://github.com/MS-AGI/PhysAI/blob/main/examples/maxwell_latex_register.py). Vector,
tensor and spinor fields need
explicit component shapes and integer indices, and the parser does not infer
metrics or index conventions for you.

For the heat and custom-PDE scripts plus the rest of the runnable collection,
see the [complete examples list](examples.md).