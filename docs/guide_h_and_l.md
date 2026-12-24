# Hamiltonian and Lagrangian models

The PDE route (see [Tutorial 1](tutorial1.md)) starts from an
equation you know. This route is for the other situation: you have
**trajectory or vector-field data** from a system with a conserved structure,
and you want a model that respects that structure *by construction* rather
than hoping the optimiser finds it.

| Model | What the network represents | What you feed it | What structure is guaranteed |
| --- | --- | --- | --- |
| `HNN` (Hamiltonian NN) | a scalar H(q, p) | states and their time derivatives | its continuous canonical vector field conserves H when followed exactly; fitting and numerical integration introduce errors |
| `LNN` (Lagrangian NN) | a scalar L(q, q̇) | states `[q, q̇]` and accelerations `q̈` | dynamics come from the Euler–Lagrange equations |
| `SympNet` | a symplectic map z(t) → z(t+Δt) | whole trajectories | each learned step is symplectic by construction; symplecticity does not imply exact energy conservation |
| `DeepRitz` | a field u(x) | sample points of the domain | the field minimises an energy functional you supply |

The learned object is the scalar (H or L), so Hamiltonian/Lagrangian structure
is built into how the network is differentiated, not added as a penalty.
Symplecticity likewise constrains the SympNet map; none of these statements
guarantees exact energy conservation by a finite-step numerical rollout.

Runnable versions of everything below live in
[`hamiltonian_dynamics.py`](https://github.com/MS-AGI/PhysResearch/blob/main/examples/hamiltonian_dynamics.py),
[`lagrangian_dynamics.py`](https://github.com/MS-AGI/PhysResearch/blob/main/examples/lagrangian_dynamics.py) and
[`deep_ritz_poisson.py`](https://github.com/MS-AGI/PhysResearch/blob/main/examples/deep_ritz_poisson.py).

## Hamiltonian network (HNN)

State layout is canonical: `z = [q₁…q_d, p₁…p_d]`, so the input width is `2d`.
You train on measured vector fields `[q̇, ṗ]`:

```python
from physresearch.backends.torch_backend import TorchBackend
from physresearch.core.auto_optimizer import AutoOptimizer, DomainSpec, ProblemSpec
from physresearch.models import HNN
from physresearch.trainer import Trainer

backend = TorchBackend()
problem = ProblemSpec(
    pde_name="hamiltonian",
    domain=DomainSpec(spatial_dims=2, bounds=[(-1.5, 1.5), (-1.5, 1.5)]),  # 2*d = 2
    model_arch="hnn", backend_name="torch", max_epochs=300, use_lbfgs_phase=False,
)
config = AutoOptimizer(backend).analyse(problem)
hnn = HNN(backend, config.model.layer_sizes, activation=config.model.activation)

# states: (N, 2d) array of [q, p];  vector_fields: (N, 2d) array of [q_dot, p_dot]
trainer = Trainer(backend, config, hnn,
                  data_points=backend.tensor(states),
                  data_values=backend.tensor(vector_fields))
history = trainer.train()
```

No PDE residual and no collocation points are involved. After training, the
network's scalar output is the learned Hamiltonian (up to an additive
constant, which is unobservable), and its canonical gradient is the vector
field.

## Lagrangian network (LNN)

The network represents L(q, q̇). Accelerations follow from the
Euler–Lagrange equation by solving  (∂²L/∂q̇∂q̇) q̈ = ∂L/∂q − (∂²L/∂q̇∂q) q̇.

* `DomainSpec.spatial_dims` is `2d` for `d` generalised coordinates.
* Inputs are rows `[q, q̇]` (or `[q, q̇, t]` for an explicitly time-dependent
  Lagrangian, with `DomainSpec.time_domain` set); targets are `q̈`.
* **The velocity Hessian ∂²L/∂q̇² must be nonsingular** where you use the
  model. A constrained or singular (gauge) Lagrangian needs a reduced
  formulation first.

## SympNet: exact structure-preserving time stepping

`SympNet` learns the flow map over a fixed step Δt from whole trajectories,
with each layer symplectic by construction. Use `SympNetTrainer` with an array
`trajectories` of shape `(n_trajectories, n_times, 2d)`; whole trajectories can
be held out for validation (`val_fraction`). Supplying a `hamiltonian` and an
`energy_weight` adds an optional penalty on energy drift over the rollout.

## Fields (continuum theories)

* **Field LNN.** For a Lagrangian *density* ℒ(φ, ∂φ, x), build the model with
  `build_field_lnn(backend, coordinate_dim=D, field_shape=...)`, supply a
  callback `density(field, field_gradient, coordinates)`, and train the
  Euler–Lagrange residual at collocation points. The callback must include
  the metric and measure, and the generic residual assumes a *first-order*
  density.
* **Canonical field dynamics.** Discretise or truncate the field into modes,
  then use `pack_field_phase_space` to build `[q, p]` inputs for HNN/SympNet.
  The Hamiltonian must then include the spatial operator and quadrature
  measure.
* **Deep Ritz.** Minimise an energy functional directly instead of an
  equation. For −Δu = f the density is ½|∇u|² − f u, and
  `DeepRitzTrainer(energy_density=…)` accepts any density you can write with
  the backend's differentiable operations. Use `domain_volume` (or
  `integration_weights`) so the sample average approximates the integral.
  Dirichlet data can be imposed as a boundary penalty
  (`boundary_points`, `boundary_values`, `boundary_weight`) or as a hard
  constraint.

## When to prefer this route

Choose HNN/LNN/SympNet when long-time energy or phase-space behaviour matters
more than pointwise accuracy over a short time. A generic network can fit
short trajectories well and still drift in energy after many periods; these
models are designed to avoid that.