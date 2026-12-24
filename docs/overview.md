# What PhysResearch does for you

PhysResearch is built so that you state the physics and the library supplies the
rest: the equation (often already written), the geometry handling, the choice
of network and optimiser, the hardware plan, an independent check, and the
plots. This section explains each of those pieces, what it decides for you, and
the few lines you write to use it. The linked guides go deeper on single topics; this
section shows how they fit together.

| You provide | PhysResearch supplies |
| --- | --- |
| The equation: a registry name, LaTeX, abstract-index tensor notation (vectors, spinors, curved spaces), or a short Python residual | 59 ready-made residuals, including Maxwell-type fields, Dirac, Einstein, Gross–Pitaevskii, relativistic fluids, Navier–Stokes; LaTeX and abstract-index compilers to differentiable residuals |
| The region and the boundary and initial data | Box, ball, cylinder, torus, polygon, CSG and imported meshes; Dirichlet, Neumann, Robin and periodic conditions on any part of the boundary |
| Nothing else, to get a first answer | `autosolve`: a one-call solver that sizes itself and checks its own residual |
| A short problem description, for a neural solver | `AutoOptimizer`: architecture, learning rate, optimiser, sample counts, loss weights, precision, memory fit |
| A question about measurements | Inverse fitting of coefficients and fields; sparse discovery of an equation from gridded data |
| Trajectories of a conservative system | Hamiltonian, Lagrangian and symplectic models with the structure built in |
| A wish to check the answer | Cross-validation against Dedalus, finite differences, FiPy, FEniCS or Meep; metrics; residual maps; conservation, constraint and symmetry checks (`physresearch.verification`); N-D plots and animation |
| Spectra, stiff or shock problems, bifurcations, units, data, error bars | `physresearch.numerics`, `physresearch.domains.eigenvalues`, `physresearch.units`, `physresearch.experiment`, `physresearch.uq`: see [Tools](tools.md) |
| A problem that is not one PDE | Reference toolkits in `physresearch.domains`: quantum many-body, QFT, lattice Monte Carlo, band topology, optics, fluids and plasma, N-body, cosmology |

## Tools

Neural and classical methods, data analysis and symbolic work are all tools for physics, and none is an add-on to another.

| Tool | What it does | Read |
| --- | --- | --- |
| **Define equations** | 59 built-in equations, or your own in Python, LaTeX or tensor notation; action to Euler-Lagrange equations | [Define equations](reference.md) |
| **Describe domains** | Signed-distance geometry, CSG, imported meshes, mixed boundary conditions | [Describe domains](guide_b_and_g.md) |
| **Neural solvers** | PINN, Fourier Neural Operator, spectral-element operator, Deep Ritz, with `AutoOptimizer`, on PyTorch, JAX, TensorFlow or Paddle | [Neural solvers](tutorial1.md) |
| **Classical solvers** | `autosolve`, finite elements, shock-capturing finite volume, stiff steppers; Dedalus and other external adapters | [Classical solvers](tools.md#classical-numerics) |
| **Structured neural models** | Hamiltonian, Lagrangian and symplectic networks | [Structured neural models](guide_h_and_l.md) |
| **Operators, graphs, integral equations** | DeepONet, graph neural networks, Volterra and Fredholm solvers | [Operators, graphs, integral equations](guide_i_g_d.md) |
| **Spectra and stability** | Eigenmodes, band structures, dispersion, scattering, resonances | [Spectra and stability](tools.md#spectra-and-eigenvalues) |
| **Bifurcations and asymptotics** | Continuation, Floquet multipliers, series expansions, WKB, multiple scales | [Bifurcations and asymptotics](tools.md#continuation-and-asymptotics) |
| **Design and control** | Adjoint gradients, topology optimisation, optimal control | [Design and control](tools.md#classical-numerics) |
| **Inverse problems** | Fit unknown coefficients and fields to measurements | [Inverse problems](guide_inv.md) |
| **Equation discovery** | Sparse inference of an evolution equation from gridded data | [Equation discovery](discovery.md) |
| **Experimental data** | Instrument readers, preprocessing, signal analysis, fitting, experiment design | [Experimental data](tools.md#experimental-data) |
| **Uncertainty** | Fisher, profile likelihood, bootstrap, MCMC, error propagation | [Uncertainty](tools.md#uncertainty-quantification) |
| **Units** | Quantities, constants, dimension checks, nondimensionalisation | [Units](tools.md#units-and-dimensions) |
| **Verification** | Cross-validation, conservation, constraint and symmetry checks | [Verification](guide_val.md) |
| **Domain toolkits** | Quantum, QFT, statistical mechanics, optics, fluids, plasma, N-body, cosmology | [Domain toolkits](domains.md) |
| **Simulate and visualise** | Formula plotting, ODEs, N-D plots, animation, WorkBench | [Simulate and visualise](simulator.md) |

## 1. The equations are already written

### Registry by physics area

`PDE_REGISTRY` holds 59 equations (73 names, counting aliases and five Maxwell
reductions). Use one by name:

```python
from physresearch.core.pde_residual import build_residual

residual = build_residual("heat", backend, alpha=0.1)
```

The same name works in `ProblemSpec(pde_name="heat", ...)` and in
`autosolve(..., pde="heat", ...)`.

| Area | Registry names |
| --- | --- |
| Elliptic and static | `poisson`, `laplace`, `helmholtz`, `darcy`, `biharmonic`, `eikonal`, `stokes`, `brinkman_darcy` |
| Diffusion, reaction, pattern formation | `heat`, `reaction_diffusion`, `fisher_kpp`, `allen_cahn`, `cahn_hilliard`, `gray_scott`, `swift_hohenberg`, `fitzhugh_nagumo`, `dendritic_solidification`, `phase_field_crystal` |
| Waves | `wave`, `viscous_wave`, `klein_gordon`, `sine_gordon_2d` |
| Nonlinear transport, solitons | `advection`, `burgers`, `kdv`, `kuramoto_sivashinsky`, `kadomtsev_petviashvili`, `boussinesq_wave` |
| Fluids | `navier_stokes`, `euler`, `shallow_water_2d`, `boussinesq_convection`, `relativistic_fluid`, `quantum_relativistic_fluid` |
| Quantum, dispersive | `schrodinger`, `nls`, `bose_einstein` (Gross–Pitaevskii), `dirac`, `fermi_gas`, `complex_ginzburg_landau_2d` |
| Kinetic, condensed matter | `fokker_planck`, `drift_diffusion_poisson`, `phonon` |
| Gravity | `einstein_field` |
| Electromagnetism | `maxwell`, `maxwell_te`, `maxwell_tm`, `maxwell_1d`, `maxwell_electrostatic`, `maxwell_magnetostatic` |
| Integro-differential | `integro_differential` |

The [equation table](equations.md) lists the implemented form, outputs,
coordinate order and unit convention of every entry.

### The demanding ones, explained

**Einstein field equations** (`einstein_field`). The full nonlinear
G<sub>μν</sub> + Λg<sub>μν</sub> = 8πT<sub>μν</sub> for a general symmetric
4-D metric, with no stationarity or symmetry assumption. The network predicts
the ten independent metric components in the order
`[g_tt, g_tx, g_ty, g_tz, g_xx, g_xy, g_xz, g_yy, g_yz, g_zz]` at points
`[t, x, y, z]`. The Christoffel symbols, Riemann tensor, Ricci tensor and
scalar are built by nested automatic differentiation, so there is no
hand-derived connection for a specific ansatz. You supply a stress–energy
function and a cosmological constant for non-vacuum cases. Units are
geometric (c = G = 1) by default. Two practical notes from the source: this is
the heaviest residual in the library (use small collocation batches or
`diff_mode="forward"`), and an untrained network gives a degenerate metric, so
parameterise g = η + h(x) with h starting near zero.
[`schwarzschild_einstein_residual.py`](https://github.com/MS-AGI/PhysResearch/blob/main/examples/schwarzschild_einstein_residual.py)
fits a Schwarzschild exterior this way.

**Dirac equation** (`dirac`). The Hamiltonian form
iħ∂<sub>t</sub>ψ = (−iħc α·∇ + βmc²)ψ in 1+1, 2+1 and 3+1 dimensions. For 3+1
the four-component spinor uses the standard Dirac representation. Each complex
component is stored as an interleaved real and imaginary pair, so a 3+1-D
network has eight outputs `[u1, v1, …, u4, v4]` at points `[x, y, z, t]`.
Mass, ħ and c are keyword arguments.
[`dirac_eqn.py`](https://github.com/MS-AGI/PhysResearch/blob/main/examples/dirac_eqn.py)
trains against an exact plane wave.

**Maxwell.** Registered from its equations, with sources included as fields.
[`maxwell_latex_register.py`](https://github.com/MS-AGI/PhysResearch/blob/main/examples/maxwell_latex_register.py)
writes all eight component equations (Gauss, Ampère–Maxwell, no magnetic
charge, Faraday) in LaTeX and registers them in one call. A hand-written 1-D
version is in
[`maxwell_animation.py`](https://github.com/MS-AGI/PhysResearch/blob/main/examples/maxwell_animation.py).

**Quantum gases and relativistic fluids.** `bose_einstein` is the
Gross–Pitaevskii equation with an optional trap, `fermi_gas` closes the fluid
equations with the degenerate-Fermi pressure, `relativistic_fluid` is a perfect fluid on any fixed metric (p = h/4 by default), and
`quantum_relativistic_fluid` is a massive boson or fermion field of any spin in Madelung variables.

### Your own law: one tensor API

For anything beyond a scalar equation, one object declares the whole problem:
`CadabraTensorContext`. With it you declare

* **spaces**: `add_index_space(name, dimension, signature=..., coordinates=...,
  metric_components=...)`, for spacetime, space, or a spinor space;
* **fields**: `add_vector`, `add_spinor` (with its dimension, type and
  anticommuting flag), `add_clifford_generator` (gamma matrices), and
  `add_tensor` for any rank, with slots in different spaces and symmetries such
  as Riemann;
* **data**: `bind_components` for known metrics, connections and gamma
  matrices, and `connections=` to say which connection defines each
  covariant derivative.

You then write the equation with indices, and the same API compiles it. A
vector divergence on a space with a connection:

```python
from physresearch import CadabraTensorContext, register_tensor_latex_pde

ctx = CadabraTensorContext()
ctx.add_index_space("space", 1, coordinates=("x",), metric_components=[[1.0]])
ctx.add_vector("A", "space")
ctx.add_tensor("Gamma", (("space", "up"), ("space", "down"), ("space", "down")))
ctx.bind_components("Gamma", [[[2.0]]])

register_tensor_latex_pde(
    "divergence_A", r"\nabla_{\mu} A^{\mu} = 0",
    context=ctx, connections={"space": "Gamma"},
)
```

`build_tensor_latex_residual(...)` returns the residual directly, and
`register_tensor_latex_pde(...)` puts it in the registry, so the equation then
works with `build_residual`, `ProblemSpec`, `AutoOptimizer`, `autosolve`, inverse
fitting and cross-validation like a built-in. Scalar fields are rank-0 tensors,
so the same context covers scalar, vector, spinor and tensor equations. A
spinor example declares both the spinor space and the spacetime connection
(`psi` in `(spinor, up)`, `Gamma` in `(spinor, up) × (spacetime, down) ×
(spinor, down)`). Cadabra handles dummy indices, symmetries, Clifford products
and Fierz identities; PhysResearch expands the components and differentiates them
with the backend. `cadabra_geometry(ctx, "space")` builds the metric,
Levi-Civita connection, Riemann and Ricci expressions from your declarations,
and `cadabra_simplify` runs Cadabra's algorithms directly.

Short forms for common structure:

* **Symmetries become fewer channels.** A `symmetric`, `antisymmetric` or
  `riemann` tensor is packed into its independent components (a 4-D symmetric
  `h` uses 10 network outputs, not 16; Riemann uses 21, or 20 with
  `eliminate_cyclic=True`), and components that simplify to zero or repeat
  another one are pruned (`pack_symmetries`, `prune_trivial`).
* **Metric-derived connection.** With `metric_components` given (numbers,
  strings such as `"r^2"`, or callables), `connections="levi-civita"` derives
  the Christoffel symbols with sympy so `\nabla` is metric compatible;
  `ctx.add_levi_civita(space)` does the same explicitly. Indices are raised and
  lowered with the metric when `CadabraTensorContext(raise_lower_indices=True)`.
* **Solver column order.** `time_coordinate="t"` makes the residual read points
  as `(x, y, z, t)`, the order the solvers use, whatever the declaration order.
* **Metadata is derived.** `register_tensor_latex_pde` fills in order,
  nonlinearity and component count from the compiled residual.
* **Structured outputs.** `ProblemSpec(field_shape=(4, 4))` sets the output
  channels for PINN, FNO, DeepONet and spectral-element models too.

[`gravitational_waves_tensor.py`](https://github.com/MS-AGI/PhysResearch/blob/main/examples/gravitational_waves_tensor.py) uses these: linearized gravity in
Lorenz gauge is three index equations on a symmetric `h_{mu nu}`, trained
against an exact plane wave in about thirty lines.

Charts, gamma-matrix conventions, tetrads and spin connections stay explicit
data that you supply; the library does not guess them (the Levi-Civita
connection is derived only when you ask for it and give the metric). The engine is
optional: `pip install "physresearch[field-theory]"` (Cadabra, Linux wheels).

### Two lighter routes, no Cadabra needed

For a scalar equation, write it in LaTeX:

```python
from physresearch import register_latex_pde

register_latex_pde(
    "custom_burgers",
    r"\frac{\partial u}{\partial t} + u\frac{\partial u}{\partial x}"
    r" - \nu\frac{\partial^2 u}{\partial x^2} = 0",
    fields=("u",), coordinates=("x", "t"), parameters={"nu": 0.01},
)
```

This LaTeX parser also takes vector and tensor fields when you declare
`field_shapes` and write one scalar equation per component, as the Maxwell
example does. Or write a short Python residual: subclass `PDEResidual`, return
the residual components, and register it:

```python
from physresearch.core.pde_residual import PDEResidual, register_pde

class MyPDE(PDEResidual):
    def __init__(self, backend, k=1.0, *, diff_mode="reverse"):
        super().__init__(backend, k=k, diff_mode=diff_mode)
        self.k = k

    def __call__(self, model_fn, points):
        b = self.backend
        g = b.grad(lambda q: b.sum(model_fn(q)[..., 0]), mode=self.diff_mode)(points)
        u_x, u_t = g[..., 0], g[..., -1]
        return u_t + self.k * u_x          # advection, for illustration

register_pde("my_pde", MyPDE, meta={"order": 1, "nonlinear": False})
```

Registration is atomic and validated. After any of the three, the name is
accepted everywhere a built-in is.

## 2. Three ways to solve, from least to most effort

### One call: `autosolve`

`autosolve` solves a registered or custom residual by collocation with a
Gaussian radial-basis field and SciPy nonlinear least squares. There is no
training loop. It sizes the number of centres and residual points from the
geometry and the equation, balances the equation block against the constraint
blocks, picks the kernel width on a small pilot problem, adds regularisation
if the system is ill-conditioned, and reports its own residual.

```python
import numpy as np
from physresearch import BoundaryConditionSet, autosolve, box
from physresearch.backends import get_backend

backend  = get_backend("torch")
geometry = box([(0.0, 1.0)])                       # x in [0, 1]

bcs = BoundaryConditionSet(geometry)               # u = 0 at both ends
for end in (0.0, 1.0):
    bcs.add("dirichlet", value=lambda p: np.zeros(len(p)),
            region=lambda p, end=end: np.isclose(p[:, 0], end), name=f"x_{end}")

x0 = np.linspace(0.0, 1.0, 64)                     # u(x, 0) = sin(pi x)
solution = autosolve(
    geometry=geometry, pde="heat", residual_kwargs={"alpha": 0.1},
    backend=backend, time_domain=(0.0, 1.0), boundary_conditions=bcs,
    ic_points=np.column_stack([x0, np.zeros_like(x0)]), ic_values=np.sin(np.pi * x0),
)
```

The result is a dictionary: `coordinates` and `values` (a dict of named
fields on an evaluation grid), `model_fn` (a callable you can evaluate
anywhere), `residual_norm` and `validation_residual_norm`, and `diagnostics`.
On one CPU run of this exact script the solve took about 6 seconds and the
relative L2 error against e<sup>−απ²t</sup> sin(πx) was about 3×10⁻⁶; your
numbers will depend on the machine and the problem.

Use it for a quick, smooth-problem answer on any geometry, or as the
independent reference for a neural solution. By default it raises if it did not
converge (`require_convergence=True`). Convergence still depends on the
equation, the constraints and the geometry.

### A neural solver with an automatic plan: `AutoOptimizer`

Describe the problem and let `AutoOptimizer` plan everything else:

```python
from physresearch import AutoOptimizer, DomainSpec, ProblemSpec
from physresearch.backends import get_backend

backend = get_backend("torch", device="auto")
domain  = DomainSpec(spatial_dims=1, bounds=[(0.0, 1.0)], time_domain=(0.0, 1.0))
spec    = ProblemSpec(pde_name="heat", domain=domain)
config  = AutoOptimizer(backend, hardware="auto").analyse(spec)
```

`analyse` prints a summary and returns a frozen `RuntimeConfig`. This is real
output for the heat equation on a two-thread CPU:

```
  Stiffness proxy κ        : 0.345
  Architecture             : PINN
  Layer sizes              : (2, 128, 128, 128, 128, 128, 1)
  Activation               : tanh
  Residual connections     : True
  Optimizer                : adam  lr=8.62e-04
  Scheduler                : cosine
  Collocation pts          : 4096
  Boundary pts             : 1024
  Loss weights             : {'pde': 1.0, 'bc': 134.5, 'ic': 6.72, 'data': 1.0}
  Loss strategy            : grad_norm  (every 1000 steps)
  RAR enabled              : False  (interval=2000)
  L-BFGS phase             : True
  Precision                : float32
  Hardware                 : device=cpu  threads=2
  Memory (est. / budget)   : 0.23 GiB / 4.19 GiB
```

In physics terms, each line is a decision you would otherwise make by trial
and error:

* **Stiffness proxy κ** is a 0–1 score from the equation order,
  nonlinearity, stiffness flag, domain aspect ratio and time horizon. A larger
  κ pushes the plan toward a smaller step size, float64 and an L-BFGS polish.
* **Architecture**: with `model_arch="auto"` it chooses between a
  Fourier-feature PINN and a Fourier Neural Operator from the equation's
  metadata and the domain. You can name any architecture directly: `"pinn"`,
  `"fno"`, `"spectral_element"`, `"hnn"`, `"lnn"`, `"field_lnn"` or
  `"deep_ritz"`.
* **Network size, activation and skips** scale with the equation's
  complexity.
* **Optimiser and schedule** are Adam with a cosine schedule, optionally
  followed by L-BFGS fine-tuning.
* **Collocation and boundary points** scale with the dimension and the
  equation order.
* **Loss weights** start from literature priors (the boundary and
  initial-condition terms are weighted up) and, with
  `loss_strategy="auto"`, are rebalanced during training from gradient norms.
* **RAR** (residual-adaptive refinement) adds points where the residual is
  largest, when the problem calls for it.
* **Precision** is float64 for stiff problems and float32 otherwise.
* **Hardware** (opt-in with `hardware="auto"`) fits point counts, batch size
  and network size to the device's free memory, falls back from float64 where
  a device has none, and sets CPU threads from the container's quota. Every
  decision is listed in `config.training.hardware_notes`.

Everything is overridable through `ProblemSpec` (`n_collocation`,
`n_bc_points`, `max_epochs`, `target_loss`, `use_lbfgs_phase`,
`loss_strategy`, `extra_params`). A count you set yourself is never changed by
the planner.

Then you supply the sample points and train. The shipped examples show the
whole pattern with the plan applied end to end (via
[`examples/tutorial_heat_equation.py`](https://github.com/MS-AGI/PhysResearch/blob/main/examples/tutorial_heat_equation.py)):

```python
from physresearch.trainer import Trainer

trainer = Trainer(backend, config, model, residual,
                  collocation_points=T(coll),
                  boundary_conditions=bcs, n_bc_samples=config.training.n_bc_points,
                  ic_points=T(ic_pts), ic_values=T(ic_val))
history = trainer.train(save_path="checkpoints/heat.npz")
```

Boundary conditions can come from a `BoundaryConditionSet` over any geometry
(sampled on the real boundary), or be given as explicit points and values as
in [Tutorial 1](tutorial1.md). `train` logs `pde=`, `bc=`, `ic=` (and `data=`)
separately, optionally shows a live terminal dashboard, and can write a PDF
training report.

### Your own model on your own law

Everything above works the same for a residual you registered in section 1.
That is the intended route for new physics: write or compile the residual
once, then use `autosolve`, `AutoOptimizer`, inverse fitting and
cross-validation unchanged.

## 3. Geometry and boundary conditions

A `Geometry` is a signed-distance description. Primitives: `box`, `ball`,
`cylinder`, `torus`, `polygon`, half-spaces, ellipsoids and capsules.
Combinators: `union`, `intersection`, `difference`, `smooth_union`, `invert`.
Any plain Python function can be a signed-distance function, and
`geometry_from_file(...)` loads `.stl`, `.obj`, `.ply` and `.off` meshes.

```python
from physresearch import ball, box, difference

plate = difference(box([(-1, 1), (-1, 1)]), ball((0.0, 0.0), 0.3))   # square with a hole
```

`DomainSpec(geometry=plate, bounds=...)` makes sampling follow the true shape.
A `BoundaryConditionSet` attaches Dirichlet, Neumann, Robin or periodic
conditions to any region (`face_region(axis, side)`, `everywhere`, or your own
predicate), each with its own value function. Hard constraints can also build
a condition into the ansatz so it holds exactly.
See [Boundaries and geometry](guide_b_and_g.md).

## 4. Beyond a forward solve

### Fit unknown coefficients to measurements

Mark the unknowns, supply the observations, and the network and the
coefficient are fitted together:

```python
from physresearch.core.inverse import TrainableCoefficient
from physresearch.core.pde_residual import HeatResidual

trainer = Trainer(
    backend, config, model, HeatResidual(backend, alpha=0.05),   # deliberate wrong guess
    collocation_points=collocation_points,
    data_points=observation_points, data_values=observed_values,
    trainable_coefficients=[TrainableCoefficient("alpha", initial=0.05, positive=True)],
)
history = trainer.train()
print(trainer.coefficients["alpha"])
```

`TrainableField` learns a coefficient that varies in space. The measurements
must actually determine the coefficient; see
[Inverse problems](guide_inv.md).

### Discover the equation from field data

`discover_pde` takes a gridded field (time last), builds a library of
candidate terms (derivatives and powers), and selects a sparse equation by
regression, with a weak form for noisy data:

```python
from physresearch.core.discovery import discover_pde

result = discover_pde(u, [x, t], fields=["u"], periodic=True,
                      method="weak", max_derivative=2, max_power=1)
print(result.summary())      # terms, coefficients, uncertainty, held-out error
print(result.to_latex())
residual = result.to_residual(backend)    # use the discovered law like any other
```

See [Data-to-PDE discovery](discovery.md).

For data that depend on time only, `discover_ode` in `physresearch.core` does the same for a sparse polynomial ODE system, first or second order in time, and its result has a `simulate` method to roll the discovered model out. It needs only NumPy and SciPy.

### Conservative dynamics

For trajectory data from a system with a conserved structure, `HNN` learns a
scalar Hamiltonian H(q, p), `LNN` a Lagrangian L(q, q̇), and `SympNet` a
symplectic map, so the structure comes from how the network is differentiated
rather than from a penalty. Field Lagrangians use `LagrangianFieldNetwork`
with an Euler–Lagrange residual. `DeepRitz` minimises an energy functional.
See [Hamiltonian and Lagrangian models](guide_h_and_l.md).

### Integral equations, operators and meshes

`physresearch.integro` solves Volterra and Fredholm equations classically and with
PINNs. `build_deeponet` learns operators from input functions to solutions.
`build_gnn` and `knn_graph` handle meshes and point clouds. See
[Integral equations](guide_i_g_d.md) and [Graph neural networks](guide_i_g_d.md#graph-neural-networks).

### Reference domain toolkits

`physresearch.domains` collects NumPy/SciPy-only toolkits for problems that are not a
single PDE residual: angular-momentum algebra, few- and many-body quantum
mechanics (exact diagonalisation, Lindblad, circuits, DMRG), quantum field theory
building blocks, lattice Monte Carlo, SDEs and Fokker-Planck, band topology,
optics, fluids and plasma, N-body dynamics, and cosmology. Use them as independent
references for a trained network, or as a source of data. See
[Domain toolkits](domains.md).

## 5. Check the answer inside the same workflow

`Trainer.cross_validate(...)` runs an independent classical solve and compares
it with the trained network on the same points, returning absolute and
relative L2 errors:

```python
metrics = trainer.cross_validate(
    domain_type="chebyshev", bounds=(0.0, 1.0), variables=["u"],
    equations=["dt(u) - dx(dx(u)) = 0"], bcs=["left(u) = 0", "right(u) = 0"],
    ics={"u": lambda x: np.sin(np.pi * x)}, stop_time=0.1, grid_points=128,
)
# {"u_l2_abs": ..., "u_l2_rel": ..., "u_n_compared": ...}
```

Box domains use Dedalus. For arbitrary geometry the reference is a
sparse embedded-boundary finite-difference solve or `autosolve`. FiPy, FEniCS,
FEniCSx and Meep are available through `solver_method=`. For the classical
stack, run `python -m physresearch.solver_setup` once (it creates a separate Conda
environment); nothing installs on `pip install physresearch`.

Alongside it: `relative_l2_error`, `relative_linf_error`, `rmse` and
`compute_metrics` in `physresearch.utils`; `plot_residual_field` to see where a
solution is furthest from the law; `plot_spectrum`; and N-dimensional slicing,
projection, isosurfaces and animation in `physresearch.visualization_nd`.
Conservation laws, constraints and symmetries are checked on the returned
field by `physresearch.verification`: `check_conservation` (energy, norm or momentum
drift in time, or along a trajectory with `check_conservation_trajectory`),
`check_divergence_free`, `check_gauss_law` and the gauge-condition checks,
`check_einstein_equations`, `check_equivariance` and `find_lie_symmetries`.
Each returns a PASS/FAIL report with the numbers behind it, built on a
`GriddedSolution` that accepts plain arrays, a callable or `autosolve` output.
It needs only NumPy and SciPy. [Validating a solution](guide_val.md#check-the-physics-with-physresearchverification) lists the checks.

## 6. Installation, backends and tools

```bash
pip install "physresearch[torch]"         # also [jax], [tensorflow], [paddle], [all]
pip install "physresearch[field-theory]"  # Cadabra tensor algebra (Linux)
python -m physresearch.solver_setup       # classical solvers, in a Conda environment
```

One abstract backend runs PyTorch, JAX, TensorFlow or PaddlePaddle, so a
residual is written once. `physresearch[dashboard]` adds a live terminal dashboard,
and `physresearch[chat]` a local chat panel. `simulate(...)` plots formulas with
NumPy and SciPy only. The [WorkBench](https://physai-workbench.vercel.app)
generates complete PhysResearch scripts from a geometry, an equation and a method,
and can run them against a local runtime started with `physresearch-workbench`
(`pip install "physresearch[workbench-local]"`).

## What it does not do

* Solvers and residuals take plain numbers. `physresearch.units` can check dimensions,
  convert units and nondimensionalise, but only where you call it.
* A neural solution lowers sampled residuals; it does not prove the equation
  holds everywhere. Check it as in section 5.
* On a plain forward problem a spectral or finite-element code can be faster
  and more accurate. Cross-validation exists so that comparison is cheap.
* Sharp fronts, multi-scale solutions, long horizons and fourth-order
  equations need more effort than the defaults.