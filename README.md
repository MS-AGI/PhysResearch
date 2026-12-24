# PhysResearch

**A research framework for physics and mathematics: define, simulate, solve, fit and discover equations.**

[![PyPI version](https://img.shields.io/pypi/v/physresearch.svg)](https://pypi.org/project/physresearch/)
[![Python Version](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![License: AGPL-3.0](https://img.shields.io/badge/AGPL_License_3.0-indigo.svg)](https://opensource.org/licenses/agpl-3-0)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.17214724.svg)](https://doi.org/10.5281/zenodo.17214724)
![PyPI - Total Downloads](https://img.shields.io/pypi/dw/physresearch?color=blue&label=Weekly%20Downloads)
[![Socket Badge](https://badge.socket.dev/pypi/package/physresearch?artifact_id=tar-gz)](https://badge.socket.dev/pypi/package/physresearch?artifact_id=tar-gz)
[![▶ Open Site](https://img.shields.io/badge/Site_-View%20the%20site-FFDB3A)](https://ms-agi.github.io/PhysResearch/)
[![▶ Open WorkBench](https://img.shields.io/badge/WorkBench_&_Demo-View%20the%20WorkBench-FFDB3A)](https://physai-workbench.vercel.app)

PhysResearch works from the physics: an equation, a domain, and boundary and initial data. Equations come from a registry of 59, from your own Python, or from LaTeX and tensor notation. Solve them with neural methods (PINNs, Fourier Neural Operators, a spectral-element operator, Deep Ritz, Hamiltonian, Lagrangian and symplectic networks) on PyTorch, JAX, TensorFlow or PaddlePaddle, or with classical solvers (native finite elements, finite volume and stiff steppers, embedded-boundary finite differences, Dedalus). Analyse spectra and bifurcations, process experimental data with uncertainties and units, and derive field equations from an action. Describe the domain with signed-distance geometry or imported meshes, fit unknown coefficients to measurements, discover equations from gridded data, and cross-check one answer against another.

**[Install](https://github.com/MS-AGI/PhysResearch#installation)** · **[Quick start](https://github.com/MS-AGI/PhysResearch#quick-start)** · **[Documentation](https://github.com/MS-AGI/PhysResearch/blob/main/docs/index.md)** · **[Project site](https://ms-agi.github.io/PhysResearch/)** · **[WorkBench](https://physai-workbench.vercel.app)** · **[Cite](https://github.com/MS-AGI/PhysResearch#citation)**

If you use PhysResearch, neural operators, or its cross-validation tools in academic work, please cite [DOI 10.5281/zenodo.17214724](https://doi.org/10.5281/zenodo.17214724).

## Start here

| If you want to… | Read |
| --- | --- |
| See how a physical problem maps onto PhysResearch, and when to trust a result | [Concepts: from a physical problem to a checked solution](https://github.com/MS-AGI/PhysResearch/blob/main/docs/concepts.md) |
| Plot an equation or explore special functions interactively | [Simulator and graphing dashboard](https://github.com/MS-AGI/PhysResearch/blob/main/docs/simulator.md) |
| Browse and run the checked-in examples | [Runnable examples](https://github.com/MS-AGI/PhysResearch/blob/main/docs/examples.md) |
| Infer a governing PDE from gridded measurements | [Data-to-PDE discovery](https://github.com/MS-AGI/PhysResearch/blob/main/docs/discovery.md) |
| Compare training workloads and supported backends | [Performance benchmarks](https://github.com/MS-AGI/PhysResearch/blob/main/docs/benchmarks.md) |
| Fit training to your GPU/CPU memory and precision support | [Hardware-aware training](https://github.com/MS-AGI/PhysResearch/blob/main/docs/hardware.md) |
| Solve your first problem end-to-end (heat equation, checked against the exact answer) | [Tutorial 1: the heat equation](https://github.com/MS-AGI/PhysResearch/blob/main/docs/tutorial1.md) |
| Solve *your own* equation, not one from the built-in list | [Tutorial 2: register your own PDE](https://github.com/MS-AGI/PhysResearch/blob/main/docs/tutorial2.md) |
| Put boundary conditions on a non-rectangular domain | [Boundary conditions and geometry](https://github.com/MS-AGI/PhysResearch/blob/main/docs/guide_b_and_g.md) |
| Learn Hamiltonian/Lagrangian dynamics or symplectic flow maps | [Hamiltonian and Lagrangian models](https://github.com/MS-AGI/PhysResearch/blob/main/docs/guide_h_and_l.md) |
| Work on meshes and point clouds | [Graph neural networks](https://github.com/MS-AGI/PhysResearch/blob/main/docs/guide_i_g_d.md#graph-neural-networks) |
| Map input functions to solutions (operator learning) | [Integral equations and operator learning](https://github.com/MS-AGI/PhysResearch/blob/main/docs/guide_i_g_d.md#deeponet) |
| Solve Volterra or Fredholm integral equations | [Integral equations and operator learning](https://github.com/MS-AGI/PhysResearch/blob/main/docs/guide_i_g_d.md#integro-differential-equations) |
| Fit an unknown coefficient (diffusivity, coupling, …) to measurements | [Inverse problems](https://github.com/MS-AGI/PhysResearch/blob/main/docs/guide_inv.md) |
| Decide whether a trained network is right, including conservation laws and symmetries | [Validating a solution](https://github.com/MS-AGI/PhysResearch/blob/main/docs/guide_val.md) |
| Use a ready-made reference: spin chains, QFT, lattice Monte Carlo, band structure, optics, fluids, N-body | [Domain toolkits](https://github.com/MS-AGI/PhysResearch/blob/main/docs/domains.md) |
| Use units, eigen-solvers, classical numerics, experimental data or uncertainties | [Tools](https://github.com/MS-AGI/PhysResearch/blob/main/docs/tools.md) |
| Look up a built-in equation, its sign conventions and its field ordering | [Equation reference](https://github.com/MS-AGI/PhysResearch/blob/main/docs/reference.md) |
| Look up a numerical or machine-learning term | [Glossary](https://github.com/MS-AGI/PhysResearch/blob/main/docs/glossary.md) |
| Fix an error or a bad result | [Troubleshooting](https://github.com/MS-AGI/PhysResearch/blob/main/docs/troubleshooting.md) |

## Tools

Neural and classical methods, data analysis and symbolic work are all tools for physics, and none is an add-on to another.

| Tool | What it does | Read |
| --- | --- | --- |
| **Define equations** | 59 built-in equations, or your own in Python, LaTeX or tensor notation; action to Euler-Lagrange equations | [Define equations](https://github.com/MS-AGI/PhysResearch/blob/main/docs/reference.md) |
| **Describe domains** | Signed-distance geometry, CSG, imported meshes, mixed boundary conditions | [Describe domains](https://github.com/MS-AGI/PhysResearch/blob/main/docs/guide_b_and_g.md) |
| **Neural solvers** | PINN, Fourier Neural Operator, spectral-element operator, Deep Ritz, with `AutoOptimizer`, on PyTorch, JAX, TensorFlow or Paddle | [Neural solvers](https://github.com/MS-AGI/PhysResearch/blob/main/docs/tutorial1.md) |
| **Classical solvers** | `autosolve`, finite elements, shock-capturing finite volume, stiff steppers; Dedalus and other external adapters | [Classical solvers](https://github.com/MS-AGI/PhysResearch/blob/main/docs/tools.md#classical-numerics) |
| **Structured neural models** | Hamiltonian, Lagrangian and symplectic networks | [Structured neural models](https://github.com/MS-AGI/PhysResearch/blob/main/docs/guide_h_and_l.md) |
| **Operators, graphs, integral equations** | DeepONet, graph neural networks, Volterra and Fredholm solvers | [Operators, graphs, integral equations](https://github.com/MS-AGI/PhysResearch/blob/main/docs/guide_i_g_d.md) |
| **Spectra and stability** | Eigenmodes, band structures, dispersion, scattering, resonances | [Spectra and stability](https://github.com/MS-AGI/PhysResearch/blob/main/docs/tools.md#spectra-and-eigenvalues) |
| **Bifurcations and asymptotics** | Continuation, Floquet multipliers, series expansions, WKB, multiple scales | [Bifurcations and asymptotics](https://github.com/MS-AGI/PhysResearch/blob/main/docs/tools.md#continuation-and-asymptotics) |
| **Design and control** | Adjoint gradients, topology optimisation, optimal control | [Design and control](https://github.com/MS-AGI/PhysResearch/blob/main/docs/tools.md#classical-numerics) |
| **Inverse problems** | Fit unknown coefficients and fields to measurements | [Inverse problems](https://github.com/MS-AGI/PhysResearch/blob/main/docs/guide_inv.md) |
| **Equation discovery** | Sparse inference of an evolution equation from gridded data | [Equation discovery](https://github.com/MS-AGI/PhysResearch/blob/main/docs/discovery.md) |
| **Experimental data** | Instrument readers, preprocessing, signal analysis, fitting, experiment design | [Experimental data](https://github.com/MS-AGI/PhysResearch/blob/main/docs/tools.md#experimental-data) |
| **Uncertainty** | Fisher, profile likelihood, bootstrap, MCMC, error propagation | [Uncertainty](https://github.com/MS-AGI/PhysResearch/blob/main/docs/tools.md#uncertainty-quantification) |
| **Units** | Quantities, constants, dimension checks, nondimensionalisation | [Units](https://github.com/MS-AGI/PhysResearch/blob/main/docs/tools.md#units-and-dimensions) |
| **Verification** | Cross-validation, conservation, constraint and symmetry checks | [Verification](https://github.com/MS-AGI/PhysResearch/blob/main/docs/guide_val.md) |
| **Domain toolkits** | Quantum, QFT, statistical mechanics, optics, fluids, plasma, N-body, cosmology | [Domain toolkits](https://github.com/MS-AGI/PhysResearch/blob/main/docs/domains.md) |
| **Simulate and visualise** | Formula plotting, ODEs, N-D plots, animation, WorkBench | [Simulate and visualise](https://github.com/MS-AGI/PhysResearch/blob/main/docs/simulator.md) |

---

> **Two views of this README:** [For physicists](https://github.com/MS-AGI/PhysResearch#part-1-for-physicists) · [For scientific-ML practitioners](https://github.com/MS-AGI/PhysResearch#part-2-for-scientific-ml-practitioners). (The interactive toggle is on the [project site](https://ms-agi.github.io/PhysResearch/).)

# Part 1: For physicists

### From Field Equations to Checked Solutions

Write the equation as you would on paper, set the domain and the boundary and initial data, then simulate, solve, fit or discover, and check the answer against the physics.

<table>
  <tr>
    <td><a href="https://github.com/MS-AGI/PhysResearch/blob/main/docs/tutorial1.md"><img src="https://img.shields.io/badge/First_Problem-Heat_Equation-4F46E5?style=for-the-badge" alt="Tutorial: heat equation"></a></td>
    <td><a href="https://github.com/MS-AGI/PhysResearch/blob/main/docs/tutorial2.md"><img src="https://img.shields.io/badge/Your_Equation-Register_It-0F766E?style=for-the-badge" alt="Register your own equation"></a></td>
    <td><a href="https://github.com/MS-AGI/PhysResearch/blob/main/docs/simulator.md"><img src="https://img.shields.io/badge/Simulator-Graph_It-F59E0B?style=for-the-badge" alt="Equation simulator"></a></td>
    <td><a href="https://github.com/MS-AGI/PhysResearch/blob/main/docs/guide_val.md"><img src="https://img.shields.io/badge/Validation-Check_It-BE123C?style=for-the-badge" alt="Validate a solution"></a></td>
  </tr>
</table>

*Start here if you think in equations, boundary conditions and Lagrangians rather than in network architectures. Part 2, below, describes the same library for scientific-ML practitioners.*

PhysResearch is built so that you state the physics and the library supplies the
rest: the equation (often already written), the geometry handling, the choice
of network and optimiser, the hardware plan, an independent check, and the
plots. This section explains each of those pieces, what it decides for you, and
the few lines you write to use it. The linked guides go deeper on single topics; this
section shows how they fit together.

| You provide | PhysResearch supplies |
| --- | --- |
| The equation: a registry name, LaTeX, tensor notation, or a short Python residual | 59 ready-made residuals, including Maxwell-type fields, Dirac, Einstein, Gross–Pitaevskii, relativistic fluids, Navier–Stokes; LaTeX and abstract-index compilers to differentiable residuals |
| The region and the boundary and initial data | Box, ball, cylinder, torus, polygon, CSG and imported meshes; Dirichlet, Neumann, Robin and periodic conditions on any part of the boundary |
| Nothing else, to get a first answer | `autosolve`: a one-call solver that sizes itself and checks its own residual |
| A short problem description, for a neural solver | `AutoOptimizer`: architecture, learning rate, optimiser, sample counts, loss weights, precision, memory fit |
| A question about measurements | Inverse fitting of coefficients and fields; sparse discovery of an equation from gridded data |
| Trajectories of a conservative system | Hamiltonian, Lagrangian and symplectic models with the structure built in |
| A wish to check the answer | Cross-validation against Dedalus, finite differences, FiPy, FEniCS or Meep; metrics; residual maps; conservation, constraint and symmetry checks (`physresearch.verification`); N-D plots and animation |
| Spectra, stiff or shock problems, bifurcations | `physresearch.domains.eigenvalues`, `physresearch.numerics` (finite elements, finite volume, implicit steppers, continuation, asymptotics, adjoint design) |
| Units, instrument data, error bars | `physresearch.units`, `physresearch.experiment`, `physresearch.uq` |
| A problem that is not one PDE | Reference toolkits in `physresearch.domains`: quantum many-body, QFT, lattice Monte Carlo, band topology, optics, fluids and plasma, N-body, cosmology |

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

The [equation table](https://github.com/MS-AGI/PhysResearch/blob/main/docs/equations.md) lists the implemented form, outputs,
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

### Your own law, three ways

**1. LaTeX, for scalar equations.**
`register_latex_pde` compiles a LaTeX equation into a differentiable residual
and registers it, so it behaves like a built-in:

```python
from physresearch import register_latex_pde

register_latex_pde(
    "custom_burgers",
    r"\frac{\partial u}{\partial t} + u\frac{\partial u}{\partial x}"
    r" - \nu\frac{\partial^2 u}{\partial x^2} = 0",
    fields=("u",), coordinates=("x", "t"), parameters={"nu": 0.01},
)
```

For vector or tensor fields declare `field_shapes` and write one scalar
equation per component, as in the Maxwell example.

**2. Abstract-index tensor notation.** With the optional Cadabra engine
(`pip install "physresearch[field-theory]"`), declare an index space, tensors,
metric and connection, and write the equation with indices:

```python
from physresearch import CadabraTensorContext, build_tensor_latex_residual

ctx = CadabraTensorContext()
ctx.add_index_space("space", 1, coordinates=("x",), metric_components=[[1.0]])
ctx.add_tensor("A", (("space", "up"),))
ctx.add_tensor("Gamma", (("space", "up"), ("space", "down"), ("space", "down")))
ctx.bind_components("Gamma", [[[2.0]]])
divergence = build_tensor_latex_residual(
    r"\nabla_{\mu} A^{\mu} = 0", backend, context=ctx,
    connections={"space": "Gamma"},
)
```

Cadabra handles dummy indices, symmetries, Clifford products and Fierz
identities; PhysResearch expands the components and differentiates them with the
backend. Symmetric, antisymmetric and Riemann tensors are packed into their
independent channels, `connections="levi-civita"` derives the Christoffel symbols
from the metric, and `time_coordinate="t"` matches the solvers' point order;
see [`gravitational_waves_tensor.py`](https://github.com/MS-AGI/PhysResearch/blob/main/examples/gravitational_waves_tensor.py)
for linearized gravity on a symmetric `h_{mu nu}`. Gamma matrices, tetrads and
other connections stay explicit data that you supply.

**3. A short Python residual.** Subclass `PDEResidual`, return the residual
components, and register it with a few hints for `AutoOptimizer`:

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

Registration is atomic and validated. After it, `build_residual("my_pde", ...)`,
`ProblemSpec(pde_name="my_pde", ...)`, `AutoOptimizer` and `autosolve` all
accept the name.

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
in [Tutorial 1](https://github.com/MS-AGI/PhysResearch/blob/main/docs/tutorial1.md). `train` logs `pde=`, `bc=`, `ic=` (and `data=`)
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
See [Boundaries and geometry](https://github.com/MS-AGI/PhysResearch/blob/main/docs/guide_b_and_g.md).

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
[Inverse problems](https://github.com/MS-AGI/PhysResearch/blob/main/docs/guide_inv.md).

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

See [Data-to-PDE discovery](https://github.com/MS-AGI/PhysResearch/blob/main/docs/discovery.md).

For data that depend on time only, `discover_ode` in `physresearch.core` does the same for a sparse polynomial ODE system, first or second order in time, and its result has a `simulate` method to roll the discovered model out. It needs only NumPy and SciPy.

### Conservative dynamics

For trajectory data from a system with a conserved structure, `HNN` learns a
scalar Hamiltonian H(q, p), `LNN` a Lagrangian L(q, q̇), and `SympNet` a
symplectic map, so the structure comes from how the network is differentiated
rather than from a penalty. Field Lagrangians use `LagrangianFieldNetwork`
with an Euler–Lagrange residual. `DeepRitz` minimises an energy functional.
See [Hamiltonian and Lagrangian models](https://github.com/MS-AGI/PhysResearch/blob/main/docs/guide_h_and_l.md).

### Integral equations, operators and meshes

`physresearch.integro` solves Volterra and Fredholm equations classically and with
PINNs. `build_deeponet` learns operators from input functions to solutions.
`build_gnn` and `knn_graph` handle meshes and point clouds. See
[Integral equations](https://github.com/MS-AGI/PhysResearch/blob/main/docs/guide_i_g_d.md) and [Graph neural networks](https://github.com/MS-AGI/PhysResearch/blob/main/docs/guide_i_g_d.md#graph-neural-networks).

### Reference domain toolkits

`physresearch.domains` collects NumPy/SciPy-only toolkits for problems that are not a
single PDE residual: angular-momentum algebra, few- and many-body quantum
mechanics (exact diagonalisation, Lindblad, circuits, DMRG), quantum field theory
building blocks, lattice Monte Carlo, SDEs and Fokker-Planck, band topology,
optics, fluids and plasma, N-body dynamics, and cosmology. Use them as independent
references for a trained network, or as a source of data.
Import one area at a time (`from physresearch.domains import quantum`). See
[Domain toolkits](https://github.com/MS-AGI/PhysResearch/blob/main/docs/domains.md).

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
Each returns a PASS/FAIL report with the numbers behind it. A
`GriddedSolution` accepts plain arrays, a callable or `autosolve` output, and
only NumPy and SciPy are needed.
[Validating a solution](https://github.com/MS-AGI/PhysResearch/blob/main/docs/guide_val.md#check-the-physics-with-physresearchverification) lists the checks.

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

## Where to read more

| I want to… | Read |
| --- | --- |
| plot an equation or explore special functions interactively | [Simulator and graphing dashboard](https://github.com/MS-AGI/PhysResearch/blob/main/docs/simulator.md) |
| see how a physical problem maps onto PhysResearch, and when to trust a result | [Concepts](https://github.com/MS-AGI/PhysResearch/blob/main/docs/concepts.md) |
| solve a first problem, checked against its exact answer | [Tutorial 1: the heat equation](https://github.com/MS-AGI/PhysResearch/blob/main/docs/tutorial1.md) |
| solve my own equation, from Python, LaTeX or tensor notation | [Tutorial 2: register your own PDE](https://github.com/MS-AGI/PhysResearch/blob/main/docs/tutorial2.md) |
| use a non-rectangular domain or mixed boundary conditions | [Boundaries and geometry](https://github.com/MS-AGI/PhysResearch/blob/main/docs/guide_b_and_g.md) |
| fit an unknown coefficient (diffusivity, wave speed, coupling) to data | [Inverse problems](https://github.com/MS-AGI/PhysResearch/blob/main/docs/guide_inv.md) |
| infer a governing equation from gridded field measurements | [Data-to-PDE discovery](https://github.com/MS-AGI/PhysResearch/blob/main/docs/discovery.md) |
| learn Hamiltonian or Lagrangian dynamics, or symplectic flow maps | [Hamiltonian and Lagrangian models](https://github.com/MS-AGI/PhysResearch/blob/main/docs/guide_h_and_l.md) |
| solve Volterra or Fredholm integral equations | [Integral equations](https://github.com/MS-AGI/PhysResearch/blob/main/docs/guide_i_g_d.md) |
| work on meshes and point clouds | [Graph neural networks](https://github.com/MS-AGI/PhysResearch/blob/main/docs/guide_i_g_d.md#graph-neural-networks) |
| decide whether a result is right, including conservation laws and symmetries | [Validating a solution](https://github.com/MS-AGI/PhysResearch/blob/main/docs/guide_val.md) |
| use a ready-made reference: spin chains, QFT, lattice Monte Carlo, band structure, optics, fluids, N-body | [Domain toolkits](https://github.com/MS-AGI/PhysResearch/blob/main/docs/domains.md) |
| use units, spectra, finite elements, continuation, data fitting or error bars | [Tools](https://github.com/MS-AGI/PhysResearch/blob/main/docs/tools.md) |
| look up an equation and its conventions | [Equation reference](https://github.com/MS-AGI/PhysResearch/blob/main/docs/reference.md) |
| fit training to my GPU or CPU | [Hardware-aware training](https://github.com/MS-AGI/PhysResearch/blob/main/docs/hardware.md) |
| run a ready-made script | [Runnable examples](https://github.com/MS-AGI/PhysResearch/blob/main/docs/examples.md) |
| decode a numerical or ML term | [Glossary](https://github.com/MS-AGI/PhysResearch/blob/main/docs/glossary.md) |
| fix an error or a bad result | [Troubleshooting](https://github.com/MS-AGI/PhysResearch/blob/main/docs/troubleshooting.md) |

## More

[Runnable examples](https://github.com/MS-AGI/PhysResearch/blob/main/docs/examples.md) · [Visualization and animation](https://github.com/MS-AGI/PhysResearch#visualization-and-animation) (N-dimensional slicing, projection, isosurfaces and time-sweep animation) · [PhysResearch WorkBench](https://physai-workbench.vercel.app) (interactive dashboard: simulator, inverse fitting and discovery) · [Citation](https://github.com/MS-AGI/PhysResearch#citation)

The full documentation starts at [docs/index.md](https://github.com/MS-AGI/PhysResearch/blob/main/docs/index.md).

---

# Part 2: For scientific-ML practitioners

### Unified Operator Synthesis & Cross-Validation

An open-source, multi-backend framework built on Physics-Informed Neural Networks (PINNs), Fourier Neural Operators (FNOs) and Unified Spectral Element architectures.

<table>
  <tr>
    <td><a href="https://github.com/MS-AGI/PhysResearch#installation"><img src="https://img.shields.io/badge/Installation-Guide-4F46E5?style=for-the-badge" alt="Installation guide"></a></td>
    <td><a href="https://github.com/MS-AGI/PhysResearch#quick-start"><img src="https://img.shields.io/badge/Quick_Start-Examples-0F766E?style=for-the-badge" alt="Quick start examples"></a></td>
    <td><a href="https://ms-agi.github.io/PhysResearch/"><img src="https://img.shields.io/badge/Live-Site-F59E0B?style=for-the-badge" alt="Live site"></a></td>
    <td><a href="https://physai-workbench.vercel.app"><img src="https://img.shields.io/badge/Live-Workbench-BE123C?style=for-the-badge" alt="Live Workbench"></a></td>
  </tr>
</table>

*The library described in framework terms: backends, model families, optimisation and the test suite.*

## Overview

**PhysResearch** is a research framework for physics and mathematics, centred on differential equations, built around the physics rather than around any single method or framework. It defines equations (a registry of 59, plus LaTeX and tensor-notation input), solves them with neural methods (**PINNs**, **FNOs**, **USENO**, Deep Ritz, Hamiltonian/Lagrangian/symplectic networks) or classical solvers (Dedalus, embedded-boundary finite differences, optional native adapters), fits coefficients and discovers equations from data, and cross-checks the results. The neural methods share a backend abstraction spanning **PyTorch, JAX, TensorFlow, and PaddlePaddle**, so the same governing equation, domain, and boundary/initial conditions can be trained through one interface regardless of which framework a lab, cluster, or paper already standardizes on.

The library is organized around the physics problem, not the network architecture: a [**registry of 59 governing equations**](https://github.com/MS-AGI/PhysResearch#governing-equations), alongside an [**inbuilt LaTeX to Residual pipeline**](https://github.com/MS-AGI/PhysResearch#register-a-pde-from-latex-and-solve-it-with-autosolve) and **traditional custom PDEs write option** — elliptic and parabolic PDEs, the compressible and incompressible Navier–Stokes and Euler systems, the linear and nonlinear Schrödinger equation, reaction–diffusion and pattern-formation systems, stochastic/kinetic (Fokker–Planck) equations, and relativistic and quantum-field residuals spanning the Dirac equation, the Einstein field equations, and quantum-gas statistics — an **SDF/CSG-based arbitrary-geometry system** for domains beyond a box or ball, a heuristic **AutoOptimizer** that reads the order, nonlinearity, and stiffness of a chosen equation to size the network and pick a training schedule, and [**inbuilt independent numerical cross-validation**](https://github.com/MS-AGI/PhysResearch#numerical-cross-validation) through **AutoSolve(automatically handles most PDEs solving)** or **inbuilt Dedalus**, embedded-boundary finite differences, or optional **native solver** adapters(**Meep, Fipy, Cupy, Fenics**)

### What's actually here

* **59 governing equations**, spanning elliptic/static problems, diffusion–reaction systems, hyperbolic/wave equations, nonlinear transport, fluid dynamics, quantum and dispersive systems, kinetic/probabilistic equations, excitable media, and relativistic/quantum-field theory (general relativity, the Dirac equation, quantum-gas statistics, phonon transport) — see [Governing Equations](https://github.com/MS-AGI/PhysResearch#governing-equations) below, and [Planned Equations](https://github.com/MS-AGI/PhysResearch#planned-equations) for what's coming next.
* **Eight model families**: a message-passing graph neural network (`physresearch.models.gnn`), a Fourier-feature PINN (`physresearch.models.pinn`), a Fourier Neural Operator (`physresearch.models.fno`, following Li et al., 2020), a Chebyshev-basis Unified Spectral Element Neural Operator (`physresearch.models.spectral_element` / `spectralpinn`), a Hamiltonian Neural Network (scalar energy with its canonical vector field), a Lagrangian Neural Network (learned scalar Lagrangian with Euler–Lagrange acceleration), a Symplectic Neural Network (structure-preserving fixed-step flow map), and Deep Ritz networks for minimizing variational energy functionals. Field LNN supports structured fields through a user-supplied first-order Lagrangian density and Euler–Lagrange residual. HNN/SympNet can model spatially discretized or modal field phase space using canonical field/momentum packing helpers. Deep Ritz supports scalar or structured vector, spinor, and tensor fields over any coordinate dimension. HNN/LNN supervised dynamics use the shared `Trainer`; field-LNN residuals use its collocation path; SympNet trajectory fitting uses `SympNetTrainer`; Deep Ritz uses `DeepRitzTrainer`.
* **`AutoOptimizer`**: reads equation order, nonlinearity, and stiffness to emit a frozen `RuntimeConfig` — learning rate, optimizer choice (Adam, with an optional L-BFGS fine-tuning phase), collocation-point density, residual/boundary loss weighting, warm-up/curriculum schedule, network width and depth, and float32 vs. float64 precision.
* **Hardware-aware planning** (opt-in): `AutoOptimizer(backend, hardware="auto")` fits collocation points, batch size and network size to the device's free memory, adapts float64/TF32 to what the device supports, and sets container-aware CPU threads; `get_backend(name, device="auto")` picks the best device, and `physresearch.calibrate_hardware()` can measure fp64 throughput. See [Hardware-aware training](https://github.com/MS-AGI/PhysResearch/blob/main/docs/hardware.md).
* **Arbitrary geometry via signed distance functions**: primitives (box, ball, cylinder, half-space, ellipsoid, torus, capsule, 2-D polygon), CSG combinators (`union`, `intersection`, `difference`, `smooth_union`, `invert`), user-defined SDFs as plain Python callables, and mesh import (`.stl`/`.obj`/`.ply`/`.off`) — with a `BoundaryConditionSet` attaching Dirichlet, Neumann, Robin, or periodic conditions to arbitrary regions of the boundary (`face_region`, `everywhere`, or a custom predicate).
* **Numerical cross-validation**, not only closed forms: `Trainer.cross_validate(...)` compares model outputs with independent Dedalus, embedded-boundary finite-difference, or optional native solver results. See [Numerical Cross-Validation](https://github.com/MS-AGI/PhysResearch#numerical-cross-validation).
* **Verification of the physics, not only the residual**: `physresearch.verification` measures conservation-law drift over time and along trajectories (energy, norm, momentum, angular momentum, Runge-Lenz, continuity equations), constraint violations (`div B = 0`, Gauss's law, Lorenz, Coulomb and de Donder gauges, the Einstein equations and constraints), and symmetry (Lie point symmetries of an equation, equivariance and gauge invariance of a field, invariant-by-construction features). It runs on a `GriddedSolution` built from arrays, a callable or `autosolve` output, needs only NumPy and SciPy, and returns PASS/FAIL reports. See [Validating a solution](https://github.com/MS-AGI/PhysResearch/blob/main/docs/guide_val.md#check-the-physics-with-physresearchverification).
* **Reference domain toolkits** (`physresearch.domains`, NumPy/SciPy only): angular-momentum algebra (Clebsch-Gordan, Wigner symbols and D-matrices, harmonics, multipoles), quantum mechanics (exact diagonalisation, density matrices, Lindblad, circuits, MPS/DMRG, variational Monte Carlo), quantum field theory (Dirac algebra, spinor-helicity, tree amplitudes, one-loop and running couplings, lattice gauge theory), particle kinematics and phase space, lattice statistical mechanics, SDEs and Fokker-Planck, band structure and topology, optics, fluids/MHD/Vlasov/Navier-Stokes, N-body and molecular dynamics, and cosmology with stellar structure and geodesics. Import one area at a time, for example `from physresearch.domains import quantum`. See [Domain toolkits](https://github.com/MS-AGI/PhysResearch/blob/main/docs/domains.md).
* **Inverse coefficient fitting**: `TrainableCoefficient` jointly estimates one or more scalar parameters with the solution PINN from observations. The Workbench exposes this task for built-in PDEs, custom registered PDEs, and supported LaTeX equations; selected residual parameters must be read during evaluation. See [Inverse problems](https://github.com/MS-AGI/PhysResearch/blob/main/docs/guide_inv.md).
* **Data-to-PDE discovery**: `physresearch.core.discovery.discover_pde(...)` estimates sparse evolution equations and coefficients from gridded measurements, using a weak form for noisy data or derivative-based strong form for cleaner/non-conservative cases. Results include held-out error diagnostics and can be converted into a PhysResearch residual. The Workbench has a discovery task for uniform grids; the Python API also supports advanced coordinate handling. See [Data-to-PDE discovery](https://github.com/MS-AGI/PhysResearch/blob/main/docs/discovery.md).
* **Physics-focused visualization and animation**: loss-history, residual-field, spectrum, and 1-D/2-D solution plots, plus a dedicated N-dimensional toolkit — slicing, projection, volumetric isosurface rendering, and time or parameter-sweep animation — for fields with three, four, or more axes. See [Visualization and Animation](https://github.com/MS-AGI/PhysResearch#visualization-and-animation).
* **Multi-backend by construction**, not by wrapping one framework: `AbstractBackend` fixes the tensor/autodiff/optimizer surface, and `TorchBackend`, `JAXBackend`, `TensorFlowBackend`, and `PaddleBackend` each implement it, so residuals and losses are written once against the abstraction and run correctly on all four.
* **Optional, consent-gated extras**: a live terminal training dashboard (`rich`) with an optional local-LLM chat side panel (`llama-cpp-python`); completed runs also produce a PDF with total and per-term loss curves and a target-convergence summary (`physresearch_training_report.pdf` by default). A bundled Conda installer provides Dedalus, FiPy, FEniCS, FEniCSx, Meep, and CuPy — nothing installs on `pip install`/`import physresearch`; setup is user-invoked and stays inert in CI/headless environments.

---

## Installation

```bash
pip install "physresearch[torch]"       # PyTorch backend (the default)
```

Backend and feature extras are opt-in, so a base install (`pip install physresearch`) stays light (numpy + scipy + matplotlib only). Install at least one backend; PyTorch is used when no backend is specified:

```bash
pip install "physresearch[jax]"          # JAX backend (jax, flax, optax)
pip install "physresearch[tensorflow]"   # TensorFlow backend
pip install "physresearch[paddle]"       # PaddlePaddle backend
pip install "physresearch[dashboard]"    # live terminal training dashboard (rich)
pip install "physresearch[chat]"         # dashboard + local GGUF chat side panel (llama-cpp-python)
pip install "physresearch[mesh]"         # trimesh, for geometry_from_file on difficult meshes
pip install "physresearch[field-theory]" # Cadabra tensor algebra (Linux x86_64/arm64, Python >= 3.10)
pip install "physresearch[workbench-local]"  # `physresearch-workbench` local runtime for the WorkBench
pip install "physresearch[all]"          # all backends plus dashboard, chat, mesh and workbench-local (not field-theory)
pip install -e ".[dev]"            # from a checkout: everything in [all] plus pytest and pytest-cov
```

Or, from source:

```bash
git clone https://github.com/MS-AGI/PhysResearch.git
cd PhysResearch
pip install -e ".[jax,tensorflow,dashboard]"
```

Python ≥ 3.9. Optional native solvers use compiled dependencies such as MPI and PETSc, so the solver stack is installed with Conda rather than as a `pyproject.toml` extra. `physresearch.install_solver_dependencies()` or `python -m physresearch.solver_setup` runs the bundled installer, which creates a separate `physresearch-solvers` Conda environment. Activate that environment, install PhysResearch there with `python -m pip install "physresearch[torch]"`, and run scripts from it to use those solver adapters.

On the first `import physresearch` of a bare install (no backend, classical solver or Workbench runtime), PhysResearch prints a one-time notice listing the three choices; it installs nothing without a typed yes. Set `PHYSRESEARCH_NO_SETUP_NOTICE=1` to hide it, and `PHYSRESEARCH_NO_SOLVER_NOTICE=1` to hide the classical-solver reminder.

> **JAX users:** install via the `jax` extra (or `requirements.txt`) rather than an unpinned `pip install jax flax` — see [Backend Notes](https://github.com/MS-AGI/PhysResearch#backend-notes) for why the pin matters.

---

## Repository Structure

```
src/physresearch/
├── core/
│   ├── pde_residual.py      # PDE_REGISTRY: 59 governing-equation residuals
│   ├── latex_pde.py         # validated LaTeX equations -> backend residuals
│   ├── tensor_calculus.py   # abstract-index tensor notation (Cadabra) -> residuals
│   ├── discovery.py         # sparse PDE discovery from gridded field data
│   ├── inverse.py           # TrainableCoefficient / TrainableField
│   ├── auto_optimizer.py    # ProblemSpec -> AutoOptimizer -> RuntimeConfig
│   └── losses.py            # residual / dirichlet / neumann / robin / periodic losses
├── backends/                 # AbstractBackend + torch / jax / tensorflow / paddle
├── models/
│   ├── pinn.py               # Fourier-feature PINN, hard-constraint support
│   ├── fno.py                 # Fourier Neural Operator
│   ├── spectral_element.py, spectralpinn.py   # USENO (Chebyshev spectral element)
│   ├── hnn.py, lnn.py, sympnet.py              # Hamiltonian, Lagrangian, symplectic networks
│   └── deep_ritz.py, deeponet.py, gnn.py       # energy minimisation, operators, graphs
├── solvers/                  # solver.py (Dedalus, embedded-boundary FD, native adapters), auto_solver.py
├── numerics/                 # solvers.py (time-steppers, FEM, shock capturing, design), analysis.py (continuation, asymptotics)
├── units/                    # quantities, constants, unit systems, dimension checks, nondimensionalisation
├── experiment/               # data readers, preprocessing, signal analysis, fitting, experiment design
├── uq/                       # Fisher, profile likelihood, bootstrap, MCMC, error propagation
├── integro/                  # Volterra / Fredholm: classical solvers, quadrature, PINN residuals
├── verification/             # conservation, constraint and symmetry checks (NumPy/SciPy only)
├── domains/                  # reference toolkits: quantum, qft, statsmech, condensed, optics, ... (NumPy/SciPy only)
├── geometry.py                # SDF primitives, CSG, mesh import, BoundaryConditionSet
├── trainer.py                 # Trainer: training loop, callbacks, cross_validate, per-backend step logic
├── simulator.py                # simulate(): formula plotting, ODEs, roots, special functions
├── hardware.py                 # device detection, calibration, hardware-aware planning
├── visualization.py            # 1-D/2-D plots, loss curves, spectra, animations
├── visualization_nd.py          # slicing / projection / isosurfaces / animation for N-D fields
├── dashboard/live.py            # optional live terminal dashboard (Callback)
├── chat_setup.py, solver_setup.py, setup_notice.py   # consent-gated optional setup and notices
├── workbench_local.py           # `physresearch-workbench`: local runtime for the WorkBench
└── utils.py                    # sampling (LHS/Sobol), metrics, seeding, dtype helpers
tests/                           # unit suites, test-model/, test-backend/, test-trainer-backend/, test_pde_everything.py
examples/                        # 15 runnable scripts (see docs/examples.md)
benchmarks/                      # 10 workload scripts and runners (see docs/benchmarks.md)
docs/                            # MkDocs sources (site/ is generated by `mkdocs build`)
.github/workflows/               # scheduled tests, benchmarks, examples, issue triage
README.md
pyproject.toml
requirements.txt
```

---

## Quick Start

These runnable examples show user-registered Maxwell and Einstein residuals, a wave PINN cross-validated against Dedalus, Hamiltonian dynamics learned with HNN and SympNet, and a Poisson problem solved by minimizing its Ritz energy. Run commands from the repository root after installing PhysResearch and the relevant dependencies.

### 1. Register Maxwell's equations and animate the field

This example registers a one-dimensional vacuum Maxwell system with `register_pde`, trains six field outputs, and animates the transverse electric field `Ey`. See [examples/maxwell_animation.py](https://github.com/MS-AGI/PhysResearch/blob/main/examples/maxwell_animation.py).

~~~bash
python examples/maxwell_animation.py
~~~

### 2. Solve the wave equation and cross-validate

This example trains the first-order state `(u, v)` for the wave equation and compares both fields with an independent Dedalus solve. It requires the Conda solver environment: run `python -m physresearch.solver_setup`, activate `physresearch-solvers`, install PhysResearch there with `python -m pip install "physresearch[torch]"`, then run the command below. See [examples/wave_cross_validation.py](https://github.com/MS-AGI/PhysResearch/blob/main/examples/wave_cross_validation.py).

~~~bash
python examples/wave_cross_validation.py
~~~

### 3. Fit a Schwarzschild exterior with the Einstein field residual

This example trains `einstein_field` against the exact isotropic-coordinate Schwarzschild vacuum metric on a spatial region outside the horizon. It is a Schwarzschild exterior spacetime example, not a cosmological model. See [examples/schwarzschild_einstein_residual.py](https://github.com/MS-AGI/PhysResearch/blob/main/examples/schwarzschild_einstein_residual.py).

~~~bash
python examples/schwarzschild_einstein_residual.py
~~~

### 4. Learn a Hamiltonian system with HNN and SympNet

This harmonic-oscillator example checks the canonical signs `q_dot = dH/dp` and `p_dot = -dH/dq`. The HNN learns the vector field through the shared `Trainer`; the SympNet learns exact fixed-step trajectory maps with whole trajectories held out for validation. See [examples/hamiltonian_dynamics.py](https://github.com/MS-AGI/PhysResearch/blob/main/examples/hamiltonian_dynamics.py).

~~~bash
python examples/hamiltonian_dynamics.py
~~~

### 5. Learn second-order dynamics with an LNN

The LNN learns a scalar Lagrangian `L(q, q_dot)` and obtains acceleration by solving the Euler–Lagrange equations. This harmonic-oscillator example uses `L = 0.5*q_dot**2 - 0.5*q**2`, giving `q_ddot = -q`; `Trainer` fits the acceleration from `[q, q_dot]`/`q_ddot` data.

~~~bash
python examples/lagrangian_dynamics.py
~~~

For your own systems, set `DomainSpec.spatial_dims=2*d` for `d` generalized coordinates, use `ProblemSpec(pde_name="lagrangian", model_arch="lnn")`, and pass state rows `[q, q_dot]` plus acceleration targets `[q_ddot]` to `Trainer`. For an explicitly time-dependent Lagrangian, also set `DomainSpec.time_domain` and append `t` to each input row as `[q, q_dot, t]`. The learned velocity Hessian `d²L/dq_dot²` must be nonsingular; a singular or constrained Lagrangian needs a constrained/mechanically reduced formulation.

For continuous field theories, use `LagrangianFieldNetwork` plus `LagrangianFieldResidual`. Build the model with `build_field_lnn(backend, coordinate_dim=D, field_shape=...)`; for example, a 4-component complex Dirac spinor can be stored as `field_shape=(4, 2)`, while a 4D symmetric metric can use 10 independent real components. Provide `ProblemSpec(model_arch="field_lnn", field_shape=...)`, a density callback `density(field, field_gradient, coordinates)`, and train the returned Euler–Lagrange residual at spacetime collocation points with `Trainer`. `field_gradient` has flattened field-component and coordinate axes. The density callback must include the physical metric/measure and handle field constraints. The generic residual assumes a first-order density; for gravity, use an equivalent first-order formulation with the appropriate boundary terms rather than passing the raw second-derivative Einstein–Hilbert density. Singular gauge systems need gauge fixing or constrained variables.

For canonical field dynamics, spatially discretize or truncate the field to modes, then use `pack_field_phase_space` to create `[q, p]` inputs for HNN and SympNet, with `field_shape` to unpack results. The field Hamiltonian must include the spatial operator and quadrature measure; these networks then learn the finite-dimensional semidiscrete dynamics.

### 6. Solve Poisson's equation with Deep Ritz

The Deep Ritz method minimizes the variational energy for `-laplacian(u) = f`, using the pointwise density
`0.5 * |grad(u)|^2 - f*u`. Dirichlet data can be imposed through a hard constraint or a boundary penalty.
This example uses the known unit-square solution `u = sin(pi*x) sin(pi*y)`.

For vector, spinor, tensor, or other structured fields, pass `field_shape` to `DeepRitz`/`build_deep_ritz` and provide an `energy_density(model_fn, points)` matching the field's physics. Coordinate dimension is set independently by `spatial_dim`; pass points sampled in the physical domain and use `integration_weights` or `domain_volume` for its measure. Complex components can be stored as real/imaginary pairs. `field_jacobian` returns derivatives for every field component. The built-in `poisson_energy_density` is intentionally scalar-only.

~~~bash
python examples/deep_ritz_poisson.py
~~~

### Graph neural networks

`GNN` is an encode-process-decode message-passing network for data on meshes and point clouds. `GNNTrainer` fits it to node targets, trajectories, or a physics residual.

```python
edges = knn_graph(coords, k=6)                       # coords: [N, d]
model = build_gnn(backend, in_features=1, out_features=1, edge_index=edges)
trainer = GNNTrainer(model, trajectories=traj, rollout_steps=3)   # traj: [n_traj, T, N, 1]
trainer.train(epochs=100, save_path="checkpoints/gnn")
```

### Saving trained models

The shared `Trainer`, `DeepRitzTrainer`, and `SympNetTrainer` can save the final trained model by passing `save_path` to `train`. The output is a portable `.npz` checkpoint; the extension is optional, and no checkpoint is written when `save_path` is omitted.

~~~python
history = trainer.train(save_path="checkpoints/model.npz")
history = deep_ritz_trainer.train(epochs=100, save_path="checkpoints/deep_ritz")
history = sympnet_trainer.train(epochs=100, save_path="checkpoints/sympnet")
~~~

One JAX-specific step for other scripts: because JAX/Flax keep parameters outside the model object rather than on it, call trainer.init_jax(dummy_input) once after constructing Trainer and before trainer.train() when using the JAX backend.

### Inverse problems: identify unknown coefficients

`TrainableCoefficient` estimates one or more scalar PDE parameters jointly with the solution PINN from observations. The residual must use each parameter at evaluation time (for example, `HeatResidual.alpha`); coefficients that are converted to Python floats or cached into derived values during residual construction cannot be optimized. Positive and bounded constraints are available, and the shared residual-based `Trainer` supports Torch, JAX, TensorFlow, and Paddle.

```python
from physresearch.core.inverse import TrainableCoefficient
from physresearch.core.pde_residual import HeatResidual
from physresearch.trainer import Trainer

# Supply the regular Trainer arguments (backend, config, model, collocation
# points, and observation points/values) for your problem.
trainer = Trainer(
    backend, config, model,
    HeatResidual(backend, alpha=0.05),  # deliberately imperfect initial guess
    collocation_points=collocation_points,
    data_points=observation_points,
    data_values=observed_values,
    trainable_coefficients=[
        TrainableCoefficient("alpha", initial=0.05, positive=True),
    ],
)
history = trainer.train()
print("Estimated diffusivity:", trainer.coefficients["alpha"])
```

See [examples/inverse_heat_diffusivity.py](https://github.com/MS-AGI/PhysResearch/blob/main/examples/inverse_heat_diffusivity.py) for a complete synthetic heat-equation example. `TrainableField` instead learns a coordinate-dependent coefficient network; for example, use `TrainableField("alpha", initial=0.2, input_dims=(0,), positive=True)` for a positive `alpha(x)` when the first residual input column is `x`, and query its values with `trainer.field_values("alpha", points)`. A field is passed to the residual as a per-point tensor, so the residual must combine it elementwise with its per-point quantities. For variational inverse problems, `DeepRitzTrainer` accepts the same scalar/field definitions when its energy density uses the supplied `coefficients` mapping; observations are required to identify unknowns.

---
## Governing Equations

`physresearch.core.pde_residual.PDE_REGISTRY` currently implements 59 equations (`_PDE_META` in `auto_optimizer.py` records each equation's order, nonlinearity, and stiffness for `AutoOptimizer`'s heuristics):

| Category | Equations |
| --- | --- |
| Elliptic / static | `poisson`, `laplace`, `helmholtz`, `biharmonic`, `biharmonic_steady`, `darcy`, `brinkman_darcy` |
| Parabolic / diffusion–reaction | `heat`, `diffusion`, `reaction_diffusion`, `fisher_kpp`, `allen_cahn`, `cahn_hilliard`, `cahn_hilliard_2d`, `porous_medium`, `perona_malik`, `phase_field_crystal`, `swift_hohenberg`, `gray_scott`, `gierer_meinhardt` |
| Hyperbolic / wave | `wave`, `viscous_wave`, `klein_gordon`, `klein_gordon_nonlinear_2d`, `sine_gordon_2d`, `boussinesq_wave`, `euler_tricomi`, `regularised_long_wave` |
| Nonlinear transport | `advection`, `burgers`, `burgers_2d`, `kdv`, `kuramoto_sivashinsky`, `kadomtsev_petviashvili` |
| Fluid dynamics | `navier_stokes`, `euler`, `stokes`, `shallow_water_2d`, `boussinesq_convection`, `relativistic_fluid` |
| Quantum / dispersive | `schrodinger`, `nls`, `nlse_2d`, `complex_ginzburg_landau_2d`, `radhakrishnan_kundu_lakshmanan` |
| Kinetic / probabilistic | `fokker_planck`, `fokker_planck_2d`, `drift_diffusion_poisson` |
| Excitable media / pattern formation | `fitzhugh_nagumo`, `dendritic_solidification` |
| First-order / geometric | `eikonal` |
| Integro-differential | `integro_differential` (aliases `ide`, `pide`): Volterra, Fredholm and nonlocal equations |
| **Electromagnetism** | `maxwell` (full first-order system), with reductions `maxwell_te`, `maxwell_tm`, `maxwell_1d`, `maxwell_electrostatic`, `maxwell_magnetostatic` ([options](https://github.com/MS-AGI/PhysResearch/blob/main/docs/equations.md#maxwell-options)) |
| **Relativistic & quantum-field theory** | `einstein_field` (full nonlinear Einstein field equations for a general symmetric 4-D metric), `dirac` (relativistic spin-½ wave equation), `bose_einstein` (Gross–Pitaevskii / BEC), `fermi_gas` (Fermi–Dirac quantum-gas statistics), `phonon` (lattice-vibration dispersion and thermal transport), `quantum_relativistic_fluid` (boson or fermion of any spin, in Madelung variables) |
| Auxiliary: mathematical finance | `black_scholes_2d`, `heston_volatility` — included because the Black–Scholes and Heston PDEs share the same parabolic/elliptic residual machinery as the rest of the registry, not a primary focus of the library |

Composite/coupled multi-physics residuals built from the equations above are also available — see the "Mixed / composite residuals" section of `pde_residual.py`.

### Planned Equations

Equations under active development for a future release, extending the library's coverage of classical and quantum field theory:

* **Solitons** — a general soliton-solution residual framework, beyond the KdV- and NLS-family solitons already covered by the existing `kdv` and `nls` equations.
* **Group Field Theory** — residuals for group field theory models, relevant to quantum-gravity and quantum-gravity-adjacent research.

This list reflects current development priorities and is not a commitment to a specific release date. Contributions and equation requests are welcome via GitHub Discussions and Issues.

---

## Numerical Cross-Validation

Beyond checking a trained network against a closed-form solution (available for only a curated subset of equations), `Trainer.cross_validate(...)` compares it with an **independent classical numerical solve** through `physresearch.solvers.solver.Solver`. The model is evaluated on the classical solver's coordinates, and the method reports absolute and relative L2 errors. It supports three paths:

* **Box domains** (`geometry=None`, the default) — a Dedalus spectral solve (`Solver.solve_box`) using tensor-product Chebyshev/Fourier bases. It requires `domain_type`, `bounds`, `variables`, `equations`, `bcs`, and `ics`; the axis settings accept one value for all axes or a per-axis list. Install the Conda solver stack, activate `physresearch-solvers`, and install PhysResearch in that environment before running this path.
* **Arbitrary geometry and PDE residuals** (`geometry=<a physresearch.geometry.Geometry>`) — `Solver.solve_geometry` keeps sparse embedded-boundary finite-difference fast paths for Poisson, Helmholtz, and heat, and routes other registered PDEs or caller-supplied residuals through `autosolve`. AutoSolve works from the `residual(model_fn, points)` contract on boxes, CSG, smooth SDFs, and mesh geometries; unregistered equations can supply a residual callable with their constraints.
* **General classical discretizations**: `Solver.solve(method="discrete_geometry", geometry=..., ...)` solves a sparse linear system or nonlinear residual/Jacobian system on any `Geometry`, including CSG and smooth SDF shapes. Supply `assembler(context) -> (A, b)` or `residual_fn(u, context)` plus `jacobian_fn(u, context)`. The context includes the masked grid, compact unknown indices, projected boundary crossings, normals, and optional space-time coordinates. This handles any PDE for which you provide a classical discretization; a PDE name alone does not determine a numerical scheme.
* **Unregistered PDE residuals**: `autosolve(residual, geometry, ...)` accepts any callable with the existing `residual(model_fn, points) -> residual tensor` contract, including residual classes not in `PDE_REGISTRY`. It uses a smooth Gaussian RBF field and SciPy nonlinear least squares, with geometry-aware interior/boundary samples, Dirichlet/Neumann/Robin/periodic constraints, optional initial/data constraints, and an `AutoSolverOptimizer` that budgets collocation points from geometry, output count, and available PDE metadata. The optimizer scales anisotropic space-time coordinates, balances PDE and constraint residual blocks, and selects extra RBF regularization when the kernel is ill-conditioned. For a new coupled system, pass `n_output`; the residual must support the selected backend's differentiation operations. RBF collocation is a general method, while convergence still depends on the PDE, constraints, smoothness, and resolution. Example: `solution = autosolve(my_residual, geometry, backend="torch", n_output=2, boundary_conditions=bcs)`.
* **LaTeX equations into AutoSolve**: `build_latex_residual(...)` validates supported syntax and returns a backend-differentiable residual that can be passed straight to `autosolve(residual, geometry, ...)`. Or call `register_latex_pde(...)` and let `autosolve(geometry=..., pde="name", ...)` build the registered residual. Declare each vector, tensor, or spinor field's component shape with `field_shapes` and write explicit integer component indices (`A_{0}`, `T_{0,1}` or `A[0]`, `T[0,1]`). Supply one scalar equation per residual component. For geometry-aware equations, pass the user-defined space through `space=` and implement operators such as `CovD` in `operators=`; the parser does not infer a metric, connection, tetrad, or index convention from LaTeX. AutoSolve still needs a geometry and suitable boundary, initial, or data constraints for the problem.
* **Native solver adapters** — pass `solver_method="fipy"`, `"fenics"`, `"fenicsx"`, or `"meep"` and its native arguments through `solver_kwargs`. For a custom adapter, register it with `register_solver`; `register_equation_solver` can associate a PDE name with a solver. FiPy and scalar finite-element results are normalized automatically. For Meep or a custom result format, pass `classical_result_adapter` that returns coordinates and named values. These packages are installed in the same Conda environment by `physresearch.install_solver_dependencies()`.

```python
metrics = trainer.cross_validate(
    domain_type="chebyshev",
    bounds=(0.0, 1.0),
    variables=["u"],
    equations=["dt(u) - dx(dx(u)) = 0"],
    bcs=["left(u) = 0", "right(u) = 0"],
    ics={"u": lambda x: np.sin(np.pi * x)},
    stop_time=0.1,
    grid_points=128,
)
# {"u_l2_abs": ..., "u_l2_rel": ..., "u_n_compared": ...}
```

Nothing about training is touched by calling `cross_validate` — it runs the classical solve independently, evaluates the trained model at the same grid points, and returns the comparison.

### Register a PDE from LaTeX and solve it with AutoSolve

LaTeX registration turns a supported equation into the same callable residual interface used by registered and custom PDEs. AutoSolve can build that residual by registry name, or accept the compiled residual directly. You still provide the domain and the constraints that make the problem well-posed; syntax validation does not infer boundary or initial conditions.

```python
import numpy as np

from physresearch import BoundaryConditionSet, autosolve, box, register_latex_pde
from physresearch.backends import get_backend

backend = get_backend("torch")
equation = (
    r"\frac{\partial u}{\partial t} "
    r"+ u\frac{\partial u}{\partial x} "
    r"- \nu\frac{\partial^2 u}{\partial x^2} = 0"
)
register_latex_pde(
    "custom_burgers",
    equation,
    fields=("u",),
    coordinates=("x", "t"),
    parameters={"nu": 0.01},
)

geometry = box([(-1.0, 1.0)])
boundary_conditions = BoundaryConditionSet(geometry)
for endpoint in (-1.0, 1.0):
    boundary_conditions.add(
        "dirichlet",
        value=lambda points: np.zeros(len(points)),
        region=lambda points, endpoint=endpoint: np.isclose(points[:, 0], endpoint),
        name=f"x_{endpoint}",
    )

x0 = np.linspace(-1.0, 1.0, 32)
ic_points = np.column_stack((x0, np.zeros_like(x0)))
solution = autosolve(
    geometry=geometry,
    pde="custom_burgers",
    backend=backend,
    time_domain=(0.0, 1.0),
    boundary_conditions=boundary_conditions,
    ic_points=ic_points,
    ic_values=-np.sin(np.pi * x0),
)
```

For a one-off equation, call `build_latex_residual(equation, backend, fields=..., coordinates=..., parameters=...)` and pass the returned object as the first argument to `autosolve(residual, geometry, ...)`. A field with shape `(4, 4)` contributes 16 flattened model channels (or can be returned with its native trailing tensor shape when it is the only declared field). Shaped fields must be selected component by component so every residual stays scalar; Einstein summation is intentionally not guessed. Custom differential-operator callbacks have the signature `operator(residual, model_fn, points, *args)`, receive field arguments as `FieldComponent(name, indices)`, and can read the provided `residual.space` and `residual.backend`. This supports user-defined coordinate spaces and conventions while leaving their geometry-specific mathematics explicit.

```python
from physresearch import build_latex_residual

# A four-component vector field; each equation is one scalar component.
maxwell_like = build_latex_residual(
    [r"D(A_{0}, t) + D(A_{1}, x) = 0"],
    backend,
    fields=("A",),
    field_shapes={"A": (4,)},
    coordinates=("x", "t"),
)

# A rank-2 tensor on an application-defined curved space. The callback can
# evaluate the covariant derivative using the metric/connection in `space`.
def covariant_derivative(residual, model_fn, points, field, axis):
    # field is FieldComponent("T", (mu, nu)); axis is a coordinate name.
    return my_geometry_covariant_derivative(
        residual.space, residual.backend, model_fn, points, field, axis,
        diff_mode=residual.diff_mode,
    )

einstein_component = build_latex_residual(
    r"CovD(T_{0,1}, r) - S_{0,1} = 0",
    backend,
    fields=("T", "S"),
    field_shapes={"T": (4, 4), "S": (4, 4)},
    coordinates=("t", "r", "theta", "phi"),
    space=my_user_defined_spacetime,
    operators={"CovD": covariant_derivative},
    operator_orders={"CovD": 1},
)
```

AutoSolve convergence depends on the equation, constraints, geometry sampling, and resolution.

### Symbolic tensor algebra, geometry, and field theory

The scalar `build_latex_residual(...)` path remains available for scalar equations and explicitly selected components. Cadabra provides the abstract-index tensor and field-theory algebra; component residuals still evaluate through the selected PhysResearch backend. Install the optional Cadabra engine:

```bash
pip install "physresearch[field-theory]"      # Cadabra2 Python module on Linux x86_64/arm64
```

Every tensor entry point is Cadabra-based and exported from `physresearch` and `physresearch.core`: `CadabraTensorContext`, `TensorIndexSpaceSpec`, `TensorFieldSpec`, `parse_tensor_latex_equations`, `build_tensor_latex_residual`, `register_tensor_latex_pde`, `cadabra_simplify` and `cadabra_geometry`. The earlier SymPy and EinsteinPy fallback module (`physresearch.core.legacy_tensor_calculus`) is no longer part of the package, so code that relied on it must move to the Cadabra API.

`CadabraTensorContext` is the primary abstract tensor and field-theory interface. It declares index spaces and tensor fields and applies Cadabra properties before parsing/canonicalizing expressions. Cadabra's algorithms cover tensor symmetries, dummy indices, Clifford products, and Fierz transformations. `add_vector`, `add_spinor`, and `add_clifford_generator` provide direct typed declarations; set representation, metric, index, and connection conventions explicitly.

`build_tensor_latex_residual(...)` requires a `CadabraTensorContext`. Cadabra parses and canonicalizes the equations, expands abstract index components (without scalar simplification), and PhysResearch evaluates each component with the selected backend's autodiff. Cadabra is the only symbolic engine in this path.

```python
from physresearch import CadabraTensorContext

ctx = CadabraTensorContext()
ctx.add_index_space(
    "spacetime", 4,
    signature=(1, -1, -1, -1),
    coordinates=("t", "x", "y", "z"),
)
ctx.add_tensor("A", (("spacetime", "up"),))
ctx.add_tensor("B", (("spacetime", "down"),))
ctx.add_tensor("Gamma", (
    ("spacetime", "up"), ("spacetime", "down"), ("spacetime", "down"),
))
mu_up = ctx.index("mu", "spacetime", "up")
mu_down = -mu_up
contraction = ctx.apply("A", mu_up) * ctx.apply("B", mu_down)
contraction = ctx.canonicalize(contraction)
assert ctx.free_indices(contraction) == ()  # mu is an Einstein dummy index
```

To compile an abstract-index PDE, declare its coordinate space and connection tensor, then bind the connection components:

```python
from physresearch import CadabraTensorContext, build_tensor_latex_residual
from physresearch.backends import get_backend

backend = get_backend("torch")
ctx = CadabraTensorContext()
ctx.add_index_space("space", 1, coordinates=("x",), metric_components=[[1.0]])
ctx.add_tensor("A", (("space", "up"),))
ctx.add_tensor("Gamma", (
    ("space", "up"), ("space", "down"), ("space", "down"),
))
ctx.bind_components("Gamma", [[[2.0]]])
divergence = build_tensor_latex_residual(
    r"\nabla_{\mu} A^{\mu} = 0",
    backend,
    context=ctx,
    connections={"space": "Gamma"},
)
# model_fn(points) returns the vector components in declaration order.
```

Model fields use flattened real channels in declaration order. Bound components accept numeric arrays or scalar LaTeX strings in declared coordinates. Supply metric components when contractions need concrete metric values. `cadabra_geometry(ctx, "space")` builds Cadabra expressions for the metric, Levi-Civita connection equation, Riemann tensor, and Ricci contraction from the declarations; it does not invent a metric or coordinate chart. Pass `connections="levi-civita"` (or call `ctx.add_levi_civita(space)`) to bind the Christoffel symbols computed from `metric_components`. Symmetric, antisymmetric and `riemann` fields use only their independent channels (`pack_symmetries`, `eliminate_cyclic` for the Riemann cyclic identity), trivial or proportional components are pruned (`prune_trivial`), and `time_coordinate` or `point_columns` set the point-column order.

`cadabra_simplify(expression, context=...)` runs Cadabra directly. Select algorithm sequences such as `("join_gamma", "distribute", "eliminate_kronecker", "canonicalise")` for Clifford expressions. Cadabra is optional; install the `field-theory` extra where supported, or install Cadabra from its [official packages](https://cadabra.science/download.html).

The official macOS Homebrew and Windows release installers provide Cadabra's
standalone application; they do not automatically add the `cadabra2` Python
module to PhysResearch's Conda environment. The bundled installer offers those
native install instructions and installs the Python module into its Conda
environment only where Cadabra publishes compatible Linux wheels.

For full manifold charts, frames, tensor fields, and Levi-Civita geometry, [SageManifolds](https://doc.sagemath.org/html/en/reference/manifolds/sage/manifolds/differentiable/tensorfield.html) is available within SageMath rather than as a lightweight PhysResearch extra. It can serve as an external symbolic geometry stage; pass the resulting metric/connection data into a PhysResearch component operator. For spinors, declare the spinor index space, representation, metric signature, gamma-matrix convention, and (on curved spaces) tetrad/spin connection. For spin-foam models, also declare the chosen group, representations, complexes, and amplitudes; generic spinor algebra cannot select those model-specific rules.

The tensor context can represent mixed tensors with slots in different declared spaces. A spinor example must declare both the spinor bundle and the spacetime derivative connection, for example `psi: (spinor, up)`, `Gamma: (spinor, up) × (spacetime, down) × (spinor, down)`, and `connections={"spinor": "Gamma"}`. The gamma matrices, tetrad, signature, representation, and connection coefficients remain explicit user data. There is no built-in guess for a Clifford representation or spin-foam amplitudes. Each numerical field is represented by a finite component array; all coordinate names must be unique across spaces, and every nonconstant metric or connection used by the residual must be supplied as symbolic component data or bound components.

**Supported scope:** Cadabra-backed declarations, tensor canonicalization, component expansion, vectors, spinors, Clifford generators, tensor symmetries, and Cadabra's field-theory algorithms. Residual lowering preserves backend autodifferentiation for partial derivatives; the LaTeX interface is a subset, not a complete TeX engine. PhysResearch does not guess representations, metrics, spin connections, or spin-foam models.

---

## Testing

Tests are expected to pass on GitHub after each push and to have been run on a developer machine first. The most recent scheduled CI run covered everything except `test_pde_everything.py`: 4682 tests, 0 failed, 0 errors and 87 skipped, with 84% line coverage over `src/physresearch`. A missing optional framework or solver is skipped, not a collection failure, so the same suite runs on whatever subset of PyTorch, JAX, TensorFlow, Paddle, Dedalus and Cadabra is installed.

What is in `tests/`:

* **Unit and integration suites**, one per area: `test_numerics.py` for `physresearch.numerics`, `test_domains.py` and `test_verification.py` for the [domain toolkits](https://github.com/MS-AGI/PhysResearch/blob/main/docs/domains.md) and the [verification checks](https://github.com/MS-AGI/PhysResearch/blob/main/docs/guide_val.md#check-the-physics-with-physresearchverification), plus suites for the PDE registry and residuals, LaTeX and tensor-notation compilation, geometry, losses, adaptive losses, the trainer, inverse fitting, discovery, the simulator, integro-differential solvers, hardware planning, solver adapters, setup and chat consent, the local WorkBench runtime, and scans for deprecated API use.
* **`test-model/`**: one suite per model family (PINN, FNO, DeepONet, USENO, Deep Ritz, GNN, Hamiltonian).
* **`test-backend/` and `test-trainer-backend/`**: backend-specific tests for Torch, JAX, TensorFlow and Paddle, and the training step on each.
* **`test_pde_everything.py`**, the end-to-end registry suite:
    * **Tier A**: every one of the 59 registered equations trains for a few steps on a simple domain and is checked for finite, non-diverging loss. A mechanical pipeline test (geometry sampling, BC/IC wiring, `AutoOptimizer` sizing, and the training loop all run), not a convergence claim.
    * **Tier B**: a curated subset with independently hand-verified closed-form solutions, trained on a deliberately harder off-center domain with mixed Dirichlet/Neumann boundary conditions, and checked against the analytic solution on held-out interior points. A mechanical counterpart of the same hard geometry/BC/IC also runs across the full 59-equation registry, without requiring a known solution.
    * **Tier C**: cross-validation against real Dedalus spectral-solver output for a small curated subset; skipped automatically when Dedalus is not installed in the active environment.

```bash
pip install -e ".[dev]"                                # pytest and pytest-cov, plus every extra
pytest                                                  # the whole suite (testpaths = tests)
pytest tests/test_pde_everything.py -v                  # the Tier A/B/C registry suite
pytest tests --ignore=tests/test_pde_everything.py      # everything else, the faster set
```

On GitHub, the **Scheduled tests** workflow runs the suite in six parallel shards with `pytest-xdist`. A partial run (everything except `test_pde_everything.py`) starts on the 18th of every month and on the 1st of even months; a full run starts on the 1st of odd months. Either can be started by hand, with a `full` option. A run that finds problems writes proposed issues into its summary, and the manual **Add found issues** workflow files the ones you select. The **Benchmarks** and **Examples** workflows are manual as well; see [Performance benchmarks](https://github.com/MS-AGI/PhysResearch/blob/main/docs/benchmarks.md) and [Runnable examples](https://github.com/MS-AGI/PhysResearch/blob/main/docs/examples.md).

---

## Backend Notes

PhysResearch abstracts tensors, autodiff, and optimizers behind `physresearch.backends.base.AbstractBackend`, implemented by `TorchBackend`, `JAXBackend`, `TensorFlowBackend`, and `PaddleBackend`. A few backend-specific points:

* **JAX**: parameters live outside the model object (Flax-style), so `Trainer.init_jax(dummy_input)` must be called once before `trainer.train()` — see the Quick Start example.
* **JAX/Flax version pin**: install via `pip install "physresearch[jax]"` or `requirements.txt` rather than an unpinned `jax`/`flax`. JAX ≥ 0.11 removes an internal API (`jax.core.get_opaque_trace_state`) that older Flax releases still call, which surfaces as an `AttributeError` inside `trainer.init_jax(...)`. The `jax<0.11`/`flax>=0.10,<0.11` pins in `pyproject.toml` keep the pair compatible.
* **Precision**: `AutoOptimizer` recommends float64 for equations flagged stiff in `_PDE_META`, and float32 otherwise; override via `ProblemSpec.extra_params` if a given problem needs a different precision than the heuristic selects.
* **Paddle higher-order kernels**: the installed PaddlePaddle build (confirmed on 3.3.1) has no registered higher-order backward kernel for a few fused ops — `elu`, `divide`/`reciprocal`, `pow(x, 2)`, and `square` — so a residual that differentiates through one of them past 1st order raises `RuntimeError: <op>_double_grad doesn't have any grad op` (or `_triple_grad` for 3rd order). Generic ops (`add`, `subtract`, `multiply`, `exp`, `log`, `sin`, `cos`, `tanh`) are unaffected and are exercised to 3rd order in `tests/test_latextores.py`'s KdV test. If a manufactured solution or model needs a 2nd/3rd derivative through one of the affected ops, rewrite it in terms of the ops above (e.g. `a/b` → `a*exp(-log(b))`, `x**2` → `x*x`) — see `_elu`/`_pade_apply` in `paddle_backend.py` for the established pattern.

---

## Visualization and Animation

`physresearch.visualization` covers 1-D and 2-D fields — the shape most PDE solutions are inspected in during development:

```python
from physresearch.visualization import (
    plot_loss_history, plot_solution_1d, plot_solution_2d,
    plot_solution_2d_comparison, plot_residual_field,
    plot_collocation_points, plot_spectrum,
    animate_1d_solution, plot_training_animation, plot_error_convergence,
)
```

* `plot_loss_history` — residual/BC/IC loss terms on a shared log scale.
* `plot_solution_2d_comparison` — prediction, reference, and pointwise error side by side.
* `plot_residual_field` — the spatial distribution of the PDE residual itself, useful for locating where a trained network is furthest from satisfying the governing equation.
* `plot_spectrum` — the FFT-based energy spectrum of a predicted field, for checking whether a network has captured the expected frequency content (relevant for, e.g., turbulent or dispersive solutions).

`physresearch.visualization_nd` handles fields of three or more axes — 3-D volumes, 4-D spatio-temporal fields, or higher-dimensional parameter sweeps — via slicing, projection, and animation, working from a plain `numpy.ndarray` plus coordinate arrays for each axis, independent of the originating PDE's dimensionality:

```python
from physresearch.visualization_nd import (
    describe_field, slice_field, project_field,
    plot_slice, plot_slice_grid, plot_isosurface_3d,
    animate_nd_field, animate_isosurface_3d, interactive_nd_explorer,
)
```

* `slice_field` / `plot_slice` — fix all but one or two axes at a given index and inspect the resulting 1-D/2-D cross-section.
* `project_field` — reduce extra axes with mean, max, sum, or RMS aggregation, collapsing an N-D field to something directly plottable.
* `plot_isosurface_3d` / `animate_isosurface_3d` — volumetric isosurface rendering for 3-D scalar fields, via `plotly` when installed, with a matplotlib voxel/scatter fallback otherwise.
* `animate_nd_field` — sweep one axis (time, a physical parameter, or a spatial slice index) as an animation, holding or projecting the remaining axes.
* `interactive_nd_explorer` — an interactive slicing/projection widget for exploratory inspection of a solution field.

All plotting functions return `(fig, axes)` and never call `plt.show()`, so display and saving remain under the caller's control.

---

## Graph, operator and integral-equation problems

| Problem | Entry points | Example | Benchmark |
| --- | --- | --- | --- |
| Dynamics on graphs and point clouds ([guide](https://github.com/MS-AGI/PhysResearch/blob/main/docs/guide_i_g_d.md#graph-neural-networks)) | `build_gnn`, `GNNTrainer`, `knn_graph` | [`gnn_graph_diffusion.py`](https://github.com/MS-AGI/PhysResearch/blob/main/examples/gnn_graph_diffusion.py) | `gnn_diffusion.py`, `knn_graph_build.py` |
| Operator learning ([guide](https://github.com/MS-AGI/PhysResearch/blob/main/docs/guide_i_g_d.md#deeponet)) | `build_deeponet` | [`deeponet_antiderivative.py`](https://github.com/MS-AGI/PhysResearch/blob/main/examples/deeponet_antiderivative.py) | `deeponet_operator.py` |
| Integral and integro-differential equations ([guide](https://github.com/MS-AGI/PhysResearch/blob/main/docs/guide_i_g_d.md)) | `physresearch.integro` | [`volterra_integro_differential.py`](https://github.com/MS-AGI/PhysResearch/blob/main/examples/volterra_integro_differential.py) | `integro_pinn.py`, `ide_classical.py` |

---

## Citation
If you use **PhysResearch** in your research, academic publication, or official work, **citation is required**.

Please cite the software as follows:

**APA:**
> Singh, M. ([https://orcid.org/0009-0009-3913-6929](https://orcid.org/0009-0009-3913-6929)) (2026). *PhysResearch: A Research Framework for Physics and Mathematics* (Version 5.6.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.17214724

**BibTeX:**
```bibtex
@software{singh_physresearch_2026,
  author       = {Mankrit Singh},
  title        = {PhysResearch: A Research Framework for Physics and Mathematics},
  month        = dec,
  year         = 2026,
  publisher    = {Zenodo},
  version      = {5.6.0},
  doi          = {10.5281/zenodo.17214724},
  url          = {https://doi.org/10.5281/zenodo.17214724},
  orcid        = {0009-0009-3913-6929}
}
```

---

## PhysResearch WorkBench
[Go To WorkBench](https://physai-workbench.vercel.app)

This is a new feature introduced from physresearch-5.5.1 onwards.
An interactive instant code generator(obviously not AI-generated) for [PhysResearch](https://ms-agi.github.io/PhysResearch). Pick a geometry (or upload a mesh),
an equation and a method; the app generates an official PhysResearch script. Its task menu also supports inverse fitting of scalar coefficients for built-in, registered custom and supported LaTeX PDEs, plus sparse PDE discovery from uniformly sampled field grids. Running scripts from Workbench in a connected Python/Jupyter runtime is one option while the other is to run `pip install "physresearch[torch]"` and then run the copied-from-platform script yourself.

Workbench runs entirely in the browser and never sends your script or data to
any server it doesn't already trust: it talks straight to a Jupyter server on
your own machine over a token-authenticated WebSocket
(@jupyterlab/services), the same way JupyterLab itself does. This module is
the "physresearch-runner" side of that connection -- it starts that local server
with the right flags so the browser is allowed to reach it, and prints the
URL (with token) to paste into Workbench's "Local runtime" panel.
```
Install:
    pip install "physresearch[workbench-local]"

Run example:
    physresearch-workbench

    or

    physresearch-workbench --origin <url> # This is strictly for potential contributors,
                                    # ALLOWS TO CHANGE THE ORIGIN(WORKBENCHURL) 
                                    # FOR THAT SPECIFIC RUN

    or

    physresearch-workbench --port <port> --open-browser  # Select a 
                                                   # custom port-> --port <port> , 
                                                   # or add --open-browser 
                                                   # for opening a tab also
```

The local runtime listens on `127.0.0.1` only, refuses remote access, and generates a fresh random token each time it starts. It accepts browser requests only from the origins it prints on startup (`--origin` adds one). Because it runs whatever code the connected page sends, allow only origins you trust, keep the URL with its token private, and stop the process when you finish.

## License

AGPL-3.0 License. See [LICENSE](https://github.com/MS-AGI/PhysResearch/blob/main/LICENSE) file.