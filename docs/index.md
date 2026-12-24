# PhysResearch documentation

PhysResearch is a research framework for physics and mathematics, centred on differential equations. You write down the physics (an
equation, a domain, boundary and initial conditions); PhysResearch can solve it with
neural or classical methods, fit unknown coefficients to measurements, infer an
equation from data, and cross-check one answer against another.

These pages are written for physicists. They assume you know what a PDE, a
boundary condition and a Lagrangian are, and they assume **no** machine-learning
background. Each page starts from the physical problem; where a numerical term
is needed it is given its physics reading the first time it appears (see also
the [glossary](glossary.md)).

**New here? Read [What PhysResearch does for you](overview.md) first.** It explains,
in one place, the equations that are already built in (including Maxwell,
Dirac and Einstein), the three ways to solve, what `AutoOptimizer` decides for
you, and how to check the result.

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

## Start here

| If you want to… | Read |
| --- | --- |
| See how a physical problem maps onto PhysResearch, and when to trust a result | [Concepts: from a physical problem to a checked solution](concepts.md) |
| Plot an equation or explore special functions interactively | [Simulator and graphing dashboard](simulator.md) |
| Browse and run the checked-in examples | [Runnable examples](examples.md) |
| Infer a governing PDE from gridded measurements | [Data-to-PDE discovery](discovery.md) |
| Compare training workloads and supported backends | [Performance benchmarks](benchmarks.md) |
| Fit training to your GPU/CPU memory and precision support | [Hardware-aware training](hardware.md) |
| Solve your first problem end-to-end (heat equation, checked against the exact answer) | [Tutorial 1: the heat equation](tutorial1.md) |
| Solve *your own* equation, not one from the built-in list | [Tutorial 2: register your own PDE](tutorial2.md) |
| Put boundary conditions on a non-rectangular domain | [Boundary conditions and geometry](guide_b_and_g.md) |
| Learn Hamiltonian/Lagrangian dynamics or symplectic flow maps | [Hamiltonian and Lagrangian models](guide_h_and_l.md) |
| Work on meshes and point clouds | [Graph neural networks](guide_i_g_d.md#graph-neural-networks) |
| Map input functions to solutions (operator learning) | [Integral equations and operator learning](guide_i_g_d.md#deeponet) |
| Solve Volterra or Fredholm integral equations | [Integral equations and operator learning](guide_i_g_d.md#integro-differential-equations) |
| Fit an unknown coefficient (diffusivity, coupling, …) to measurements | [Inverse problems](guide_inv.md) |
| Decide whether a trained network is right, including conservation laws and symmetries | [Validating a solution](guide_val.md) |
| Use a ready-made reference: spin chains, QFT, lattice Monte Carlo, band structure, optics, fluids, N-body | [Domain toolkits](domains.md) |
| Use units, eigen-solvers, classical numerics, experimental data or uncertainties | [Tools](tools.md) |
| Look up a built-in equation, its sign conventions and its field ordering | [Equation reference](reference.md) |
| Look up a numerical or machine-learning term | [Glossary](glossary.md) |
| Fix an error or a bad result | [Troubleshooting](troubleshooting.md) |

## From physics to a checked solution, in 60 seconds

```
 what you state                  what PhysResearch does                          what you check
 ──────────────                  ────────────────                          ──────────────
 law          F[u] = 0     ──►   builds a residual from the registry,  ──►  exact solutions, conserved
 domain       Ω × [0, T]         LaTeX, or your own Python                   quantities, limits and symmetries
 data         B[u] = g           solves with a classical or neural method    residual at fresh points
 unknowns     α, c, …            fits unknown coefficients to measurements   an independent classical solver
```

A neural solver uses no spatial mesh and no explicit time-stepping. The
solution is a trial function u_θ(x, t) with derivatives from automatic
differentiation, and its parameters are adjusted to reduce the mean-square
violation of the law and the data at sampled points. Even zero sampled
violation does not prove the constraints hold everywhere in the domain, which
is why checking against the physics is part of the workflow, not an extra.

## Install

```bash
pip install "physresearch[torch]"       # PyTorch backend (the default)
```

Optional extras: `physresearch[dashboard]` (live terminal dashboard),
`physresearch[field-theory]` (Cadabra tensor notation, Linux), `physresearch[mesh]`,
`physresearch[workbench-local]`, and `physresearch[all]` (every backend plus dashboard, chat,
mesh and workbench-local). The domain toolkits and verification checks need no
extra. Classical reference solvers (Dedalus, FiPy,
FEniCS, Meep) are installed separately with Conda; see
[Validating a solution](guide_val.md#installing-the-classical-solvers).

## Conventions used everywhere

* **Coordinate order.** Input points are rows `[x₁, …, x_d, t]`: space first,
  **time last**. A 1-D time-dependent problem has two columns `[x, t]`.
* **Fields are columns.** A model with `n_output` fields returns an array of
  shape `(N, n_output)`. For complex fields (ψ) the components are stored as
  real and imaginary parts; the [equation reference](reference.md)
  gives the order for each built-in equation.
* **Residual sign.** A residual is the left-hand side minus the right-hand
  side, so a perfect solution gives zero. `PoissonResidual` is `−Δu − f`.
* **Units.** Solvers take plain numbers. Work in non-dimensional variables of
  order one ([`physresearch.units`](tools.md#units-and-dimensions) can help); see [Concepts](concepts.md#nondimensionalise-first).
* **Backends.** `get_backend("torch")` is the most used path. **JAX**,
  TensorFlow and Paddle implement the same interface.