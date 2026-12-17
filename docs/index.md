# PhysAI documentation

PhysAI is a research framework for physics and mathematics, centred on differential equations. You write down the physics (an
equation, a domain, boundary and initial conditions); PhysAI can solve it with
neural or classical methods, fit unknown coefficients to measurements, infer an
equation from data, and cross-check one answer against another.

These pages are written for physicists. They assume you know what a PDE, a
boundary condition and a Lagrangian are, and they assume **no** machine-learning
background. Each page starts from the physical problem; where a numerical term
is needed it is given its physics reading the first time it appears (see also
the [glossary](glossary.md)).

**New here? Read [What PhysAI does for you](overview.md) first.** It explains,
in one place, the equations that are already built in (including Maxwell,
Dirac and Einstein), the three ways to solve, what `AutoOptimizer` decides for
you, and how to check the result.

## What PhysAI covers

| Task | What PhysAI offers | Read |
| --- | --- | --- |
| Define the equation | 57 built-in equations; your own in Python, LaTeX or tensor notation | [Tutorial 2](tutorial2.md), [Equation reference](reference.md) |
| Simulate and graph formulas | LaTeX/plain-text curves, surfaces, roots, ODEs, maps, and SciPy special functions; includes an interactive Workbench dashboard | [Simulator and graphing](simulator.md) |
| Describe the domain | Signed-distance primitives, CSG, imported meshes, mixed boundary conditions | [Boundaries and geometry](guide_b_and_g.md) |
| Solve it | Neural: PINN, Fourier Neural Operator, spectral-element operator, Deep Ritz. Classical: Dedalus, embedded-boundary finite differences, native adapters | [Tutorial 1](tutorial1.md) |
| Preserve structure | Hamiltonian, Lagrangian and symplectic models | [Hamiltonian and Lagrangian models](guide_h_and_l.md) |
| Learn on meshes and point clouds | Message-passing graph neural network | [Graph neural networks](guide_i_g_d.md#graph-neural-networks) |
| Learn operators | DeepONet | [Integral equations and operator learning](guide_i_g_d.md#deeponet) |
| Solve integral equations | Volterra and Fredholm, classical and neural | [Integral equations and operator learning](guide_i_g_d.md#integro-differential-equations) |
| Fit coefficients | Estimate unknown parameters from measurements | [Inverse problems](guide_inv.md) |
| Discover equations | Sparse inference of an evolution equation from gridded data | [Data-to-PDE discovery](discovery.md) |
| Check the answer | Cross-validation against classical solvers, exact solutions, conservation laws | [Validating a solution](guide_val.md) |
| Measure and see | N-D visualization and animation; backend benchmarks | [Benchmarks](benchmarks.md) |

## Start here

| If you want to… | Read |
| --- | --- |
| See how a physical problem maps onto PhysAI, and when to trust a result | [Concepts: from a physical problem to a checked solution](concepts.md) |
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
| Decide whether a trained network is right | [Validating a solution](guide_val.md) |
| Look up a built-in equation, its sign conventions and its field ordering | [Equation reference](reference.md) |
| Look up a numerical or machine-learning term | [Glossary](glossary.md) |
| Fix an error or a bad result | [Troubleshooting](troubleshooting.md) |

## From physics to a checked solution, in 60 seconds

```
 what you state                  what PhysAI does                          what you check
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
pip install "physai[torch]"       # PyTorch backend (the default)
```

Optional extras: `physai[dashboard]` (live terminal dashboard),
`physai[all]` (everything). Classical reference solvers (Dedalus, FiPy,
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
* **Units.** PhysAI is unit-agnostic. Work in non-dimensional variables of
  order one; see [Concepts](concepts.md#nondimensionalise-first).
* **Backends.** `get_backend("torch")` is the the most used path. **JAX**,
  TensorFlow and Paddle implement the same interface.