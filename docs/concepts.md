# Concepts: from a physical problem to a checked solution

PhysResearch is organised around the physical problem, not around a particular
numerical method. This page explains the ingredients of that problem, which
tool answers which question, what the neural solvers are in physics terms, and
how to decide whether a result can be believed.

## 1. The physical problem

Almost every problem in PhysResearch is the same four statements:

| Ingredient | Written as | In PhysResearch |
| --- | --- | --- |
| **Governing law** | a differential, integral or variational statement, 𝓕[u] = 0, or an action S[q] | a registered equation (59 built in), your own residual in Python, LaTeX or tensor notation, or a learned Hamiltonian / Lagrangian |
| **Domain** | Ω × [0, T], possibly curved, with holes or imported geometry | `DomainSpec`, signed-distance primitives, CSG, mesh import |
| **Boundary and initial data** | 𝓑[u] = g on ∂Ω (Dirichlet, Neumann, Robin, periodic); u(x, 0) = u₀(x) | `BoundaryConditionSet`, initial-condition points and values |
| **Parameters and measurements** | known constants (α, c, ν, ħ, m…); possibly unknown ones, with observations u_obs | equation keyword arguments; `TrainableCoefficient`; data points and values |

Point coordinates are rows `[x₁, …, x_d, t]`: space first, **time last**. A
residual is the left-hand side minus the right-hand side of your equation, so an
exact solution has zero residual everywhere.

Solvers and residuals take plain numbers. Choose one consistent system (or
nondimensionalise, for which [`physresearch.units`](tools.md#units-and-dimensions)
helps) and keep to it; the [equation table](equations.md) lists
which equations carry fixed conventions, such as geometric units for the
Einstein equations.

## 2. Which question are you asking?

| Question | Physics statement | Tool in PhysResearch |
| --- | --- | --- |
| What does the field look like? | Evaluate or plot a formula, curve, surface, ODE or simple 1-D/2-D PDE | [Simulator](simulator.md) (NumPy/SciPy only) |
| Forward problem | Coefficients, geometry and data known; find u | neural solvers, or classical reference solvers, [Tutorial 1](tutorial1.md) |
| Non-rectangular region, mixed boundary conditions | 𝓑 differs on different parts of ∂Ω | [Boundaries and geometry](guide_b_and_g.md) |
| Inverse problem | An unknown coefficient or field; measurements of u | [Inverse problems](guide_inv.md) |
| Law discovery | Which evolution equation fits this gridded data? | [Data-to-PDE discovery](discovery.md) |
| Conservative dynamics | Learn H or L from trajectories; keep energy or symplectic structure | [Hamiltonian and Lagrangian models](guide_h_and_l.md) |
| Variational problems | Minimise an energy functional | Deep Ritz, [guide](guide_b_and_g.md) |
| Integral and integro-differential equations | Volterra, Fredholm, memory kernels | [Integral equations](guide_i_g_d.md) |
| Is this answer right? | Compare with exact solutions, conservation laws, limits, an independent code | [Validating a solution](guide_val.md) |

## 3. How the neural solvers work, in physics language

A classical code discretises Ω onto a grid or a basis and solves for a vector of
numbers. A neural solver instead represents the solution as a **trial
function** u_θ(x, t) with adjustable parameters θ. It is a variational ansatz,
a very flexible one.

Because u_θ is an explicit differentiable function, ∂ₜu_θ, ∇u_θ and Δu_θ are
exact analytic derivatives of the ansatz, obtained by automatic
differentiation, not finite differences. The residual
r(x, t) = 𝓕[u_θ]\(x, t) can therefore be evaluated at any point.

The parameters θ are adjusted to minimise a weighted constraint functional:

```
J(θ) = w_pde ⟨ |𝓕[u_θ]|² ⟩_Ω×[0,T]      the law, sampled in the bulk
     + w_bc  ⟨ |𝓑[u_θ] − g|² ⟩_∂Ω       boundary data
     + w_ic  ⟨ |u_θ(x,0) − u₀|² ⟩_Ω      initial data
     + w_data ⟨ |u_θ − u_obs|² ⟩          measurements (optional)
```

where ⟨·⟩ is an average over sampled points, i.e. a Monte-Carlo estimate of
the integral. The training log reports the terms as `pde=`, `bc=`, `ic=`
(and `data=`). The weights balance the terms. They are not uncertainties.

For mechanics, a learned **Hamiltonian** or **Lagrangian** network instead
represents H(q, p) or L(q, q̇); the equations of motion come from
Hamilton's or the Euler–Lagrange equations, so energy structure is built in
rather than penalised.

A few terms you will see in the code and logs, with their physics reading:

| Term | Physics reading |
| --- | --- |
| Collocation points | Sample points where the law is enforced |
| Training, epoch, step | Minimising J(θ); one iteration of the minimiser |
| Learning rate | Step size of the minimiser |
| Loss | J(θ): the weighted sampled violations of the law and data |
| Autodiff | Exact derivatives of the trial function |

The complete list is in the [glossary](glossary.md).

## 4. What PhysResearch adds around the solver

* **A registry of governing equations** (`PDE_REGISTRY`): name an equation
  instead of coding its residual. See the [equation reference](reference.md).
* **Your own laws**: write a residual in Python, from LaTeX, or in tensor
  notation ([Tutorial 2](tutorial2.md)).
* **`AutoOptimizer`**: reads the equation's order, nonlinearity and stiffness
  and proposes network size, step size, number of sample points and term
  weights. Everything can be overridden.
* **Geometry**: signed-distance primitives, CSG and mesh import, with
  Dirichlet, Neumann, Robin or periodic conditions on any part of the boundary.
* **Structure-preserving models**: Hamiltonian, Lagrangian, symplectic and
  Deep Ritz.
* **Independent classical solvers** (Dedalus, embedded-boundary finite
  differences, optional native adapters) to cross-check a neural answer.

## 5. The workflow

1. **Nondimensionalise** so variables are O(1).
2. **State the domain**: `DomainSpec(spatial_dims, bounds, time_domain)`, or a
   signed-distance region.
3. **State the law**: a built-in name, or your own residual.
4. **Let `AutoOptimizer` propose a configuration**
   (`AutoOptimizer(backend).analyse(ProblemSpec(...))`), then adjust it.
5. **Supply boundary, initial and interior sample points**, build a `Trainer`
   and call `train()`.
6. **Check the physics**: exact solution, conserved quantities, limits,
   independent solver ([Validating a solution](guide_val.md)).

## 6. Practical advice that matters more than any option

### Nondimensionalise first
The optimiser behaves badly when variables span many orders of magnitude.
Rescale lengths, times and fields so typical values are O(1). A heat problem
with α = 10⁻⁶ m²/s on a 1 m domain should be run in rescaled time, not raw SI
numbers. `physresearch.units.nondimensionalise` picks scales and reports the
dimensionless groups for you.

### The loss value is not the error
A small J means the *constraints you sampled* are nearly satisfied. It does not
bound the error in u, and it says nothing about points between the samples. The
common failure is a boundary term that is tiny only because its weight is small,
or the reverse. Read `pde`, `bc` and `ic` separately, then test with the
physics: conserved quantities, symmetries, known limits, residual at fresh
points.

### Be careful what you call "converged"
Minimisation is non-convex and starts from a random initial θ, so results
depend on the seed. Run two or three seeds on any result you intend to publish
and report the spread. `physresearch.set_global_seed(seed)` fixes it.

### Known hard regimes
Expect more effort (more points, longer training, careful weighting, time
curriculum) for high-frequency or multi-scale solutions, sharp fronts and
shocks, stiff reaction terms, long time horizons and fourth-order and higher
equations. The `AutoOptimizer` settings are starting points there, not
guarantees. If you hit that wall, a classical solver is often the better tool,
and PhysResearch's cross-validation makes the comparison cheap.

### Cost
Training is an optimisation, not a solve: it can take minutes where a spectral
code takes milliseconds. Neural solvers earn their cost for inverse problems,
irregular geometry, combining data with physics, and a smooth differentiable
surrogate, not usually for raw speed on a standard forward problem. See
[Tutorial 1](tutorial1.md) for a reproducible script; runtime and accuracy
depend on initialisation, sampling, settings, backend and hardware, so measure
them for your own run.