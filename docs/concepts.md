# Concepts: a physicist's view of PINNs

## What a physics-informed neural network is

Suppose you want u(x, t) satisfying a PDE  𝓕[u] = 0  on a domain Ω × [0, T],
with boundary data  𝓑[u] = g  on ∂Ω and initial data  u(x, 0) = u₀(x).

A classical solver discretises Ω into a grid or basis and solves for a vector
of numbers. A **physics-informed neural network (PINN)** instead represents the
solution as a *parametrised function* u_θ(x, t), a neural network with
parameters θ (the "weights"). It is an ansatz, like a variational trial
function, but a very flexible one.

Because u_θ is an explicit differentiable function, ∂ₜu_θ, ∇u_θ and Δu_θ are
obtained exactly by **automatic differentiation** (not finite differences).
You can therefore evaluate how badly the equation is violated at any point,
the **residual** r(x, t) = 𝓕[u_θ](x, t).

Training adjusts θ to minimise

```
L(θ) = w_pde ⟨ |𝓕[u_θ]|² ⟩_Ω×[0,T]      equation residual
     + w_bc  ⟨ |𝓑[u_θ] − g|² ⟩_∂Ω       boundary mismatch
     + w_ic  ⟨ |u_θ(x,0) − u₀|² ⟩_Ω      initial-condition mismatch
     + w_data ⟨ |u_θ − u_obs|² ⟩          measurements (optional)
```

where ⟨·⟩ is an average over randomly chosen points. In PhysAI these show up
in the training log as `pde=`, `bc=`, `ic=` (and `data=`).

| ML term | Physics reading |
| --- | --- |
| Network, model | Trial function / ansatz u_θ(x, t) |
| Weights θ, "training" | Variational parameters, minimisation |
| Collocation points | Sample points where the equation is enforced (Monte-Carlo quadrature of the residual) |
| Loss | Weighted sum of squared violations at sampled points; zero empirical loss does not guarantee satisfaction between those points |
| Epoch / step | One optimiser iteration |
| Learning rate | Step size of the minimiser |
| Autodiff | Exact analytic derivatives of the ansatz |

## What PhysAI adds on top

* **A registry of governing equations** (`PDE_REGISTRY`), so you can name an
  equation instead of coding its residual. See the
  [equation reference](reference.md).
* **`AutoOptimizer`**, which looks at the equation order, nonlinearity and
  stiffness and picks network size, learning rate, number of sample points and
  loss weights for you. You can still override everything.
* **Geometry**: domains defined by signed-distance functions and CSG
  (`box`, `ball`, `union`, `difference`, mesh import…) with Dirichlet,
  Neumann, Robin or periodic conditions on any part of the boundary.
* **Structure-preserving models** for mechanics and field theory (Hamiltonian,
  Lagrangian, symplectic and Deep Ritz networks).
* **Cross-validation** against independent classical solvers.

## The workflow in six steps

1. **Nondimensionalise** the problem so variables are O(1).
2. **Describe the domain**: `DomainSpec(spatial_dims, bounds, time_domain)`.
3. **Choose the equation**: a built-in name, or your own residual
   ([Tutorial 2](tutorial2.md)).
4. **Let `AutoOptimizer` choose a configuration**
   (`AutoOptimizer(backend).analyse(ProblemSpec(...))`).
5. **Sample points** for the interior (collocation), boundary and initial
   conditions, then build a `Trainer` and call `train()`.
6. **Validate**: compare against an exact solution, a classical solver, and
   conservation laws ([Validating a solution](guide_val.md)).

## Practical advice that matters more than any option

### Nondimensionalise first
Networks are poorly conditioned when variables span many orders of magnitude.
Rescale lengths, times and fields so that typical values are O(1) before you
begin. A heat problem with α = 10⁻⁶ m²/s on a 1 m domain should be run with
rescaled time, not raw SI numbers.

### The loss value is not the error
A small loss means the *constraints you sampled* are nearly satisfied. It does
not, by itself, bound the error in u. Always check against something
independent. The most common way to be fooled is a network that satisfies the
PDE in the interior but the boundary term is tiny because it has low weight, or
vice versa. Read the individual `pde`, `bc`, `ic` terms, not only the total.

### Be careful what you call "converged"
PINNs are optimised with a non-convex optimiser from a random start. Results
depend on the seed. Run two or three seeds on any result you intend to
publish and report the spread. `physai.set_global_seed(seed)` fixes it.

### Known hard regimes
Expect more effort (more points, longer training, careful weighting, or
curriculum in time) for: high-frequency or multi-scale solutions, sharp
fronts and shocks, stiff reaction terms, long time horizons, and higher-order
equations (fourth order and above). The `AutoOptimizer` heuristics are
starting points for these, not guarantees. If you hit this wall, a classical
solver is often the better tool, and PhysAI's cross-validation makes that
comparison cheap.

### Cost
Training is an optimisation, not a solve: it can take minutes where a
spectral code takes milliseconds. PINNs pay off for inverse problems, for
irregular geometries, for coupling data with physics, and for producing a
smooth, differentiable surrogate, not usually for raw speed on a standard
forward problem. See [Tutorial 1](tutorial1.md) for a reproducible script;
runtime and accuracy depend on the model initialization, sampling, settings,
backend and hardware, so measure them for your own run.