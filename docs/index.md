# PhysAI documentation

PhysAI solves differential equations by training a neural network to satisfy
them. You write down the physics (an equation, a domain, boundary and initial
conditions); PhysAI handles the network, the optimiser and the bookkeeping.

These pages are written for physicists. They assume you know what a PDE, a
boundary condition and a Lagrangian are, and they assume **no** machine-learning
background. Every ML term is translated into physics language the first time it
appears (see also the [glossary](glossary.md)).

## Start here

| If you want to… | Read |
| --- | --- |
| Understand what the method actually does, and when to trust it | [Concepts: a physicist's view of PINNs](concepts.md) |
| Browse and run the checked-in examples | [Runnable examples](examples.md) |
| Solve your first problem end-to-end (heat equation, checked against the exact answer) | [Tutorial 1: the heat equation](tutorial1.md) |
| Solve *your own* equation, not one from the built-in list | [Tutorial 2: register your own PDE](tutorial2.md) |
| Put boundary conditions on a non-rectangular domain | [Boundary conditions and geometry](guide_b_and_g.md) |
| Learn Hamiltonian/Lagrangian dynamics or symplectic flow maps | [Hamiltonian and Lagrangian models](guide_h_and_l.md) |
| Fit an unknown coefficient (diffusivity, coupling, …) to measurements | [Inverse problems](guide_inv.md) |
| Decide whether a trained network is right | [Validating a solution](guide_val.md) |
| Look up a built-in equation, its sign conventions and its field ordering | [Equation reference](reference.md) |
| Decode a machine-learning term | [Glossary](glossary.md) |
| Fix an error or a bad result | [Troubleshooting](troubleshooting.md) |

## The 60-second picture

```
 physics you write                 what PhysAI does                      what you get
 ─────────────────                 ────────────────                      ────────────
 equation  F[u] = 0     ──►   u_θ(x, t) = neural network ansatz   ──►   u_θ(x, t): a smooth,
 domain  Ω × [0, T]            sample points in Ω                        differentiable function
 boundary + initial data       minimise  ⟨|F[u_θ]|²⟩ + ⟨|BC|²⟩ + ⟨|IC|²⟩  you can evaluate anywhere
                               (derivatives by automatic differentiation)
```

PINN training does not use a spatial mesh or explicit time-stepping. The
network represents the solution, and the training objective is a weighted
mean-square violation of the equation and constraints at sampled points. Even
zero sampled loss does not prove that the constraints hold everywhere in the
domain.

## Install

```bash
pip install physai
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
* **Backends.** `get_backend("torch")` is the best-tested path. JAX,
  TensorFlow and Paddle implement the same interface.