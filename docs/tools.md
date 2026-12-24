# Tools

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

The neural solvers need one tensor backend (`pip install "physresearch[torch]"`,
or JAX, TensorFlow or Paddle). The examples from [Units](#units-and-dimensions)
onwards need only NumPy and SciPy, plus SymPy for symbolic algebra.

## Neural solvers

State the problem and `AutoOptimizer` plans the network, sampling and training.

```python
from physresearch import AutoOptimizer, DomainSpec, ProblemSpec
from physresearch.backends import get_backend

backend = get_backend("torch", device="auto")
domain  = DomainSpec(spatial_dims=1, bounds=[(0.0, 1.0)], time_domain=(0.0, 1.0))
spec    = ProblemSpec(pde_name="heat", domain=domain)
config  = AutoOptimizer(backend, hardware="auto").analyse(spec)
```

PINNs, operators and structure-preserving models are covered in
[Tutorial 1](tutorial1.md), [Hamiltonian and Lagrangian models](guide_h_and_l.md)
and [Graph and operator learning](guide_i_g_d.md). Check any trained network as
in [Validating a solution](guide_val.md).

## Units and dimensions

```python
from physresearch import units

print(units.Q(1.0, "km").to("m"))

# a term with the wrong dimensions is reported
report = units.check_equation_dimensions(
    "u_t + k u_x = 0", field_units={"u": "K"},
    coordinate_units={"x": "m", "t": "s"}, parameters={"k": "m**2/s"},
    raise_on_error=False)
print(report)
```

Here `k` should be a velocity (`m/s`), so the two terms disagree. The module
also has CODATA constants (`units.constants`), natural, geometric, atomic and
Planck unit systems, `buckingham_pi`, `dimensionless_numbers` and
`nondimensionalise`. Units are checked only where you ask: solvers and
residuals still take plain numbers.

## From an action to field equations

```python
from physresearch.domains import eqs_from_tfposa as action

eqs = action.euler_lagrange("u_t**2/2 - c**2*u_x**2/2", fields=("u",))
print(eqs)          # c**2*u_xx - u_tt = 0
print(eqs.latex())
```

`ActionPrinciple` also gives Noether currents, the stress-energy tensor and
the Hamiltonian form. `variational_integrator` steps mechanical systems
directly from the action, and `FieldEquations.register` hands the equations to
the LaTeX residual registry.

## Spectra and eigenvalues

```python
from physresearch.geometry import ball
from physresearch.domains import eigenvalues

res = eigenvalues.schrodinger(ball([0.0, 0.0], 1.0), n_states=4, n=48)
print(res)
```

The same module covers Helmholtz and waveguide modes, Bloch band structures,
Floquet multipliers, linear stability, dispersion relations, one-dimensional
scattering and black-hole quasi-normal modes. `physresearch.domains.spectral` adds
spectral discretisations and level statistics.

## Classical numerics

`physresearch.numerics.solvers` needs no external solver stack.

```python
import numpy as np
from physresearch.numerics import solvers

# stiff ODE with adaptive steps
sol = solvers.integrate_implicit(lambda t, y: -1000 * (y - np.cos(t)),
                                 (0, 1), [0.0], rtol=1e-6)

# finite elements: -Laplacian u = 1, u = 0 on the boundary, refined where needed
mesh = solvers.box_mesh([(0, 1), (0, 1)], 8)
fem = solvers.adaptive_solve(mesh, max_dofs=500, f=1.0, dirichlet=(None, 0.0))

# a shock (inviscid Burgers) on adaptive cells
fv = solvers.solve_conservation(
    lambda u: 0.5 * u**2, lambda u: np.abs(u[0]),
    lambda x: np.where(x < 0.25, 1.0, 0.0), (0, 1), 0.5,
    n=40, scheme="muscl", max_level=3)
print(sol.y[0, -1], fem.mesh.n_nodes, fv.x.size)
```

| Group | Functions |
| --- | --- |
| Time-stepping | `integrate_implicit` (SDIRK, BDF2), `integrate_imex`, `etdrk4` |
| Finite elements | `interval_mesh`, `box_mesh`, `sdf_mesh`, `solve_pde`, `eigs`, `solve_parabolic`, `adaptive_solve` |
| Shock capturing | `solve_conservation` (WENO5 or MUSCL) |
| Eigen back-ends | `eigen` (dense, ARPACK, LOBPCG), `lobpcg_matfree` |
| Design and control | `adjoint_gradient`, `topology_optimize`, `optimal_control` |

Limits: finite elements are linear (P1). Adaptive refinement covers 1-D and
2-D. Three-dimensional `sdf_mesh` output can contain slivers, so check
`Mesh.quality()`. Adaptive finite volume is one-dimensional with a single
global time step. `topology_optimize` treats heat conduction. The matrix-free
eigen-solver accepts a CuPy array module but has only been run with NumPy.

## Continuation and asymptotics

```python
import numpy as np
from physresearch.numerics import analysis

# two folds of p + u - u^3 = 0
branch = analysis.continue_branch(lambda u, p: p + u - u**3, [-1.5], -1.875,
                                  p_range=(-2, 2), ds=0.1)
print(branch)

levels = analysis.bohr_sommerfeld(lambda x: x**2 / 2, (-12, 12), 3)
print(levels)       # harmonic oscillator: 0.5, 1.5, 2.5

import sympy as sp
x, eps = sp.symbols("x epsilon")
for root in analysis.dominant_balances(eps * x**2 + x - 1, x, eps):
    print(root.series)
```

Also available: `switch_branch`, `periodic_orbit`, `continue_periodic`
(Floquet multipliers, period doubling), `perturb_ode`, `wkb_series` and
`multiple_scales_oscillator`.

## Experimental data

```python
import numpy as np
from physresearch import experiment as ex

x = np.linspace(-5, 5, 400)
rng = np.random.default_rng(0)
y = ex.lorentzian(x, 3.0, 0.5, 1.2) + rng.normal(0, 0.02, x.size)

fit = ex.fit_peaks(x, y, profile="lorentzian", yerr=np.full(x.size, 0.02))
print(fit.summary())
```

The pipeline reads CSV, HDF5, NetCDF, FITS, ROOT and instrument files (some
formats need their own reader package), corrects baselines and bad pixels,
analyses signals (Lomb-Scargle, wavelets, Allan deviation, lock-in, noise
spectra), fits with errors in one or both variables and suggests where to
measure next.

## Uncertainty quantification

```python
import numpy as np
from physresearch import uq

t = np.linspace(0, 4, 40)
rng = np.random.default_rng(1)
y = 2.0 * np.exp(-0.7 * t) + rng.normal(0, 0.03, t.size)

def model(t, amplitude, rate):
    return amplitude * np.exp(-rate * t)

est = uq.fisher_uncertainty(model, t, y, 0.03, theta=[2.0, 0.7])
print(est.summary())
```

`physresearch.uq` also offers profile likelihood, bootstrap, MCMC
(`sample_posterior`), error propagation through any function (`propagate`) and
`predictive_band`. Fisher intervals assume the model is nearly linear over the
uncertainty; compare with a profile likelihood or MCMC when it may not be. No
interval accounts for a wrong model.