# Validating a solution

A PINN does not come with an error bar. A low loss tells you the *sampled*
constraints are nearly met; it does not tell you how far u_θ is from the true
solution. Treat every result as a hypothesis and test it. Here are the checks,
from cheapest to strongest.

## 1. Read the loss terms separately

The training log prints each term: `pde=…  bc=…  ic=…` (and `data=…` with
measurements; named boundary conditions appear under their own names). A
healthy run has **all** terms small. If `pde` is tiny but `ic` is large, the
network has found a solution of the equation that is not *your* solution.

`plot_loss_history` draws the total and per-term curves:

```python
from physresearch.visualization import plot_loss_history
fig, ax = plot_loss_history(history)
fig.savefig("loss.png", dpi=150)
```

Flat curves that are still falling at the end mean the run is not converged.

## 2. Compare with an exact solution

If a closed form exists (even for a special case such as one eigenmode),
evaluate both on a fine grid and report a relative L2 error:

```python
import numpy as np
err = np.linalg.norm(pred - exact) / np.linalg.norm(exact)
```

`physresearch.utils` also provides `relative_l2_error`, `relative_linf_error`,
`rmse`, `r_squared` and `compute_metrics`. Report both L2 *and* L∞ when you
care about local features such as fronts and peaks; L2 hides localised
failures.

## 3. Map the residual

Evaluate the residual on a *fresh* set of points that were never used in
training. Collocation points always have a small residual because the network
was fitted to them; new points show whether it generalises. Plot it with
`plot_residual_field`. Structured residual (concentrated near a boundary,
corner or front) tells you where to add points.

## 4. Check conserved quantities

Evaluate integrals the physics says must be constant or monotonic: total
mass, momentum, energy, norm ∫|ψ|² dx, entropy production. These are strong,
equation-specific tests that a mean-square residual does not guarantee.
`physresearch.verification` does the quadrature and the drift bookkeeping for you;
see [Check the physics with `physresearch.verification`](#check-the-physics-with-physresearchverification).

## 5. Check against limits and symmetries

Test a known asymptotic limit, a symmetry (parity, translation), a scaling
law, or a dispersion relation. For wave-type problems, compare the spectrum
(`plot_spectrum`) with the expected modes. Constraints such as ∇·B = 0, Gauss's
law, gauge conditions and the Einstein constraint equations, and symmetry
checks on a computed field, are in `physresearch.verification` too.

## 6. Repeat with different seeds and point sets

Rerun with two or three seeds (`physresearch.set_global_seed`) and different sample
points. If the answer changes at the level you care about, it is not yet
trustworthy. Report the spread.

## Native reference solvers

For problems that need no external package,
[`physresearch.numerics.solvers`](tools.md#classical-numerics) provides finite
elements, shock-capturing finite volumes and stiff time-steppers. Refine the mesh
or step first, so you know the reference has converged.

## Check the physics with `physresearch.verification`

A small residual is a statement about the *equation*. `physresearch.verification`
tests the *solution*: whether it conserves what the physics says it must,
satisfies the constraints that come with the equation, and respects its
symmetries. It uses NumPy and SciPy only (SymPy for `find_lie_symmetries`), so
it works with any backend and with fields that did not come from PhysResearch.

Everything operates on a `GriddedSolution`: named fields on a tensor grid. Build
one from arrays, from a callable such as the `model_fn` a solver returns, or
from the dictionary returned by `autosolve` (evaluated on a grid you choose):

```python
import numpy as np
from physresearch.verification import GriddedSolution, check_conservation, wave_energy

x = np.linspace(0.0, 2 * np.pi, 128, endpoint=False)
t = np.linspace(0.0, 2.0, 81)
X, T = np.meshgrid(x, t, indexing="ij")           # axis order = array order
sol = GriddedSolution({"x": x, "t": t}, {"u": np.sin(X - T)}, periodic=["x"])

report = check_conservation(sol, {"energy": wave_energy("u", c=1.0)},
                            time_axis="t", tol=1e-3)
print(report)            # PASS/FAIL per quantity: initial value, max drift, tolerance
assert report.passed
```

| Check | Functions |
| --- | --- |
| **Conservation over time** (field solutions) | `check_conservation` with `total`, `norm_squared`, `first_moment`, `wave_energy`, `wave_momentum`, `schrodinger_energy`, or your own density via `integral_over_space` |
| **Conservation along a trajectory** | `check_conservation_trajectory` with `angular_momentum`, `runge_lenz` or any callable invariant of the state |
| **Local conservation** (continuity equations) | `check_continuity`, with `wave_energy_current` and `schrodinger_charge_current` |
| **Constraints** | `check_divergence_free` (∇·B = 0, incompressibility), `check_gauss_law`, `check_lorenz_gauge`, `check_coulomb_gauge`, `check_de_donder_gauge` |
| **General relativity** | `check_einstein_equations`, `check_einstein_constraints`, plus `christoffel`, `riemann` and `einstein_tensor` for a metric given as a function |
| **Symmetry of the solution** | `check_equivariance` and `check_gauge_invariance`, with the group actions `rotation_2d`, `rotation_3d`, `translation` and `lorentz_boost` |
| **Symmetry of the equation** | `find_lie_symmetries`: Lie point symmetries within a polynomial ansatz |
| **Symmetry by construction** | `invariant_features` and `InvariantModel`, so a network cannot break the symmetry |

Each check returns a result object with `passed`, a one-line `summary()` and
the underlying numbers (`max_abs_drift`, `relative_l2`, and so on), so a script
can assert on it and a person can read it.

How to read the results:

* Tolerances are relative by default. For a quantity that starts at zero (a
  momentum, say) pass `scale={"name": value}` or `relative=False`; otherwise the
  drift is measured against a value that is not meaningful.
* Derivative-based checks (`check_divergence_free`, the gauge and Gauss checks)
  trim `trim=2` grid points from each edge, where finite differences are least
  accurate. A violation that scales with grid spacing is discretisation, not
  physics; refine the grid and see whether it falls.
* `check_equivariance` tests the *solution*. A symmetric equation with an
  asymmetric initial condition correctly fails it. Use `find_lie_symmetries` to
  ask what the *equation* allows.
* For the Einstein checks, the metric must be given as a function of
  coordinates; the curvature is found by finite differences with a round-off
  allowance, so a flat metric is not flagged for numerical noise.

A passing check does not prove the solution is right; a failing one is a clear
sign it is wrong, and often says where. The domain toolkits in
[`physresearch.domains`](domains.md) supply independent reference trajectories to
check against.

## Independent numerical solvers

The strongest check is an independent classical solution.
`Trainer.cross_validate(...)` evaluates your trained network on the classical
solver's grid and returns absolute and relative L2 errors per field. Training
is not touched.

For a box domain, with Dedalus (needs the Conda solver stack):

```python
metrics = trainer.cross_validate(
    domain_type="chebyshev", bounds=(0.0, 1.0), variables=["u"],
    equations=["dt(u) - dx(dx(u)) = 0"],
    bcs=["left(u) = 0", "right(u) = 0"],
    ics={"u": lambda x: np.sin(np.pi * x)},
    stop_time=0.1, grid_points=128,
)
# {"u_l2_abs": ..., "u_l2_rel": ..., "u_n_compared": ...}
```

For other geometries, or when Dedalus is not installed, PhysResearch can build a
reference with its own routines: embedded-boundary finite differences for
Poisson, Helmholtz and heat, and a general `autosolve` (smooth
radial-basis-function collocation) for registered or user-defined residuals.
[`wave_cross_validation.py`](https://github.com/MS-AGI/PhysResearch/blob/main/examples/wave_cross_validation.py) runs the
wave equation both ways. Native
adapters for FiPy, FEniCS/FEniCSx and Meep are available through
`solver_method="fipy" | "fenics" | "fenicsx" | "meep"`.

**Which to trust?** A classical solver converged under mesh refinement is the
reference. `autosolve` is a general-purpose collocation method, so *its*
accuracy also depends on smoothness and resolution; check its
`residual_norm` and `optimizer_result.success` before using it as ground
truth.

### Installing the classical solvers

Dedalus, FiPy, FEniCS and Meep use compiled dependencies and are installed by
a bundled Conda installer, never automatically:

```bash
python -m physresearch.solver_setup          # creates the "physresearch-solvers" conda env
conda activate physresearch-solvers
python -m pip install "physresearch[torch]"
```

Set `PHYSRESEARCH_NO_SOLVER_NOTICE=1` to silence the import-time reminder.