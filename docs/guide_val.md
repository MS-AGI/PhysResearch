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
from physai.visualization import plot_loss_history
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

`physai.utils` also provides `relative_l2_error`, `relative_linf_error`,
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
mass, momentum, energy, norm ∫|ψ|² dx, entropy production. Quadrature on a
fine grid is enough. These are strong, equation-specific tests that a
mean-square residual does not guarantee.

## 5. Check against limits and symmetries

Test a known asymptotic limit, a symmetry (parity, translation), a scaling
law, or a dispersion relation. For wave-type problems, compare the spectrum
(`plot_spectrum`) with the expected modes.

## 6. Repeat with different seeds and point sets

Rerun with two or three seeds (`physai.set_global_seed`) and different sample
points. If the answer changes at the level you care about, it is not yet
trustworthy. Report the spread.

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

For other geometries, or when Dedalus is not installed, PhysAI can build a
reference with its own routines: embedded-boundary finite differences for
Poisson, Helmholtz and heat, and a general `autosolve` (smooth
radial-basis-function collocation) for registered or user-defined residuals.
[`wave_cross_validation.py`](https://github.com/MS-AGI/PhysAI/blob/main/examples/wave_cross_validation.py) runs the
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
python -m physai.solver_setup          # creates the "physai-solvers" conda env
conda activate physai-solvers
python -m pip install "physai[torch]"
```

Set `PHYSAI_NO_SOLVER_NOTICE=1` to silence the import-time reminder.