# Discovering a PDE from field data

`physresearch.core.discovery.discover_pde` estimates a sparse governing equation
from one or more measured fields sampled on a space-time grid. For example,
it can test whether measurements are consistent with
`u_t = c u_xx + ...` and estimate the coefficients. This is equation
discovery, not a forward solver: it does not supply missing measurements,
boundary or initial conditions, or prove that the discovered equation is
unique or physically correct.

## Input data and coordinates

Pass one field as an array, or several coupled fields as a mapping of names to
arrays. Each array must have shape
`(n_x, n_y, ..., n_t)`, matching the coordinate lengths exactly. Coordinates
are one-dimensional, strictly increasing arrays in the order
`[x, y, ..., t]`; time is always the last axis. A mapping's keys determine the
field order unless `fields` is supplied.

The weak-form method supports nonuniform coordinate spacing. Noise estimation
assumes uniform spacing, and the spectral differentiator requires uniform,
periodic spatial axes. The input arrays must be finite and have at least five
samples along every axis.

Use consistent coordinate and field units. The reported coefficients have
the units implied by those inputs; PhysResearch does not infer or convert units.

## A heat-equation example

This example samples a multi-mode solution of `u_t = 0.1 u_xx`. Multiple
modes help distinguish the diffusion term from other candidate terms.

```python
import numpy as np

from physresearch.core.discovery import discover_pde

x = np.linspace(0.0, 2.0 * np.pi, 128, endpoint=False)
t = np.linspace(0.0, 2.0, 100)
X, T = np.meshgrid(x, t, indexing="ij")

modes = [(1.0, 1, 0.3), (0.7, 2, 1.1), (0.5, 3, 2.0)]
u = sum(
    amplitude * np.exp(-0.1 * wave_number**2 * T)
    * np.sin(wave_number * X + phase)
    for amplitude, wave_number, phase in modes
)

result = discover_pde(
    u,
    [x, t],
    fields=["u"],
    periodic=True,
    method="weak",
    max_derivative=2,
    max_power=1,
    seed=0,
)

print(result.summary())
print(result.to_latex())
```

`result.equation()` gives a plain-text equation. `result.summary()` also
reports the selected terms, coefficient uncertainties, estimated noise,
training residual, and blocked held-out cross-validation error.
`result.to_latex()` formats the equation, while `result.to_json()` and
`DiscoveredPDE.from_json(...)` support serialization.

## Choosing the discovery method

* **`method="weak"`** (recommended for noisy data) multiplies the equation by
  compact test functions and integrates by parts. Derivatives are transferred
  to the test functions rather than calculated from the measured field. Noise
  in polynomial field terms can be corrected when `debias_noise=True`.
* **`method="strong"`** estimates derivatives from the measurements. It is
  appropriate for clean data or candidate terms that are not represented in
  conservative form, such as `u_x**2`. Choose `derivative_method="savgol"`,
  `"fd"`, or `"spectral"`; the spectral option is for uniform periodic axes.
  `derivative_factors=2` allows products with two derivative factors.
* **`method="auto"`** runs the weak form first. If estimated noise is below
  2% of the signal, it also tries the strong form and selects it only when its
  held-out error is at least 10% lower. This is a selection heuristic, not a
  guarantee that the true equation is in the candidate library.

`max_derivative` and `max_power` set the candidate library's highest spatial
derivative order and polynomial field degree. Increase them only when the
physics or diagnostics justify the additional candidates. `time_order=1`
fits equations with a first time derivative; `time_order=2` fits equations
with a second time derivative, such as wave equations. `noise_std` can supply
known measurement-noise standard deviations; otherwise PhysResearch estimates
them. The full argument list and defaults are in the
[`discover_pde` API](https://github.com/MS-AGI/PhysResearch/blob/main/src/physresearch/core/discovery.py).

## Interpret warnings and validate the result

Warnings are diagnostics, not test failures. They are also stored in
`result.warnings`. In particular, a small estimated noise level does not mean
the candidate equation library contains the true equation. A large
`cv_error` on nearly noise-free data indicates poor held-out prediction and
can mean that a term is missing. For example, non-conservative terms such as
`u_x**2` require the strong form and multiple derivative factors; a larger
`max_derivative` or `max_power` may also be needed. Inspect the warning,
candidate equation, and held-out error rather than suppressing it.

The method uses sparse regression and blocked cross-validation along time,
but a low cross-validation error is not proof of unique identification.
Check the result against known limiting cases, independent measurements,
physical conservation laws, and alternative candidate libraries. Noise
estimates and recovery are least reliable for strongly correlated or
non-zero-mean noise and when the sampled evolution does not excite enough
independent modes.

## Use the discovered equation in PhysResearch

Convert the equation into a differentiable residual for a chosen backend:

```python
from physresearch.backends import get_backend

backend = get_backend("torch")
residual = result.to_residual(backend)
```

The residual expects model inputs ordered `[x, y, ..., t]` and model outputs
in the discovered field order. It can be passed to PhysResearch's custom-residual
training paths. The returned residual differentiates the model with respect
to its inputs; it is distinct from the numerical derivatives used to discover
the equation.

To add the result to the PDE registry for later use by registry-based
workflows, register it under a name:

```python
result.register("measured_heat")
```

Registration makes the discovered equation available as a residual; it does
not add boundary or initial conditions, and it does not make the fitted
coefficients universal physical constants.

## Time series: `discover_ode`

When the data depend on time only, `discover_ode` finds a sparse polynomial
ODE system with the same machinery (sparse regression, blocked cross-validation,
block-bootstrap stability selection). It needs only NumPy and SciPy.

```python
from physresearch.core import discover_ode

result = discover_ode({"x": x, "y": y, "z": z}, t, max_power=2)
print(result.summary())
trajectory = result.simulate([1.0, 1.0, 1.0], t_eval)   # roll the model out
```

`time_order=1` fits `x' = f(x)`; `time_order=2` fits `x'' = f(x, x')` for
oscillators. Limits: one trajectory per call on a strictly increasing time grid;
terms are polynomial in the state (so `sin(x)` is not searched); derivatives are
estimated numerically, and the reported coefficient spreads are bootstrap
estimates, not guarantees.

## Workbench availability

Choose **Discover an equation from field data** in Workbench's **Task** menu.
Upload a headerless CSV with one flattened grid per column (one column per
field), in C/row-major order for the configured shape. Enter one coordinate
range and axis name per grid dimension, with time last. Workbench builds
uniform coordinate arrays from those ranges; for nonuniform grids or other
advanced options, use the Python API directly. Choose the form, derivative
limits and periodicity, then run to see the equation, diagnostics and JSON
result in the local runtime.

The discovery task is distinct from the existing FNO task: FNO trains an
operator from input/target grid pairs, whereas discovery estimates an
equation from observed field grids. The generated script calls
`discover_pde`; uploaded measurements are sent only to the connected local
runtime for execution. See the
[Workbench guide](https://github.com/MS-AGI/PhysResearch/tree/main/python-packages/physresearch-web#physresearch-workbench)
for runtime setup.