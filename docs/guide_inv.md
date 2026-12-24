# Inverse problems: fitting unknown coefficients

In a forward problem you know the equation's coefficients and want the field.
In an **inverse problem** you have measurements of the field and want the
coefficients: a diffusivity, a wave speed, a coupling constant. This is where
PINNs are often most useful, because the equation and the data are fitted
*together* in one optimisation, with no repeated forward solves.

The idea: add the coefficient to the set of trainable parameters. The loss then
contains the PDE residual (which depends on the coefficient) *and* the misfit
to your observations (`data=` in the log).

## Scalar coefficient

```python
from physresearch.core.inverse import TrainableCoefficient
from physresearch.core.pde_residual import HeatResidual
from physresearch.trainer import Trainer

trainer = Trainer(
    backend, config, model,
    HeatResidual(backend, alpha=0.05),            # deliberately imperfect initial guess
    collocation_points=collocation_points,
    ic_points=initial_points, ic_values=initial_values,
    data_points=observation_points,               # where you measured, rows [x, t]
    data_values=observed_values,                  # what you measured, shape (N, 1)
    trainable_coefficients=[
        TrainableCoefficient("alpha", initial=0.05, positive=True),
    ],
)
history = trainer.train()
print("Estimated diffusivity:", trainer.coefficients["alpha"])
```

`history.coefficients["alpha"]` records the estimate at every logged step, so
you can plot it and see whether it has stopped moving.

The complete, runnable synthetic example is
[`inverse_heat_diffusivity.py`](https://github.com/MS-AGI/PhysResearch/blob/main/examples/inverse_heat_diffusivity.py).

## Use inverse fitting in Workbench

Choose **Fit unknown PDE coefficient(s)** from Workbench's **Task** menu.
Inverse fitting is available for any built-in PDE, a custom PDE registered in
the connected runtime, or a supported equation written in Workbench's LaTeX
editor. Enter one or more unknown scalar coefficients as comma-separated
`parameter=initial_guess` pairs. Names must match the residual's parameters;
for a residual attribute with a different name, use
`constructor_parameter=initial_guess->residual_attribute` (for example,
Einstein's `cosmological_constant=0.1->Lambda`). For LaTeX equations, declare
each parameter in the equation's **Parameters** field as well.

The residual must use each selected coefficient at evaluation time. Some
equations have no scalar coefficient to fit, and a custom residual must be
registered in the connected runtime before the generated script runs. The
generated PINN determines the number of field components from the selected
equation. Upload a headerless CSV with one measurement per row, ordered as
`[spatial coordinates..., time if time-dependent, field components...]`;
component order is the PDE's output order (for LaTeX, the declared field
order). Workbench can constrain every fitted coefficient to be positive, or
leave coefficients unconstrained for signed parameters.

The generated PINN uses the PDE residual and measurement loss; it does **not**
create boundary or initial conditions. The observations must sufficiently
constrain both the field and the fitted coefficients. For explicit boundary
or initial data, spatially varying coefficients, or more control over each
coefficient's bounds, use the Python API below.

### Requirements on the residual

* The residual must **read the coefficient at evaluation time** (for example
  `self.alpha` inside `HeatResidual.__call__`). A value converted to a Python
  float, or cached into a derived quantity when the residual is built,
  cannot be optimised.
* Use `positive=True` (or `bounds=(lo, hi)`) for physically positive
  quantities so the optimiser cannot wander to a nonsensical sign.

## Coefficient that varies in space

`TrainableField` learns a coefficient *function*, α(x), represented by its
own small network:

```python
from physresearch.core.inverse import TrainableField

alpha_field = TrainableField("alpha", initial=0.2, input_dims=(0,), positive=True)
# input_dims=(0,) means alpha depends on the first input column, x.
# After training:   trainer.field_values("alpha", points)
```

The residual receives the field as a per-point tensor, so it must combine it
elementwise with other per-point quantities.

## Making an inverse problem well-posed

An inverse problem is only as good as its data.

* **Identifiability.** The data must actually depend on the coefficient. A
  heat equation observed only at t = 0 cannot determine α.
* **Enough collocation points.** If the network can represent your data well
  but the PDE is enforced at too few points, it can satisfy the equation at
  the sampled points while violating it in between, and the coefficient may
  remain poorly identified. The checked-in inverse training test uses 192
  collocation points and 200 epochs, and only checks that the estimate moves
  toward the known value; it is not evidence of convergence or of a particular
  accuracy. The runnable
  [`inverse_heat_diffusivity.py`](https://github.com/MS-AGI/PhysResearch/blob/main/examples/inverse_heat_diffusivity.py)
  uses 2048 collocation points and 5000 epochs, but its result is still
  dependent on the run and should be checked against fresh residual points.
* **Learning rate.** A positive coefficient is learned in log space, so at the
  default rate it creeps towards the answer. Raise it, for example
  `from dataclasses import replace; config = replace(config, training=replace(config.training, learning_rate=2e-3))`,
  and confirm from `history.coefficients` that the estimate has levelled off.
* **Noise.** Real data are noisy. Test on synthetic data with noise at your
  expected level first (generate data from a known α, add noise, and see
  whether you recover α).
* **Check the estimate's stability.** Re-run with different seeds and
  different initial guesses. Large changes can indicate weak identifiability
  or sensitivity to optimization.
* **Compare with a profile.** Fix the coefficient at a few values, train the
  field each time, and plot the final loss against the coefficient. A clear
  minimum is the best evidence of identifiability.
* **Uncertainty.** The inverse trainer returns a point estimate. For
  intervals, use [`physresearch.uq`](tools.md#uncertainty-quantification)
  with a model or forward solver for your data (`uq.as_problem(residuals=...)`
  wraps any solver); repeated training runs give only a rough spread.

## Variational inverse problems

`DeepRitzTrainer` accepts the same `TrainableCoefficient`/`TrainableField`
objects; the energy density then receives a `coefficients` mapping. Observations
are required.