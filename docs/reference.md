# Equation reference

The complete table of all **59 built-in equations** gives the
implemented equation, network outputs, point-coordinate order, aliases, and
unit convention for each entry:

**[Open the built-in equation table](equations.md).**

The registry has 73 names, counting nine aliases and five Maxwell reductions.
The table counts each equation once and shows its other names beside it.

Use a registered equation by name:

```python
from physresearch.core.pde_residual import build_residual

residual = build_residual("heat", backend, alpha=0.1)
```

`ProblemSpec(pde_name="heat", ...)` resolves the same registry name for
`AutoOptimizer`. For exact constructor arguments, defaults, source callbacks,
and component ordering, inspect the class:

```python
import inspect
from physresearch.core.pde_residual import PDE_REGISTRY

print(inspect.getdoc(PDE_REGISTRY["navier_stokes"]))
print(inspect.signature(PDE_REGISTRY["navier_stokes"]))
```

Residuals take plain numbers. [`physresearch.units`](tools.md#units-and-dimensions)
provides unit conversion and dimensional checks when you call it.
The [equation table](equations.md) states the unit convention for each
residual; in most cases the caller must choose consistent units.