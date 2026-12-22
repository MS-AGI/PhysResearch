# Equation reference

The complete table of all **58 distinct built-in residuals** gives the
implemented equation, network outputs, point-coordinate order, aliases, and
unit convention for each entry:

**[Open the built-in equation table](equations.md).**

The registry has 64 names because seven names are aliases for existing
residuals. The table counts each residual class once and shows its aliases
beside it.

Use a registered equation by name:

```python
from physai.core.pde_residual import build_residual

residual = build_residual("heat", backend, alpha=0.1)
```

`ProblemSpec(pde_name="heat", ...)` resolves the same registry name for
`AutoOptimizer`. For exact constructor arguments, defaults, source callbacks,
and component ordering, inspect the class:

```python
import inspect
from physai.core.pde_residual import PDE_REGISTRY

print(inspect.getdoc(PDE_REGISTRY["navier_stokes"]))
print(inspect.signature(PDE_REGISTRY["navier_stokes"]))
```

Residuals take plain numbers. [`physai.units`](tools.md#units-and-dimensions)
provides unit conversion and dimensional checks when you call it.
The [equation table](equations.md) states the unit convention for each
residual; in most cases the caller must choose consistent units.