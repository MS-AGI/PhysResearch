# Boundary conditions and geometry

PhysResearch describes a domain Ω with a **signed-distance function** (SDF): a
function that is negative inside, positive outside and zero on ∂Ω. You build
complicated domains by combining simple shapes (constructive solid geometry),
then attach boundary conditions to *regions* of ∂Ω.

## Building a domain

```python
from physresearch.geometry import box, ball, difference, union, translate

plate   = box([(0.0, 2.0), (0.0, 1.0)])             # [x_min, x_max], [y_min, y_max]
hole    = ball(center=[1.0, 0.5], radius=0.2)
domain  = difference(plate, hole)                   # a plate with a circular hole
```

| Need | Use |
| --- | --- |
| Rectangle / cuboid | `box(bounds)` |
| Disc / sphere | `ball(center, radius)` |
| Cylinder, ellipsoid, torus, capsule, cone, frustum | `cylinder`, `ellipsoid`, `torus`, `capsule`, `cone`, `frustum` |
| 2-D polygon | `polygon(vertices)` |
| Combine | `union`, `intersection`, `difference`, `invert` |
| Rounded joins | `smooth_union`, `smooth_difference`, `smooth_intersection` (blend width `k`) |
| Move / scale / rotate | `translate`, `scale`, `rotate2d`, `rotate3d` |
| Revolve or extrude a 2-D profile | `revolve`, `extrude` |
| Your own SDF | `custom_geometry(...)` |
| Imported CAD mesh | `geometry_from_file("part.stl")` (`.stl .obj .ply .off`) |

A `Geometry` can sample its own interior and boundary:
`geometry.sample_boundary(n)` returns points on ∂Ω.

## Boundary conditions

Four kinds are supported, written in the usual notation (n is the outward
normal):

| `kind` | Condition | `value` means |
| --- | --- | --- |
| `"dirichlet"` | u = g | the prescribed field g(x) |
| `"neumann"` | ∂u/∂n = g | the prescribed normal derivative |
| `"robin"` | a·u + b·∂u/∂n = g | g; set `coeff_a`, `coeff_b` |
| `"periodic"` | u(x) = u(pair_map(x)) | not used; give `pair_region` and `pair_map` |

Attach them with a `BoundaryConditionSet`. Each condition has a **region**: a
predicate returning `True` for the boundary points it governs.

```python
import numpy as np
from physresearch.geometry import BoundaryConditionSet, box, face_region, everywhere

geo = box([(0.0, 1.0), (0.0, 1.0)])
bcs = BoundaryConditionSet(geo)

# u = 0 on the left wall
bcs.add("dirichlet", value=lambda x: np.zeros((len(x), 1)),
        region=face_region(axis=0, side="min"), name="left_wall")

# insulated (du/dn = 0) on the right wall
bcs.add("neumann", value=lambda x: np.zeros((len(x), 1)),
        region=face_region(axis=0, side="max"), name="right_wall")

# everything else (top and bottom): u = 1. Keep catch-alls LAST.
bcs.add("dirichlet", value=lambda x: np.ones((len(x), 1)),
        region=everywhere, name="top_bottom")
```

Pass the set to the trainer with `Trainer(..., boundary_conditions=bcs)`.
Each condition then appears under its own `name` in the training log
(`left_wall=…`, `right_wall=…`), which makes it easy to see which constraint is
the hard one.

### Rules worth knowing

* **First match wins.** A boundary point is assigned to the first condition
  whose region contains it. Put corners and small patches before broad
  catch-alls such as `everywhere`.
* **`face_region` is relative to the points it is given.** It selects points
  at the minimum or maximum coordinate of the batch it receives, so use it on
  boundary samples (as the trainer does), not on interior points.
* **Periodic conditions** need both the region and its partner. For a period
  `L` in x:

  ```python
  bcs.add("periodic",
          region=face_region(axis=0, side="min"),
          pair_region=face_region(axis=0, side="max"),
          pair_map=lambda x: x + np.array([L]),    # shift in the periodic axis only
          name="periodic_x")
  ```

  For a problem with more than one coordinate the shift vector has one entry
  per spatial axis. See [Tutorial 2](tutorial2.md) for a
  working 1-D example and
  [`maxwell_animation.py`](https://github.com/MS-AGI/PhysResearch/blob/main/examples/maxwell_animation.py) for another.
* **Vector fields.** For an equation with several fields, `value` should
  return one column per field (shape `(len(x), n_fields)`).
* **Initial conditions** are not boundary conditions. Pass them to the
  trainer as `ic_points` (rows `[x, 0]`) and `ic_values`.

## Hard versus soft constraints

By default boundary data is enforced **softly**: it is one more term in the
loss. This is simple and general, but it is satisfied only approximately.
Where a Dirichlet condition matters to many digits, the PINN model supports
**hard constraints** (building the boundary value into the ansatz so it holds
exactly); see `physresearch.models.pinn` and the [Deep Ritz example](https://github.com/MS-AGI/PhysResearch/blob/main/examples/deep_ritz_poisson.py) for the pattern.