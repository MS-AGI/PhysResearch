# Integral equations and operator learning

## Integro-differential equations

`physresearch.integro` covers Volterra and Fredholm problems in two ways.

**Classical solvers** need only NumPy and SciPy:

```python
from physresearch.integro import solve_volterra_ide, solve_fredholm

# u'(t) = -int_0^t u(s) ds, u(0) = 1   (exact: cos t)
sol = solve_volterra_ide(lambda t, u, integral: -integral, lambda t, s, u: u,
                         (0.0, 3.0), 1.0, n_steps=200)
sol["t"], sol["u"]

# u(x) = x + int_0^1 x y u(y) dy        (exact: 1.5 x)
sol = solve_fredholm(lambda x, y, u: x * y * u, lambda x: x, 0.0, 1.0)
sol["x"], sol["u"]
```

**Neural residuals** plug into a PINN. `IntegroDifferentialResidual` takes the
kernel `K(z, s, u)`, the problem kind, the coefficient `lam` of the integral and
the number of quadrature points `n_quad`. Add the initial or boundary loss
yourself, as in
[`examples/volterra_integro_differential.py`](https://github.com/MS-AGI/PhysResearch/blob/main/examples/volterra_integro_differential.py).

## DeepONet

A DeepONet learns a map between functions. `build_deeponet(backend, n_sensors, coord_dim)`
returns a model whose `forward(u, y)` takes input functions sampled at fixed
sensors (`[B, n_sensors]`) and query coordinates (`[P, coord_dim]`), and returns
`[B, 1, P]` for a single output field.
[`examples/deeponet_antiderivative.py`](https://github.com/MS-AGI/PhysResearch/blob/main/examples/deeponet_antiderivative.py)
learns the antiderivative operator this way.

For inference and persistence:

```python
s = model.predict(u_new, y_new, batch_size=256)   # NumPy in, NumPy out
model.save_weights("operator")                    # writes operator.npz
model.load_weights("operator")                    # same architecture required
```

`GNNTrainer` can similarly resume with `trainer.load_checkpoint(path)`, which
restores weights and history (optimizer moments start fresh), and it raises
`FloatingPointError` if the loss stops being finite.

# Graph neural networks

`GNN` learns a map between node fields on a graph, such as a mesh or point cloud.
It encodes each node, passes messages along edges for `n_layers` steps, then
decodes each node (encode, process, decode).

## Build a graph

`edge_index` is an integer array `[2, E]`: row 0 holds senders, row 1 receivers.

```python
from physresearch import knn_graph, edge_features_from_coords, build_gnn
from physresearch.backends import get_backend

backend = get_backend("torch")
edges = knn_graph(coords, k=6)                        # coords: [N, d]
attr = edge_features_from_coords(coords, edges)       # [E, d+1]
model = build_gnn(backend, in_features=1, out_features=1,
                  edge_index=edges, edge_attr=attr, predict_delta=True)
```

Each node input has shape `[N, F]`, or `[B, N, F]` for a batch on one graph.

| Option | Meaning |
| --- | --- |
| `hidden`, `n_layers`, `mlp_layers` | latent width, message-passing steps, hidden layers per MLP |
| `activation` | `tanh`, `sin`, `sigmoid` or `relu` |
| `aggregation` | `sum` or `mean` of incoming messages |
| `predict_delta` | output the input plus a learned change |

Information travels one edge per message-passing step, so choose `n_layers`
with the interaction range in mind.

## Train

Use `(x, y)` pairs of shape `[S, N, F]`, or trajectories `[n_traj, T, N, F]`.

```python
from physresearch import GNNTrainer

trainer = GNNTrainer(model, trajectories=traj, rollout_steps=3, batch_size=16)
trainer.train(epochs=100, save_path="checkpoints/gnn")
prediction = trainer.rollout(traj[0, 0], n_steps=50)  # [51, N, F]
```

For physics-informed training, pass `residual_fn(pred, inputs)` and
`physics_weight`. `graph_laplacian(backend, u, edges)` returns
`(L u)_i = sum over incoming j of (u_j - u_i)` for `u` of shape `[N, F]`.
It is unweighted, so scale it for your mesh spacing.

`node_mask` restricts the data loss to selected nodes. It does not impose
boundary conditions on the output.