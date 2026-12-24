"""
physresearch/models/gnn.py

Message-passing graph neural network (encode - process - decode) for all backends.

    model = build_gnn(backend, in_features=3, out_features=1, edge_index=edges)
    y = model.model_fn(x)            # x: [N, F] or [B, N, F]

``edge_index`` is an integer array ``[2, E]``: row 0 senders, row 1 receivers.
"""
from __future__ import annotations

import contextlib
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

import numpy as np

from physresearch.backends.base import AbstractBackend, Tensor
from physresearch.models.sympnet import _TFVarHolder, _assign_param, _make_param, _no_grad, _probe_np_dtype

_ACTIVATIONS: Dict[str, Callable[[AbstractBackend, Tensor], Tensor]] = {
    "tanh":    lambda b, x: b.tanh(x),
    "sin":     lambda b, x: b.sin(x),
    "sigmoid": lambda b, x: 1.0 / (1.0 + b.exp(-x)),
    "relu":    lambda b, x: 0.5 * (x + b.abs(x)),
}


# ---------------------------------------------------------------------------
# Graph primitives
# ---------------------------------------------------------------------------

def _check_edges(edge_index: Any, n_nodes: Optional[int] = None) -> np.ndarray:
    e = np.asarray(edge_index)
    if e.ndim != 2 or e.shape[0] != 2 or e.shape[1] == 0 or not np.issubdtype(e.dtype, np.integer):
        raise ValueError("edge_index must be a non-empty integer array of shape [2, E].")
    if e.min() < 0 or (n_nodes is not None and e.max() >= n_nodes):
        raise ValueError("edge_index refers to nodes outside the graph.")
    return e.astype(np.int64)


def _gather(backend: AbstractBackend, x: Tensor, idx: np.ndarray) -> Tensor:
    """``x[idx]`` along axis 0."""
    name = backend.name
    if name == "torch":
        import torch
        return x.index_select(0, torch.as_tensor(idx, dtype=torch.long, device=x.device))
    if name == "jax":
        return x[idx]
    if name == "tensorflow":
        import tensorflow as tf
        return tf.gather(x, idx)
    if name == "paddle":
        import paddle
        return paddle.gather(x, paddle.to_tensor(idx), axis=0)
    S = np.zeros((idx.size, int(x.shape[0])))
    S[np.arange(idx.size), idx] = 1.0
    return backend.matmul(backend.tensor(S.astype(_probe_np_dtype(backend))), x)


def _scatter_sum(backend: AbstractBackend, m: Tensor, idx: np.ndarray, n: int) -> Tensor:
    """Sum the rows of ``m`` ([E, F]) into ``n`` buckets given by ``idx``."""
    name = backend.name
    if name == "torch":
        import torch
        out = torch.zeros((n, m.shape[1]), dtype=m.dtype, device=m.device)
        return out.index_add(0, torch.as_tensor(idx, dtype=torch.long, device=m.device), m)
    if name == "jax":
        import jax
        return jax.ops.segment_sum(m, idx, num_segments=n)
    if name == "tensorflow":
        import tensorflow as tf
        return tf.math.unsorted_segment_sum(m, idx, n)
    if name == "paddle":
        import paddle
        out = paddle.zeros([n, int(m.shape[1])], dtype=m.dtype)
        return paddle.scatter_nd_add(out, paddle.to_tensor(idx[:, None]), m)
    R = np.zeros((n, idx.size))
    R[idx, np.arange(idx.size)] = 1.0
    return backend.matmul(backend.tensor(R.astype(_probe_np_dtype(backend))), m)


def knn_graph(coords: Any, k: int = 6) -> np.ndarray:
    """``edge_index [2, N*k]`` connecting each node to its ``k`` nearest neighbours."""
    x = np.asarray(coords, dtype=float)
    x = x[:, None] if x.ndim == 1 else x
    n = x.shape[0]
    if not isinstance(k, (int, np.integer)) or isinstance(k, bool) or not 0 < k < n:
        raise ValueError("knn_graph needs an integer 0 < k < number of nodes.")
    if not np.all(np.isfinite(x)):
        raise ValueError("knn_graph: coords must be finite.")
    d = ((x[:, None, :] - x[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(d, np.inf)
    senders = np.argsort(d, axis=1, kind="stable")[:, :k].reshape(-1)
    return np.stack([senders, np.repeat(np.arange(n), k)]).astype(np.int64)


def edge_features_from_coords(coords: Any, edge_index: Any) -> np.ndarray:
    """``[E, d+1]``: relative displacement (sender - receiver) and its length."""
    x = np.asarray(coords, dtype=float)
    x = x[:, None] if x.ndim == 1 else x
    s, r = _check_edges(edge_index, x.shape[0])
    rel = x[s] - x[r]
    return np.concatenate([rel, np.linalg.norm(rel, axis=1, keepdims=True)], axis=1)


def graph_laplacian(backend: AbstractBackend, u: Tensor, edge_index: Any) -> Tensor:
    """``(L u)_i = sum_{j -> i} (u_j - u_i)`` for ``u [N, F]``; for physics-informed losses."""
    n = int(u.shape[0])
    s, r = _check_edges(edge_index, n)
    return _scatter_sum(backend, _gather(backend, u, s) - _gather(backend, u, r), r, n)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class GNN:
    """
    Parameters
    ----------
    backend       : AbstractBackend
    in_features   : node input width.
    out_features  : node output width.
    edge_index    : default graph ``[2, E]``; can be overridden per call.
    edge_attr     : default edge features ``[E, Fe]``.
    edge_features : Fe (inferred from ``edge_attr`` when that is given).
    hidden        : latent width.
    n_layers      : message-passing steps.
    mlp_layers    : hidden layers per MLP.
    activation    : "tanh" | "sin" | "sigmoid" | "relu".
    aggregation   : "sum" | "mean".
    predict_delta : output ``x + net(x)`` (needs in_features == out_features).
    seed          : RNG seed for initialisation.
    """

    arch = "gnn"

    def __init__(
        self, backend: AbstractBackend, in_features: int, out_features: int, edge_index: Any = None, *,
        edge_attr: Any = None, edge_features: int = 0, hidden: int = 64, n_layers: int = 4,
        mlp_layers: int = 1, activation: str = "tanh", aggregation: str = "sum",
        predict_delta: bool = False, seed: Optional[int] = None,
    ) -> None:
        for name, value in (("in_features", in_features), ("out_features", out_features),
                            ("hidden", hidden), ("n_layers", n_layers), ("mlp_layers", mlp_layers)):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"GNN: {name} must be a positive integer.")
        if activation not in _ACTIVATIONS:
            raise ValueError(f"GNN: unknown activation {activation!r}; choose from {list(_ACTIVATIONS)}.")
        if aggregation not in ("sum", "mean"):
            raise ValueError("GNN: aggregation must be 'sum' or 'mean'.")
        if predict_delta and in_features != out_features:
            raise ValueError("GNN: predict_delta requires in_features == out_features.")

        self.backend = backend
        self.in_features, self.out_features = in_features, out_features
        self.hidden, self.n_layers, self.mlp_layers = hidden, n_layers, mlp_layers
        self.activation, self.aggregation, self.predict_delta = activation, aggregation, bool(predict_delta)
        self.edge_index = None if edge_index is None else _check_edges(edge_index)
        self._np_dtype = _probe_np_dtype(backend)
        self.edge_attr = None
        if edge_attr is not None:
            ea = np.asarray(edge_attr, dtype=self._np_dtype)
            if ea.ndim != 2 or (self.edge_index is not None and ea.shape[0] != self.edge_index.shape[1]):
                raise ValueError("GNN: edge_attr must have shape [E, Fe].")
            edge_features = int(ea.shape[1])
            self.edge_attr = ea
        self.edge_features = int(edge_features)

        self._rng = np.random.default_rng(seed)
        self._params: Dict[str, Any] = {}
        self._shapes: Dict[str, tuple] = {}
        H, L = hidden, [hidden] * mlp_layers
        self._depth: Dict[str, int] = {}
        self._build_mlp("node_enc", [in_features, *L, H])
        if self.edge_features:
            self._build_mlp("edge_enc", [self.edge_features, *L, H])
        for k in range(n_layers):
            self._build_mlp(f"msg{k}", [(3 if self.edge_features else 2) * H, *L, H])
            self._build_mlp(f"upd{k}", [2 * H, *L, H])
        self._build_mlp("dec", [H, *L, out_features])

    def _build_mlp(self, name: str, sizes: Sequence[int]) -> None:
        self._depth[name] = len(sizes) - 1
        for i, (n_in, n_out) in enumerate(zip(sizes[:-1], sizes[1:])):
            lim = np.sqrt(6.0 / (n_in + n_out))
            for key, arr in ((f"{name}.{i}.W", self._rng.uniform(-lim, lim, (n_in, n_out))),
                             (f"{name}.{i}.b", np.zeros(n_out))):
                arr = arr.astype(self._np_dtype)
                self._shapes[key] = arr.shape
                self._params[key] = _make_param(self.backend, arr)

    def _mlp(self, name: str, h: Tensor, P: Dict[str, Any]) -> Tensor:
        b, act = self.backend, _ACTIVATIONS[self.activation]
        for i in range(self._depth[name]):
            h = b.matmul(h, P[f"{name}.{i}.W"]) + P[f"{name}.{i}.b"]
            if i < self._depth[name] - 1:
                h = act(b, h)
        return h

    def forward(self, x: Tensor, params: Optional[Dict[str, Any]] = None, *,
                edge_index: Any = None, edge_attr: Any = None) -> Tensor:
        b = self.backend
        P = self._params if params is None else params
        shape = tuple(int(v) for v in x.shape)
        if len(shape) not in (2, 3) or shape[-1] != self.in_features:
            raise ValueError(f"GNN expects [N, {self.in_features}] or [B, N, {self.in_features}]; got {shape}.")
        B, N = (1, shape[0]) if len(shape) == 2 else (shape[0], shape[1])
        edges = self.edge_index if edge_index is None else edge_index
        if edges is None:
            raise ValueError("GNN: no edge_index given at construction or call time.")
        s, r = _check_edges(edges, N)
        E = s.size

        e = None
        if self.edge_features:
            ea = self.edge_attr if edge_attr is None else edge_attr
            if ea is None:
                raise ValueError("GNN: this model needs edge_attr.")
            if isinstance(ea, (np.ndarray, list, tuple)):
                ea = b.tensor(np.asarray(ea, dtype=self._np_dtype))
            ea_shape = tuple(int(v) for v in ea.shape)
            if ea_shape == (E, self.edge_features):
                e = self._mlp("edge_enc", ea, P)
                if B > 1:
                    e = b.concatenate([e] * B, axis=0)
            elif B > 1 and ea_shape == (B, E, self.edge_features):
                e = self._mlp("edge_enc", b.reshape(ea, (B * E, self.edge_features)), P)
            elif B > 1 and ea_shape == (B * E, self.edge_features):
                e = self._mlp("edge_enc", ea, P)
            else:
                raise ValueError(
                    f"GNN: edge_attr must have shape [{E}, {self.edge_features}]"
                    + (f", [{B}, {E}, {self.edge_features}], or [{B * E}, {self.edge_features}]" if B > 1 else "")
                    + f"; got {ea_shape}."
                )

        if B > 1:   # batch = disjoint union of B copies of the graph
            offset = np.repeat(np.arange(B) * N, E)
            s, r = np.tile(s, B) + offset, np.tile(r, B) + offset
        flat = b.reshape(x, (B * N, self.in_features))
        h = self._mlp("node_enc", flat, P)
        scale = None
        if self.aggregation == "mean":
            deg = np.maximum(np.bincount(r, minlength=B * N), 1)[:, None]
            scale = b.tensor((1.0 / deg).astype(self._np_dtype))

        for k in range(self.n_layers):
            parts = [_gather(b, h, r), _gather(b, h, s)]
            if e is not None:
                parts.append(e)
            m = self._mlp(f"msg{k}", b.concatenate(parts, axis=-1), P)
            if e is not None:
                e = e + m
            agg = _scatter_sum(b, m, r, B * N)
            if scale is not None:
                agg = agg * scale
            h = h + self._mlp(f"upd{k}", b.concatenate([h, agg], axis=-1), P)

        out = self._mlp("dec", h, P)
        if self.predict_delta:
            out = flat + out
        return b.reshape(out, shape[:-1] + (self.out_features,))

    __call__ = forward

    @property
    def model_fn(self) -> Callable[[Tensor], Tensor]:
        return self.forward

    def rollout(self, x0: Tensor, n_steps: int, *, grad: bool = False,
                edge_index: Any = None, edge_attr: Any = None) -> Tensor:
        """Autoregressive rollout ``[n_steps + 1, ...]`` (needs in_features == out_features)."""
        if self.in_features != self.out_features:
            raise ValueError("rollout requires in_features == out_features.")
        if not isinstance(n_steps, (int, np.integer)) or isinstance(n_steps, bool) or n_steps < 0:
            raise ValueError("rollout: n_steps must be a non-negative integer.")
        ctx = contextlib.nullcontext() if grad else _no_grad(self.backend)
        with ctx:
            x, traj = x0, [x0]
            for _ in range(n_steps):
                x = self.forward(x, edge_index=edge_index, edge_attr=edge_attr)
                traj.append(x)
            return self.backend.stack(traj, axis=0)

    def to_tensor(self, x: Any) -> Tensor:
        if isinstance(x, (np.ndarray, list, tuple)):
            return self.backend.tensor(np.asarray(x, dtype=self._np_dtype))
        return x

    def parameters(self) -> List[Any]:
        return list(self._params.values())

    def named_parameters(self) -> Dict[str, Any]:
        return dict(self._params)

    def zero_grad(self) -> None:
        if self.backend.name == "torch":
            for p in self._params.values():
                p.grad = None

    @property
    def n_params(self) -> int:
        return int(sum(int(np.prod(s)) for s in self._shapes.values()))

    def init_jax_params(self, dummy_input: Any = None) -> Dict[str, Any]:
        if self.backend.name != "jax":
            raise RuntimeError("init_jax_params() is only valid for the JAX backend.")
        return self._params

    def set_jax_params(self, params: Dict[str, Any]) -> None:
        if self.backend.name != "jax":
            raise RuntimeError("set_jax_params() is only valid for the JAX backend.")
        missing = set(self._params) - set(params)
        if missing:
            raise KeyError(f"set_jax_params: missing parameters {sorted(missing)}.")
        self._params = dict(params)

    def save(self, path: str) -> None:
        np.savez(path, **{k: np.asarray(self.backend.to_numpy(v)) for k, v in self._params.items()})

    def load(self, path: str) -> None:
        if not str(path).endswith(".npz") and not Path(path).exists():
            path = f"{path}.npz"
        with np.load(path) as data:
            prefix = "param::" if any(k.startswith("param::") for k in data.files) else ""
            missing = [k for k in self._params if prefix + k not in data.files]
            if missing:
                raise KeyError(f"load: checkpoint is missing parameters {sorted(missing)}.")
            arrays = {k: np.asarray(data[prefix + k]).astype(self._np_dtype) for k in self._params}
        # validate everything before assigning, so a bad file leaves the model untouched
        for k, arr in arrays.items():
            if arr.shape != self._shapes[k]:
                raise ValueError(f"load: shape mismatch for {k!r}: {arr.shape} vs {self._shapes[k]}.")
        for k, arr in arrays.items():
            self._params[k] = _assign_param(self.backend, self._params[k], arr)

    def __repr__(self) -> str:
        return (f"GNN(backend={self.backend.name}, in={self.in_features}, out={self.out_features}, "
                f"hidden={self.hidden}, n_layers={self.n_layers}, n_params={self.n_params:,})")


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class GNNTrainer:
    """
    Supervised and/or physics-informed training of a :class:`GNN`.

    Data is either ``x`` ``[S, N, F]`` with ``y`` ``[S, N, F_out]``, or ``trajectories``
    ``[n_traj, T, N, F]`` unrolled ``rollout_steps`` steps in the loss.
    ``residual_fn(pred, inputs)`` returns a residual tensor, weighted by ``physics_weight``;
    ``y`` may be omitted for pure physics training. ``node_mask`` ``[N]`` restricts the data loss.
    """

    def __init__(
        self, model: GNN, x: Any = None, y: Any = None, *, trajectories: Any = None, rollout_steps: int = 1,
        residual_fn: Optional[Callable] = None, physics_weight: float = 1.0, node_mask: Any = None,
        optimizer: str = "adam", lr: float = 1e-3, batch_size: Optional[int] = None,
        val_fraction: float = 0.0, seed: int = 0, callbacks: Optional[Sequence[Any]] = None,
    ) -> None:
        if not isinstance(model, GNN):
            raise TypeError("GNNTrainer: model must be a GNN.")
        if not isinstance(rollout_steps, int) or isinstance(rollout_steps, bool) or rollout_steps < 1:
            raise ValueError("GNNTrainer: rollout_steps must be an integer >= 1.")
        if batch_size is not None and (
                not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0):
            raise ValueError("GNNTrainer: batch_size must be a positive integer or None.")
        if not np.isfinite(lr) or lr <= 0:
            raise ValueError("GNNTrainer: lr must be finite and positive.")
        if not np.isfinite(physics_weight) or physics_weight < 0:
            raise ValueError("GNNTrainer: physics_weight must be finite and >= 0.")
        if not 0.0 <= val_fraction < 1.0:
            raise ValueError("GNNTrainer: val_fraction must be in [0, 1).")
        self.model, self.backend = model, model.backend
        self.rollout_steps, self.batch_size = int(rollout_steps), batch_size
        self.residual_fn, self.physics_weight = residual_fn, float(physics_weight)
        self.callbacks = list(callbacks or [])
        self._rng = np.random.default_rng(seed)
        dt, K = model._np_dtype, self.rollout_steps

        traj_ids = None
        if trajectories is not None:
            if x is not None or y is not None:
                raise ValueError("GNNTrainer: pass either trajectories or (x, y), not both.")
            tr = np.asarray(trajectories, dtype=dt)
            if (model.in_features != model.out_features or tr.ndim != 4 or tr.shape[0] == 0
                    or tr.shape[1] < K + 1 or tr.shape[-1] != model.in_features):
                raise ValueError("trajectories must be [n_traj, T >= rollout_steps+1, N, F] with F_in == F_out.")
            if not np.all(np.isfinite(tr)):
                raise ValueError("GNNTrainer: trajectories must be finite.")
            starts = range(tr.shape[1] - K)
            x = np.concatenate([tr[:, t] for t in starts])
            tgt = np.concatenate([tr[:, t + 1:t + K + 1] for t in starts])
            traj_ids = np.tile(np.arange(tr.shape[0]), len(starts))
        else:
            if x is None:
                raise ValueError("GNNTrainer: provide x (and y) or trajectories.")
            if K != 1:
                raise ValueError("GNNTrainer: rollout_steps > 1 requires trajectories=.")
            if y is None and residual_fn is None:
                raise ValueError("GNNTrainer: need y targets or a residual_fn.")
            x = np.asarray(x, dtype=dt)
            x = x[None] if x.ndim == 2 else x
            if x.ndim != 3 or x.shape[0] == 0 or x.shape[-1] != model.in_features:
                raise ValueError(f"GNNTrainer: x must have shape [S, N, {model.in_features}]; got {x.shape}.")
            if not np.all(np.isfinite(x)):
                raise ValueError("GNNTrainer: x must be finite.")
            tgt = None
            if y is not None:
                tgt = np.asarray(y, dtype=dt)
                tgt = tgt[None] if tgt.ndim == 2 else tgt
                if tgt.shape != x.shape[:2] + (model.out_features,):
                    raise ValueError(
                        f"GNNTrainer: y must have shape {x.shape[:2] + (model.out_features,)}; got {tgt.shape}.")
                if not np.all(np.isfinite(tgt)):
                    raise ValueError("GNNTrainer: y must be finite.")
                tgt = tgt[:, None]                                   # [S, 1, N, F_out]

        self._mask = None
        if node_mask is not None:
            mask = np.asarray(node_mask, dtype=dt).reshape(-1)
            if mask.size != x.shape[1] or mask.sum() == 0:
                raise ValueError("GNNTrainer: node_mask must select some of the N nodes.")
            self._mask = model.to_tensor((mask * np.sqrt(mask.size / mask.sum()))[None, :, None])

        train, val = np.arange(x.shape[0]), None
        if val_fraction:
            # hold out whole trajectories so overlapping windows cannot leak
            groups = train if traj_ids is None else traj_ids
            n_groups = int(groups.max()) + 1
            n_val = int(round(val_fraction * n_groups))
            if not 0 < n_val < n_groups:
                raise ValueError("GNNTrainer: val_fraction leaves an empty train or validation split.")
            held = np.isin(groups, self._rng.permutation(n_groups)[:n_val])
            train, val = np.where(~held)[0], np.where(held)[0]
        self._x, self._y = x[train], None if tgt is None else tgt[train]
        self._vx = None if val is None else x[val]
        self._vy = None if val is None or tgt is None else tgt[val]

        b = self.backend
        self._lr = lr
        self._tf_holder = _TFVarHolder(model.parameters()) if b.name == "tensorflow" else None
        if b.name == "jax":
            self._optimizer, self._opt_state = b.build_optimizer(None, optimizer, lr), None
        else:
            self._optimizer = b.build_optimizer(model.parameters(), optimizer, lr)
        from physresearch.trainer import TrainingHistory
        self.history = TrainingHistory()
        self._step_count = 0
        self._stop_flag = False

    def _loss(self, params: Dict[str, Any], x: Tensor, tgt: Optional[Tensor]) -> Tensor:
        b, m = self.backend, self.model
        z, total = x, 0.0
        for k in range(self.rollout_steps):
            inp, z = z, m.forward(z, params)
            if tgt is not None:
                err = z - tgt[:, k]
                if self._mask is not None:
                    err = err * self._mask
                total = total + b.mean(b.square(err))
            if self.residual_fn is not None:
                total = total + self.physics_weight * b.mean(b.square(self.residual_fn(z, inp)))
        return total / float(self.rollout_steps)

    def _scalar(self, t: Any) -> float:
        return float(np.asarray(self.backend.to_numpy(t)).reshape(-1)[0])
    
    def _loss_signature(self) -> tuple:
        return (
            self.rollout_steps,
            self.residual_fn,
            self.physics_weight,
            id(self._mask) if self._mask is not None else None,
        )

    def _train_batch(self, x: Tensor, tgt: Optional[Tensor]) -> float:
        b, m = self.backend, self.model
        if b.name == "jax":
            import jax
            import optax
            sig = self._loss_signature()
            if self._opt_state is None:
                self._opt_state = self._optimizer.init(m._params)
            if getattr(self, "_vg", None) is None or getattr(self, "_vg_sig", None) != sig:
                self._vg = jax.jit(jax.value_and_grad(self._loss))
                self._vg_sig = sig
            loss, grads = self._vg(m._params, x, tgt)
            updates, self._opt_state = self._optimizer.update(grads, self._opt_state, m._params)
            m.set_jax_params(optax.apply_updates(m._params, updates))
            return float(loss)
        if b.name == "tensorflow":
            import tensorflow as tf
            with tf.GradientTape() as tape:
                loss = self._loss(m._params, x, tgt)
            b.optimizer_step(self._optimizer, loss, model=self._tf_holder, tape=tape)
            return self._scalar(loss)
        loss = self._loss(m._params, x, tgt)
        b.optimizer_step(self._optimizer, loss)
        return self._scalar(loss)

    def evaluate(self, x: Any = None, y: Any = None) -> float:
        """Loss on the validation split, or on explicit ``x`` / ``y``."""
        m = self.model
        if x is None:
            if self._vx is None:
                raise ValueError("evaluate: no validation split; pass x/y explicitly.")
            x, y = self._vx, self._vy
        else:
            x = np.asarray(x, dtype=m._np_dtype)
            x = x[None] if x.ndim == 2 else x
            if y is not None:
                y = np.asarray(y, dtype=m._np_dtype)
                y = y[None] if y.ndim == 2 else y
                y = y[:, None] if y.ndim == 3 else y
        if y is None and self.residual_fn is None:
            raise ValueError("evaluate: need y targets or a residual_fn.")
        with _no_grad(self.backend):
            return self._scalar(self._loss(m._params, m.to_tensor(x), None if y is None else m.to_tensor(y)))

    def train(self, epochs: int, *, log_every: int = 0, callback: Optional[Callable] = None,
              save_path: Optional[Union[str, Path]] = None) -> Any:
        if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs < 1:
            raise ValueError("train: epochs must be an integer >= 1.")
        if not isinstance(log_every, int) or isinstance(log_every, bool) or log_every < 0:
            raise ValueError("train: log_every must be a non-negative integer.")
        m, N = self.model, self._x.shape[0]
        bs = self.batch_size or N
        self._stop_flag = False
        t0 = time.perf_counter()
        for cb in self.callbacks:
            cb.on_train_begin(self)
        try:
            for epoch in range(1, epochs + 1):
                if self._stop_flag:
                    break
                order = self._rng.permutation(N) if self.batch_size else np.arange(N)
                losses = []
                for s in range(0, N, bs):
                    idx = order[s:s + bs]
                    tgt = None if self._y is None else m.to_tensor(self._y[idx])
                    losses.append(self._train_batch(m.to_tensor(self._x[idx]), tgt))
                loss = float(np.mean(losses))
                if not np.isfinite(loss):
                    raise FloatingPointError(
                        f"GNNTrainer: non-finite loss at epoch {self._step_count + 1}; "
                        "lower lr or rescale the data.")
                val = self.evaluate() if self._vx is not None else None
                step = self._step_count
                self.history.record(step, loss, {"gnn": loss}, self._lr, time.perf_counter() - t0, val=val)
                self._step_count += 1
                if log_every and (epoch % log_every == 0 or epoch == 1):
                    print(f"[GNN] epoch {step + 1:>6d}  loss {loss:.3e}"
                          + ("" if val is None else f"  val {val:.3e}"))
                for cb in self.callbacks:
                    cb.on_epoch_end(self, step, loss, {"gnn": loss})
                if callback is not None and callback(step + 1, self.history.as_dict()):
                    self._stop_flag = True
        finally:
            for cb in self.callbacks:
                cb.on_train_end(self)
        if save_path is not None:
            from physresearch.trainer import _checkpoint_base_path
            self.save_checkpoint(_checkpoint_base_path(save_path))
        return self.history

    def predict(self, x: Any) -> np.ndarray:
        with _no_grad(self.backend):
            return np.asarray(self.backend.to_numpy(self.model.forward(self.model.to_tensor(x))))

    def rollout(self, x0: Any, n_steps: int, *, edge_index: Any = None, edge_attr: Any = None) -> np.ndarray:
        return np.asarray(
            self.backend.to_numpy(
                self.model.rollout(
                    self.model.to_tensor(x0),
                    n_steps,
                    edge_index=edge_index,
                    edge_attr=edge_attr,
                )
            )
        )

    def save_checkpoint(self, path: str) -> None:
        arrays = {f"param::{k}": np.asarray(self.backend.to_numpy(v))
                  for k, v in self.model.named_parameters().items()}
        arrays["step"] = np.asarray(self._step_count, dtype=np.int64)
        for key in ("steps", "total_loss", "lr", "wall_time"):
            arrays[f"history::{key}"] = np.asarray(getattr(self.history, key))
        for name, values in self.history.terms.items():
            arrays[f"history::term::{name}"] = np.asarray(values)
        if self.history.val_loss:
            arrays["history::val_loss"] = np.asarray(self.history.val_loss)
        np.savez(path, **arrays)

    def load_checkpoint(self, path: str) -> None:
        """Restore weights, step count and history from :meth:`save_checkpoint`.

        Optimizer state (such as Adam moments) is not stored, so it starts fresh.
        """
        if not str(path).endswith(".npz") and not Path(path).exists():
            path = f"{path}.npz"
        self.model.load(path)
        with np.load(path) as data:
            self._step_count = int(data["step"])
            for key in ("steps", "total_loss", "lr", "wall_time"):
                setattr(self.history, key, data[f"history::{key}"].tolist())
            prefix = "history::term::"
            for name in data.files:
                if name.startswith(prefix):
                    self.history.terms[name[len(prefix):]] = data[name].tolist()
            if "history::val_loss" in data.files:
                self.history.val_loss = data["history::val_loss"].tolist()


def build_gnn(backend: AbstractBackend, in_features: int, out_features: int, edge_index: Any = None,
              **kwargs: Any) -> GNN:
    """Convenience factory, mirroring ``build_pinn`` / ``build_fno`` (kwargs: see :class:`GNN`)."""
    return GNN(backend, in_features, out_features, edge_index, **kwargs)


__all__ = ["GNN", "GNNTrainer", "build_gnn", "knn_graph", "edge_features_from_coords", "graph_laplacian"]