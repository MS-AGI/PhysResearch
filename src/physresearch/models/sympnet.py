"""
physresearch/models/sympnet.py

Symplectic Neural Networks (SympNets) -- backend-agnostic implementation.

A SympNet is a neural network that is *exactly* symplectic by construction:
for a phase-space state z = (q, p) in R^{2d} the learned map
Phi_theta : z_n -> z_{n+1} (one fixed time step of a Hamiltonian flow)
satisfies

        J^T Omega J = Omega,      Omega = [[0, I], [-I, 0]],      J = dPhi/dz

for *every* value of the weights, not only after training. This preserves
phase-space volume, but does not by itself guarantee exact or bounded
energy error; energy behavior depends on the learned map and training data.

Architectures (Jin, Zhang, Zhu, Karniadakis 2020, "SympNets: Intrinsic
structure-preserving symplectic networks for identifying Hamiltonian
systems"):

    "G"   G-SympNet   -- alternating *gradient modules*
              p <- p + K^T diag(a) sigma(K q + b)        (parity 0)
              q <- q + K^T diag(a) sigma(K p + b)        (parity 1)
          Each update is p <- p + grad V(q) (resp. q <- q + grad T(p)) for
          the scalar potential V(q) = sum_i a_i Sigma(K q + b)_i with
          Sigma' = sigma, so it is symplectic for any sigma.

    "LA"  LA-SympNet  -- alternating *linear* and *activation* modules
              linear:      p <- p + S q   /   q <- q + S p,   S = A + A^T
              activation:  p <- p + a * sigma(q)  /  q <- q + a * sigma(p)
          followed by one global bias (a translation, also symplectic).
          The module order and shear parity alternate across blocks so
          consecutive modules update opposite halves of phase space.

Every module is a shear, hence trivially invertible: ``inverse(z)`` runs the
modules in reverse order with negated updates. This is the exact algebraic
inverse of the learned map; it is not, in general, the physical time-reversal
operation (which also changes the sign of momenta).

Design notes
------------
* Parameters live in one flat ``dict[str, param]`` (``named_parameters()``).
  ``forward(z, params=None)`` accepts an explicit dict so JAX can
  differentiate w.r.t. the pytree; the other backends just use the
  internally stored parameters.
* State layout is ``z = [q_1..q_d, p_1..p_d]`` along the last axis.
* SympNets are *supervised flow-map learners* (trajectory data), not
  collocation/residual solvers, so they ship with their own light-weight
  ``SympNetTrainer`` -- the same pattern as ``USENOPINNTrainer``.
"""
from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from physresearch.backends.base import AbstractBackend, Tensor

# ---------------------------------------------------------------------------
# Activations (built only from backend primitives)
# ---------------------------------------------------------------------------

_ACTIVATIONS: Dict[str, Callable[[AbstractBackend, Tensor], Tensor]] = {
    "tanh":    lambda b, x: b.tanh(x),
    "sin":     lambda b, x: b.sin(x),
    "sigmoid": lambda b, x: 1.0 / (1.0 + b.exp(-x)),
}

_KINDS = ("G", "LA")


# ---------------------------------------------------------------------------
# Small per-backend helpers
# ---------------------------------------------------------------------------

def _probe_np_dtype(backend: AbstractBackend) -> np.dtype:
    """numpy dtype that matches the backend's current default float dtype."""
    return np.asarray(backend.to_numpy(backend.tensor(np.zeros(1)))).dtype


def _make_param(backend: AbstractBackend, arr: np.ndarray) -> Any:
    """Create a trainable parameter of the right native type for ``backend``."""
    name = backend.name
    if name == "torch":
        import torch
        return torch.nn.Parameter(backend.tensor(arr).detach().clone())
    if name == "jax":
        import jax.numpy as jnp
        return jnp.asarray(arr)
    if name == "tensorflow":
        import tensorflow as tf
        return tf.Variable(tf.constant(arr), trainable=True)
    if name == "paddle":
        import paddle
        p = paddle.create_parameter(shape=list(arr.shape), dtype=arr.dtype.name)
        p.set_value(paddle.to_tensor(arr))
        return p
    return backend.tensor(arr)


def _assign_param(backend: AbstractBackend, param: Any, arr: np.ndarray) -> Any:
    """Overwrite ``param`` with ``arr`` in place (JAX: returns a new array)."""
    name = backend.name
    if name == "torch":
        import torch
        with torch.no_grad():
            param.copy_(backend.tensor(arr))
        return param
    if name == "jax":
        import jax.numpy as jnp
        return jnp.asarray(arr)
    if name == "tensorflow":
        param.assign(arr)
        return param
    if name == "paddle":
        import paddle
        param.set_value(paddle.to_tensor(arr))
        return param
    return backend.tensor(arr)


@contextlib.contextmanager
def _no_grad(backend: AbstractBackend):
    if backend.name == "torch":
        import torch
        with torch.no_grad():
            yield
    elif backend.name == "paddle":
        import paddle
        with paddle.no_grad():
            yield
    else:
        yield


class _TFVarHolder:
    """Minimal stand-in for a Keras model: TF's ``optimizer_step`` reads
    ``model.trainable_variables``."""

    def __init__(self, variables: List[Any]) -> None:
        self._vars = variables

    @property
    def trainable_variables(self) -> List[Any]:
        return self._vars


@dataclass
class _Module:
    """One symplectic shear. ``parity`` 0 updates p from q, parity 1 q from p."""
    kind: str                       # "gradient" | "linear" | "activation"
    parity: int
    names: Dict[str, str] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# SympNet
# ---------------------------------------------------------------------------

class SympNet:
    """
    Symplectic neural network (G-SympNet or LA-SympNet).

    Parameters
    ----------
    backend      : AbstractBackend
    dim          : d, the number of (q, p) pairs. The state has size 2*d.
    kind         : "G" (gradient modules) or "LA" (linear + activation).
    n_layers     : number of modules ("G") or linear+activation blocks ("LA").
    width        : hidden width of each gradient module ("G" only).
                   Defaults to ``max(16, 4 * dim)``.
    activation   : "tanh" | "sin" | "sigmoid".
    init_scale   : std of the output-side weights; small values start the
                   map near the identity (a good prior for small time steps).
    seed         : RNG seed for reproducible initialisation.
    """

    arch = "sympnet"

    def __init__(
        self,
        backend: AbstractBackend,
        dim: int,
        *,
        kind: str = "G",
        n_layers: int = 6,
        width: Optional[int] = None,
        activation: str = "tanh",
        init_scale: float = 0.1,
        seed: Optional[int] = None,
    ) -> None:
        if not isinstance(dim, int) or isinstance(dim, bool) or dim <= 0:
            raise ValueError("SympNet: dim must be a positive integer (number of q/p pairs).")
        kind = str(kind).upper()
        if kind not in _KINDS:
            raise ValueError(f"SympNet: kind must be one of {_KINDS}, got {kind!r}.")
        if not isinstance(n_layers, int) or isinstance(n_layers, bool) or n_layers <= 0:
            raise ValueError("SympNet: n_layers must be a positive integer.")
        if activation not in _ACTIVATIONS:
            raise ValueError(
                f"SympNet: unknown activation {activation!r}; choose from {list(_ACTIVATIONS)}."
            )
        width = max(16, 4 * dim) if width is None else width
        if not isinstance(width, int) or isinstance(width, bool) or width <= 0:
            raise ValueError("SympNet: width must be a positive integer.")
        if not np.isfinite(init_scale) or init_scale <= 0:
            raise ValueError("SympNet: init_scale must be a finite positive number.")

        self.backend    = backend
        self.dim        = dim
        self.kind       = kind
        self.n_layers   = n_layers
        self.width      = width
        self.activation = activation
        self.init_scale = float(init_scale)
        self._act       = lambda x: _ACTIVATIONS[activation](backend, x)

        self._np_dtype = _probe_np_dtype(backend)
        self._rng      = np.random.default_rng(seed)
        self._modules: List[_Module] = []
        self._params: Dict[str, Any] = {}
        self._shapes: Dict[str, Tuple[int, ...]] = {}
        self._has_bias = kind == "LA"
        self._sym_basis = None
        if kind == "LA":
            tri_i, tri_j = np.triu_indices(dim)
            basis = np.zeros((len(tri_i), dim, dim), dtype=self._np_dtype)
            for k, (i, j) in enumerate(zip(tri_i, tri_j)):
                basis[k, i, j] = 1.0
                basis[k, j, i] = 1.0
            self._sym_basis = backend.tensor(basis)
        self._build()

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def _add(self, name: str, arr: np.ndarray) -> str:
        arr = np.ascontiguousarray(arr.astype(self._np_dtype))
        self._params[name] = _make_param(self.backend, arr)
        self._shapes[name] = tuple(arr.shape)
        return name

    def _build(self) -> None:
        d, w, s, rng = self.dim, self.width, self.init_scale, self._rng
        if self.kind == "G":
            for i in range(self.n_layers):
                names = {
                    "K": self._add(f"g{i}.K", rng.normal(0.0, 1.0 / np.sqrt(d), (d, w))),
                    "b": self._add(f"g{i}.b", np.zeros(w)),
                    "a": self._add(f"g{i}.a", rng.normal(0.0, s / np.sqrt(w), (w,))),
                }
                self._modules.append(_Module("gradient", i % 2, names))
        else:  # "LA"
            for i in range(self.n_layers):
                # Store only the independent upper-triangular coefficients;
                # the fixed basis expands them to a symmetric shear matrix.
                n_symmetric = d * (d + 1) // 2
                lin = {"S": self._add(
                    f"l{i}.S", rng.normal(0.0, s / np.sqrt(d), (n_symmetric,))
                )}
                act = {"a": self._add(f"l{i}.a", rng.normal(0.0, s, (d,)))}
                if i % 2 == 0:
                    self._modules.append(_Module("linear", 0, lin))
                    self._modules.append(_Module("activation", 1, act))
                else:
                    self._modules.append(_Module("activation", 0, act))
                    self._modules.append(_Module("linear", 1, lin))
            self._add("bias", np.zeros(2 * d))

    # ------------------------------------------------------------------
    # Core maths
    # ------------------------------------------------------------------

    def _term(self, m: _Module, src: Tensor, P: Dict[str, Any]) -> Tensor:
        """Gradient-like increment computed from the *unchanged* half-state."""
        b = self.backend
        if m.kind == "gradient":
            K, bias, a = P[m.names["K"]], P[m.names["b"]], P[m.names["a"]]
            h = a * self._act(b.matmul(src, K) + bias)
            return b.einsum("...w,dw->...d", h, K)
        if m.kind == "linear":
            coefficients = P[m.names["S"]]
            S = b.einsum("k,kij->ij", coefficients, self._sym_basis)
            return b.matmul(src, S)
        return P[m.names["a"]] * self._act(src)    # "activation"

    def _apply(self, m: _Module, q: Tensor, p: Tensor, P: Dict[str, Any], sign: float) -> Tuple[Tensor, Tensor]:
        if m.parity == 0:
            inc = self._term(m, q, P)
            p = p + inc if sign > 0 else p - inc
        else:
            inc = self._term(m, p, P)
            q = q + inc if sign > 0 else q - inc
        return q, p

    def _check_state(self, z: Tensor) -> None:
        if int(z.shape[-1]) != 2 * self.dim:
            raise ValueError(
                f"SympNet(dim={self.dim}) expects states with last axis {2 * self.dim} "
                f"([q, p]); got shape {tuple(z.shape)}."
            )

    def forward(self, z: Tensor, params: Optional[Dict[str, Any]] = None) -> Tensor:
        """One learned time step  z_n -> z_{n+1}.  z: [..., 2*dim]."""
        self._check_state(z)
        P = self._params if params is None else params
        d, b = self.dim, self.backend
        q, p = z[..., :d], z[..., d:]
        for m in self._modules:
            q, p = self._apply(m, q, p, P, +1.0)
        out = b.concatenate([q, p], axis=-1)
        if self._has_bias:
            out = out + P["bias"]
        return out

    __call__ = forward

    def inverse(self, z: Tensor, params: Optional[Dict[str, Any]] = None) -> Tensor:
        """Exact algebraic inverse of ``forward`` (not physical time reversal)."""
        self._check_state(z)
        P = self._params if params is None else params
        d, b = self.dim, self.backend
        if self._has_bias:
            z = z - P["bias"]
        q, p = z[..., :d], z[..., d:]
        for m in reversed(self._modules):
            q, p = self._apply(m, q, p, P, -1.0)
        return b.concatenate([q, p], axis=-1)

    @property
    def model_fn(self) -> Callable[[Tensor], Tensor]:
        """The flow map ``z -> Phi(z)`` (same accessor as PINN/FNO)."""
        return self.forward

    def rollout(self, z0: Tensor, n_steps: int, *, grad: bool = False) -> Tensor:
        """
        Iterate the map ``n_steps`` times.

        Returns a tensor ``[n_steps + 1, ..., 2*dim]`` whose first entry is
        ``z0``. Gradient tracking is off unless ``grad=True``.
        """
        if not isinstance(n_steps, int) or isinstance(n_steps, bool) or n_steps < 0:
            raise ValueError("rollout: n_steps must be a non-negative integer.")
        ctx = contextlib.nullcontext() if grad else _no_grad(self.backend)
        with ctx:
            z, traj = z0, [z0]
            for _ in range(n_steps):
                z = self.forward(z)
                traj.append(z)
            return self.backend.stack(traj, axis=0)

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def to_tensor(self, x: Any) -> Tensor:
        if isinstance(x, (np.ndarray, list, tuple)):
            return self.backend.tensor(np.asarray(x, dtype=self._np_dtype))
        return x

    def symplectic_residual(self, z0: Any, eps: float = 1e-3) -> float:
        """
        max |J^T Omega J - Omega| at one state, with J from central finite
        differences. ~0 (up to FD / float noise) for *any* weights; a
        regression check that the structure was not broken.
        """
        if not isinstance(z0, (np.ndarray, list, tuple)):
            z0 = self.backend.to_numpy(z0)  # backend tensor
        z0 = np.asarray(z0, dtype=np.float64).reshape(-1)
        n = 2 * self.dim
        if z0.size != n:
            raise ValueError(f"symplectic_residual expects a single state of size {n}.")
        pts = np.empty((2 * n, n), dtype=np.float64)
        for k in range(n):
            e = np.zeros(n); e[k] = eps
            pts[2 * k], pts[2 * k + 1] = z0 + e, z0 - e
        with _no_grad(self.backend):
            out = np.asarray(self.backend.to_numpy(self.forward(self.to_tensor(pts.astype(self._np_dtype)))),
                             dtype=np.float64)
        J = ((out[0::2] - out[1::2]) / (2.0 * eps)).T
        d = self.dim
        Om = np.zeros((n, n)); Om[:d, d:] = np.eye(d); Om[d:, :d] = -np.eye(d)
        return float(np.max(np.abs(J.T @ Om @ J - Om)))

    # ------------------------------------------------------------------
    # Parameter access (Trainer / checkpoint compatible)
    # ------------------------------------------------------------------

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
        return int(sum(int(np.prod(s)) if s else 1 for s in self._shapes.values()))

    def init_jax_params(self, dummy_input: Any = None) -> Dict[str, Any]:
        """JAX params are created eagerly; returns the pytree for symmetry with PINN/FNO."""
        if self.backend.name != "jax":
            raise RuntimeError("init_jax_params() is only valid for the JAX backend.")
        return self._params

    def set_jax_params(self, params: Dict[str, Any]) -> None:
        """Rebind the pytree read by ``forward()`` (the only way JAX training updates weights)."""
        if self.backend.name != "jax":
            raise RuntimeError("set_jax_params() is only valid for the JAX backend.")
        missing = set(self._params) - set(params)
        if missing:
            raise KeyError(f"set_jax_params: missing parameters {sorted(missing)}.")
        self._params = dict(params)

    def save(self, path: str) -> None:
        np.savez(path, **{k: np.asarray(self.backend.to_numpy(v)) for k, v in self._params.items()})

    def load(self, path: str) -> None:
        if not str(path).endswith(".npz") and not __import__("os").path.exists(path):
            path = f"{path}.npz"
        data = np.load(path)
        missing = set(self._params) - set(data.files)
        if missing:
            raise KeyError(f"load: checkpoint is missing parameters {sorted(missing)}.")
        for k in self._params:
            arr = np.asarray(data[k]).astype(self._np_dtype)
            if tuple(arr.shape) != self._shapes[k]:
                raise ValueError(f"load: shape mismatch for {k!r}: {arr.shape} vs {self._shapes[k]}.")
            self._params[k] = _assign_param(self.backend, self._params[k], arr)

    def __repr__(self) -> str:
        return (
            f"SympNet(backend={self.backend.name}, kind={self.kind}, dim={self.dim}, "
            f"n_layers={self.n_layers}, "
            f"{'width=' + str(self.width) + ', ' if self.kind == 'G' else ''}"
            f"activation={self.activation}, n_params={self.n_params:,})"
        )


# ---------------------------------------------------------------------------
# Supervised flow-map trainer
# ---------------------------------------------------------------------------

class SympNetTrainer:
    """
    Trains a :class:`SympNet` on trajectory data.

    Loss: mean squared error between the rolled-out states and the data,
    averaged over ``rollout_steps`` consecutive steps (multi-step training
    sharply improves long-horizon accuracy), plus an optional energy
    penalty ``energy_weight * mean((H(Phi(z)) - H(z))^2)`` when a
    ``hamiltonian`` callable ``H(z) -> [N]`` is supplied.

    Parameters
    ----------
    model          : SympNet
    z_in, z_out    : [N, 2d] consecutive states (one time step apart).
                     Mutually exclusive with ``trajectories``.
    trajectories   : [n_traj, T, 2d] uniformly sampled trajectories; windows
                     of length ``rollout_steps`` are cut automatically.
    rollout_steps  : K >= 1 steps unrolled in the loss.
    optimizer, lr  : forwarded to ``backend.build_optimizer``.
    batch_size     : mini-batch size (None = full batch).
    hamiltonian    : optional H(z) -> [N] backend-tensor function.
    energy_weight  : weight of the autonomous-Hamiltonian conservation penalty.
    val_fraction   : validation fraction; with trajectories, entire
                     trajectories are held out to prevent overlapping-window
                     leakage (0 = none).
    seed           : RNG seed for splitting / shuffling.
    callbacks      : optional PhysResearch callback objects.
    """

    def __init__(
        self,
        model: SympNet,
        z_in: Optional[Any] = None,
        z_out: Optional[Any] = None,
        *,
        trajectories: Optional[Any] = None,
        rollout_steps: int = 1,
        optimizer: str = "adam",
        lr: float = 1e-3,
        batch_size: Optional[int] = None,
        hamiltonian: Optional[Callable[[Tensor], Tensor]] = None,
        energy_weight: float = 0.0,
        val_fraction: float = 0.0,
        seed: int = 0,
        callbacks: Optional[Sequence[Any]] = None,
    ) -> None:
        if not isinstance(model, SympNet):
            raise TypeError("SympNetTrainer: model must be a SympNet.")
        if not isinstance(rollout_steps, int) or isinstance(rollout_steps, bool) or rollout_steps < 1:
            raise ValueError("SympNetTrainer: rollout_steps must be an integer >= 1.")
        if batch_size is not None and (not isinstance(batch_size, int) or batch_size <= 0):
            raise ValueError("SympNetTrainer: batch_size must be a positive integer or None.")
        if not (0.0 <= val_fraction < 1.0):
            raise ValueError("SympNetTrainer: val_fraction must be in [0, 1).")
        if not np.isfinite(energy_weight) or energy_weight < 0:
            raise ValueError("SympNetTrainer: energy_weight must be finite and >= 0.")
        if energy_weight > 0 and hamiltonian is None:
            raise ValueError("SympNetTrainer: energy_weight > 0 requires a hamiltonian callable.")
        if not np.isfinite(lr) or lr <= 0:
            raise ValueError("SympNetTrainer: lr must be finite and positive.")

        self.model, self.backend = model, model.backend
        self.rollout_steps = rollout_steps
        self.batch_size = batch_size
        self.hamiltonian = hamiltonian
        self.energy_weight = float(energy_weight)
        self.callbacks = list(callbacks or [])
        self._rng = np.random.default_rng(seed)
        n = 2 * model.dim

        if trajectories is not None:
            if z_in is not None or z_out is not None:
                raise ValueError("SympNetTrainer: pass either trajectories or (z_in, z_out), not both.")
            tr = np.asarray(trajectories, dtype=np.float64)
            if tr.ndim != 3 or tr.shape[-1] != n:
                raise ValueError(f"trajectories must have shape [n_traj, T, {n}]; got {tr.shape}.")
            if tr.shape[0] == 0 or not np.all(np.isfinite(tr)):
                raise ValueError("trajectories must contain finite states and at least one trajectory.")
            T, K = tr.shape[1], rollout_steps
            if T < K + 1:
                raise ValueError(f"trajectories have T={T} points; need at least rollout_steps+1={K + 1}.")

            def _windows(batch: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
                windows = np.stack(
                    [batch[:, s:s + K + 1, :] for s in range(T - K)], axis=1
                )
                return (
                    windows[:, :, 0, :].reshape(-1, n),
                    windows[:, :, 1:, :].reshape(-1, K, n),
                )

            if val_fraction:
                if tr.shape[0] < 2:
                    raise ValueError(
                        "trajectory validation needs at least two independent trajectories; "
                        "overlapping windows from one trajectory are not an independent split."
                    )
                n_val_trajectories = int(round(val_fraction * tr.shape[0]))
                if not (0 < n_val_trajectories < tr.shape[0]):
                    raise ValueError(
                        "val_fraction must leave at least one whole trajectory in both splits."
                    )
                order = self._rng.permutation(tr.shape[0])
                val_ids, train_ids = order[:n_val_trajectories], order[n_val_trajectories:]
                z0, tgt = _windows(tr[train_ids])
                vz0, vtgt = _windows(tr[val_ids])
            else:
                z0, tgt = _windows(tr)
                vz0 = vtgt = None
        else:
            if z_in is None or z_out is None:
                raise ValueError("SympNetTrainer: provide trajectories or both z_in and z_out.")
            if rollout_steps != 1:
                raise ValueError("SympNetTrainer: rollout_steps > 1 requires trajectories=.")
            z0 = np.asarray(z_in, dtype=np.float64)
            t1 = np.asarray(z_out, dtype=np.float64)
            if z0.ndim != 2 or z0.shape[1] != n or z0.shape != t1.shape:
                raise ValueError(f"z_in/z_out must both have shape [N, {n}]; got {z0.shape} and {t1.shape}.")
            if not np.all(np.isfinite(z0)) or not np.all(np.isfinite(t1)):
                raise ValueError("z_in and z_out must contain only finite values.")
            tgt = t1[:, None, :]
            vz0 = vtgt = None

        N = z0.shape[0]
        if N == 0:
            raise ValueError("SympNetTrainer: empty dataset.")
        if trajectories is None and val_fraction:
            n_val = int(round(val_fraction * N))
            if not (0 < n_val < N):
                raise ValueError("SympNetTrainer: val_fraction leaves an empty train or validation split.")
            perm = self._rng.permutation(N)
            vi, ti = perm[:n_val], perm[n_val:]
            vz0, vtgt = z0[vi], tgt[vi]
            z0, tgt = z0[ti], tgt[ti]
        dt = model._np_dtype
        self._z0, self._tgt = z0.astype(dt), tgt.astype(dt)
        self._vz0, self._vtgt = (vz0.astype(dt), vtgt.astype(dt)) if vz0 is not None else (None, None)

        b = self.backend
        self._opt_name, self._lr = optimizer, lr
        self._tf_holder = _TFVarHolder(model.parameters()) if b.name == "tensorflow" else None
        if b.name == "jax":
            self._optimizer, self._opt_state = b.build_optimizer(None, optimizer, lr), None
        else:
            self._optimizer = b.build_optimizer(model.parameters(), optimizer, lr)
        # Lazy import avoids importing the main PDE trainer merely by
        # importing the SympNet model module.
        from physresearch.trainer import TrainingHistory
        self.history = TrainingHistory()
        self._step_count = 0
        self._stop_flag = False
        self._t0 = 0.0

    # ------------------------------------------------------------------

    def _loss(self, params: Dict[str, Any], z0: Tensor, tgt: Tensor) -> Tensor:
        b, m = self.backend, self.model
        z, total = z0, None
        for k in range(self.rollout_steps):
            z = m.forward(z, params)
            err = b.mean(b.square(z - tgt[:, k, :]))
            total = err if total is None else total + err
        loss = total / float(self.rollout_steps)
        if self.energy_weight > 0:
            loss = loss + self.energy_weight * b.mean(b.square(self.hamiltonian(z) - self.hamiltonian(z0)))
        return loss

    def _scalar(self, t: Any) -> float:
        return float(np.asarray(self.backend.to_numpy(t)).reshape(-1)[0])

    def _train_batch(self, z0: Tensor, tgt: Tensor) -> float:
        b, m = self.backend, self.model
        if b.name == "jax":
            import jax
            import optax
            if self._opt_state is None:
                self._opt_state = self._optimizer.init(m._params)
                self._vg = jax.jit(jax.value_and_grad(self._loss))
            loss, grads = self._vg(m._params, z0, tgt)
            updates, self._opt_state = self._optimizer.update(grads, self._opt_state, m._params)
            m.set_jax_params(optax.apply_updates(m._params, updates))
            return float(loss)
        if b.name == "tensorflow":
            import tensorflow as tf
            with tf.GradientTape() as tape:
                loss = self._loss(m._params, z0, tgt)
            b.optimizer_step(self._optimizer, loss, model=self._tf_holder, tape=tape)
            return self._scalar(loss)
        loss = self._loss(m._params, z0, tgt)
        b.optimizer_step(self._optimizer, loss)
        return self._scalar(loss)

    def evaluate(self, z0: Any = None, targets: Any = None) -> float:
        """Loss on validation data (or on explicitly supplied arrays)."""
        if z0 is None:
            if self._vz0 is None:
                raise ValueError("evaluate: no validation split; pass z0/targets explicitly.")
            z0, targets = self._vz0, self._vtgt
        m = self.model
        z0 = np.asarray(z0, dtype=m._np_dtype)
        targets = np.asarray(targets, dtype=m._np_dtype)
        if targets.ndim == 2:
            targets = targets[:, None, :]
        with _no_grad(self.backend):
            return self._scalar(self._loss(m._params, m.to_tensor(z0), m.to_tensor(targets)))

    def train(
        self,
        epochs: int,
        *,
        log_every: int = 0,
        callback: Optional[Callable[[int, Dict[str, Any]], Optional[bool]]] = None,
        save_path: Optional[Union[str, Path]] = None,
    ) -> "Any":
        """
        Run ``epochs`` passes over the data and return ``history``.
        ``callback(epoch, history)`` may return True to stop early.
        ``save_path`` optionally saves the trained model as an NPZ checkpoint.
        """
        if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs < 1:
            raise ValueError("train: epochs must be an integer >= 1.")
        if not isinstance(log_every, int) or isinstance(log_every, bool) or log_every < 0:
            raise ValueError("train: log_every must be a non-negative integer.")
        m, N = self.model, self._z0.shape[0]
        bs = self.batch_size or N
        self._stop_flag = False
        self._t0 = time.perf_counter()
        for cb in self.callbacks:
            cb.on_train_begin(self)
        try:
            for local_epoch in range(1, epochs + 1):
                if self._stop_flag:
                    break
                order = self._rng.permutation(N) if self.batch_size else np.arange(N)
                losses = []
                for s in range(0, N, bs):
                    idx = order[s:s + bs]
                    losses.append(self._train_batch(m.to_tensor(self._z0[idx]), m.to_tensor(self._tgt[idx])))
                loss = float(np.mean(losses))
                val_loss = self.evaluate() if self._vz0 is not None else None
                step = self._step_count
                elapsed = time.perf_counter() - self._t0
                self.history.record(
                    step, loss, {"flow_map": loss}, self._lr, elapsed, val=val_loss,
                )
                self._step_count += 1
                if log_every and (local_epoch % log_every == 0 or local_epoch == 1):
                    suffix = f"  val {val_loss:.3e}" if val_loss is not None else ""
                    print(f"[SympNet] epoch {step + 1:>6d}  loss {loss:.3e}{suffix}")
                for cb in self.callbacks:
                    cb.on_epoch_end(self, step, loss, {"flow_map": loss})
                if callback is not None and callback(step + 1, self.history.as_dict()):
                    self._stop_flag = True
        finally:
            for cb in self.callbacks:
                cb.on_train_end(self)
        if save_path is not None:
            from physresearch.trainer import _checkpoint_base_path
            self.save_checkpoint(_checkpoint_base_path(save_path))
        return self.history

    def predict(self, z: Any) -> Any:
        """One step ahead, returned as a numpy array."""
        with _no_grad(self.backend):
            return np.asarray(self.backend.to_numpy(self.model.forward(self.model.to_tensor(z))))

    def rollout(self, z0: Any, n_steps: int) -> np.ndarray:
        """Multi-step prediction as numpy, shape [n_steps + 1, ..., 2d]."""
        return np.asarray(self.backend.to_numpy(self.model.rollout(self.model.to_tensor(z0), n_steps)))

    def save_checkpoint(self, path: str) -> None:
        """Save model parameters and scalar training history to an NPZ file."""
        arrays = {
            f"param::{name}": np.asarray(self.backend.to_numpy(value))
            for name, value in self.model.named_parameters().items()
        }
        arrays.update({
            "step": np.asarray(self._step_count, dtype=np.int64),
            "history::steps": np.asarray(self.history.steps, dtype=np.int64),
            "history::total_loss": np.asarray(self.history.total_loss),
            "history::lr": np.asarray(self.history.lr),
            "history::wall_time": np.asarray(self.history.wall_time),
        })
        for name, values in self.history.terms.items():
            arrays[f"history::term::{name}"] = np.asarray(values)
        if self.history.val_loss:
            arrays["history::val_loss"] = np.asarray(self.history.val_loss)
        np.savez(path, **arrays)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_sympnet(
    backend: AbstractBackend,
    dim: int,
    *,
    kind: str = "G",
    n_layers: int = 6,
    width: Optional[int] = None,
    activation: str = "tanh",
    init_scale: float = 0.1,
    seed: Optional[int] = None,
) -> SympNet:
    """
    Convenience factory, mirroring ``build_pinn`` / ``build_fno``.

    >>> net = build_sympnet(backend, dim=1, kind="G", n_layers=6, width=32)
    >>> z_next = net.model_fn(z)           # z: [N, 2]  ->  [q, p]
    """
    return SympNet(
        backend, dim, kind=kind, n_layers=n_layers, width=width,
        activation=activation, init_scale=init_scale, seed=seed,
    )


__all__ = ["SympNet", "SympNetTrainer", "build_sympnet"]