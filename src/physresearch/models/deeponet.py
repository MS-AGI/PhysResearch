"""
physresearch/models/deeponet.py

Deep Operator Network (DeepONet), backend-agnostic.

Architecture (Lu et al. 2021, "Learning nonlinear operators via DeepONet"):

    G(u)(y)_o = sum_k  b_ok(u(x_1), ..., u(x_m)) * t_ok(y)  +  bias_o

The branch net reads the input function u at m fixed sensors. The trunk net
reads a query coordinate y. All samples in a batch share the same query
points (the "Cartesian product" or aligned-data form).

Training is supervised, through the Trainer:

    model = build_deeponet(backend, n_sensors=100, coord_dim=1)
    trainer = Trainer(backend, config, model,
                      grid_inputs=u,       # [N, m] or [N, C_in, m]
                      grid_targets=s,      # [N, n_out, P]
                      trunk_points=y)      # [P, coord_dim]
    trainer.train()
    s_pred = trainer.predict_grid(u_new, trunk_points=y_new)
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from physresearch.backends.base import AbstractBackend, Tensor
from physresearch.models.fno import _jax_apply_mlp
from physresearch.models.sympnet import _assign_param, _no_grad, _probe_np_dtype

_ACTIVATIONS = ("tanh", "relu", "gelu", "silu")


class DeepONet:
    """
    Unstacked DeepONet with MLP branch and trunk nets.

    Parameters
    ----------
    backend           : AbstractBackend
    n_sensors         : number of sensor locations m
    coord_dim         : dimension of a query point y
    n_input_channels  : number of input functions sampled at the sensors
    n_output_channels : number of output fields
    latent_dim        : basis size p per output field
    branch_layers     : hidden widths of the branch net
    trunk_layers      : hidden widths of the trunk net
    activation        : "tanh", "relu", "gelu" or "silu"
    """

    arch = "deeponet"

    def __init__(
        self,
        backend: AbstractBackend,
        n_sensors: int,
        coord_dim: int,
        n_input_channels: int = 1,
        n_output_channels: int = 1,
        latent_dim: int = 64,
        branch_layers: Sequence[int] = (128, 128),
        trunk_layers: Sequence[int] = (128, 128),
        activation: str = "tanh",
    ) -> None:
        branch_layers, trunk_layers = tuple(branch_layers), tuple(trunk_layers)
        sizes = (n_sensors, coord_dim, n_input_channels, n_output_channels, latent_dim,
                 *branch_layers, *trunk_layers)
        if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v <= 0 for v in sizes):
            raise ValueError("DeepONet: all dimensions and layer widths must be positive integers.")
        self.branch_layers, self.trunk_layers = branch_layers, trunk_layers
        if activation.lower() not in _ACTIVATIONS:
            raise ValueError(
                f"DeepONet: unknown activation '{activation}'. Choose from {list(_ACTIVATIONS)}."
            )

        self.backend           = backend
        self.n_sensors         = n_sensors
        self.coord_dim         = coord_dim
        self.n_input_channels  = n_input_channels
        self.n_output_channels = n_output_channels
        self.latent_dim        = latent_dim
        self.activation        = activation.lower()

        out_width = latent_dim * n_output_channels
        self._branch = backend.build_mlp(
            layer_sizes=[n_sensors * n_input_channels, *branch_layers, out_width],
            activation=self.activation,
            use_residual=False,
        )
        self._trunk = backend.build_mlp(
            layer_sizes=[coord_dim, *trunk_layers, out_width],
            activation=self.activation,
            use_residual=False,
        )
        self._bias = self._make_bias()
        self._jax_params: Optional[Dict[str, Any]] = None

    def _make_bias(self) -> Tensor:
        b, n = self.backend, self.n_output_channels
        zeros = np.zeros((n,), dtype=np.float32)
        if b.name == "torch":
            import torch
            return torch.nn.Parameter(b.tensor(zeros))
        if b.name == "tensorflow":
            import tensorflow as tf
            return tf.Variable(b.tensor(zeros), trainable=True)
        if b.name == "paddle":
            import paddle
            bias = paddle.create_parameter(shape=[n], dtype="float32")
            bias.set_value(paddle.to_tensor(zeros))
            return bias
        return b.tensor(zeros)

    def _act(self, x: Tensor) -> Tensor:
        b = self.backend
        if self.activation == "relu":
            return 0.5 * (x + b.abs(x))
        if self.activation == "gelu":
            return x * 0.5 * (1.0 + b.tanh(0.7978845608 * (x + 0.044715 * x ** 3)))
        if self.activation == "silu":
            return x / (1.0 + b.exp(-x))
        return b.tanh(x)

    def _apply(self, mlp: Any, x: Tensor, name: str) -> Tensor:
        if self.backend.name == "jax":
            params = None if self._jax_params is None else self._jax_params[name]
            return _jax_apply_mlp(mlp, x, params)
        if self.backend.name == "tensorflow":
            return mlp(x, training=False)
        return mlp(x)

    def forward(self, u: Tensor, y: Tensor) -> Tensor:
        """
        Parameters
        ----------
        u : [B, m] or [B, C_in, m] input functions sampled at the sensors
        y : [P, coord_dim] query points shared by the batch

        Returns
        -------
        Tensor [B, n_output_channels, P]
        """
        b = self.backend
        self._check_shapes(tuple(u.shape), tuple(y.shape))
        B, P = u.shape[0], y.shape[0]
        u = b.reshape(u, (B, self.n_input_channels * self.n_sensors))

        shape = (self.n_output_channels, self.latent_dim)
        coeff = b.reshape(self._apply(self._branch, u, "branch"), (B,) + shape)
        basis = self._act(self._apply(self._trunk, y, "trunk"))
        basis = b.reshape(basis, (P,) + shape)

        out = b.einsum("bok,pok->bop", coeff, basis)
        bias = self._bias if self._jax_params is None else self._jax_params["bias"]
        return out + b.reshape(bias, (1, self.n_output_channels, 1))

    def parameters(self) -> List[Tensor]:
        b = self.backend
        if b.name == "jax":
            if self._jax_params is None:
                return []
            import jax
            return list(jax.tree_util.tree_leaves(self._jax_params))
        return b.parameters(self._branch) + b.parameters(self._trunk) + [self._bias]

    def named_parameters(self) -> dict:
        """Stable flat parameter names for Trainer checkpoints."""
        return {f"param_{i}": p for i, p in enumerate(self.parameters())}

    def init_jax_params(self, dummy_input: Tensor) -> Any:
        """Initialise and return the full parameter pytree (JAX only)."""
        if self.backend.name != "jax":
            raise RuntimeError("init_jax_params() is only valid for the JAX backend.")
        if self._jax_params is not None:
            return self._jax_params  # never overwrite trained or loaded weights
        import jax.numpy as jnp

        def init_mlp(mlp: Any, in_dim: int) -> Any:
            if hasattr(mlp, "init"):
                return mlp.init(mlp.init_key, jnp.zeros((1, in_dim), dtype=dummy_input.dtype))
            return mlp.params

        params = {
            "branch": init_mlp(self._branch, self.n_sensors * self.n_input_channels),
            "trunk": init_mlp(self._trunk, self.coord_dim),
            "bias": self._bias,
        }
        self.set_jax_params(params)
        return params

    def set_jax_params(self, params: Dict[str, Any]) -> None:
        if self.backend.name != "jax":
            raise RuntimeError("set_jax_params() is only valid for the JAX backend.")
        self._jax_params = params
        for mlp, name in ((self._branch, "branch"), (self._trunk, "trunk")):
            if hasattr(mlp, "bound_params"):
                mlp.bound_params = params[name]

    def _check_shapes(self, u_shape: tuple, y_shape: tuple) -> None:
        c, m = self.n_input_channels, self.n_sensors
        flat = len(u_shape) == 2 and u_shape[1] == c * m
        channelled = len(u_shape) == 3 and tuple(u_shape[1:]) == (c, m)
        if not (flat or channelled):
            raise ValueError(f"DeepONet: u must be [B, {c * m}] or [B, {c}, {m}]; got {u_shape}.")
        if len(y_shape) != 2 or y_shape[1] != self.coord_dim:
            raise ValueError(f"DeepONet: y must be [P, {self.coord_dim}]; got {y_shape}.")

    def _ensure_params(self) -> None:
        """JAX creates parameters lazily; the other backends have them from the start."""
        if self.backend.name == "jax" and self._jax_params is None:
            self.init_jax_params(self.backend.tensor(np.zeros((1,), dtype=np.float32)))

    @property
    def n_params(self) -> int:
        """Number of scalar parameters."""
        self._ensure_params()
        return int(sum(np.asarray(self.backend.to_numpy(p)).size for p in self.parameters()))

    def predict(self, u: Any, y: Any, batch_size: Optional[int] = None) -> np.ndarray:
        """NumPy in, NumPy out ``[B, n_output_channels, P]``, without gradients.

        ``batch_size`` limits how many input functions are evaluated at once.
        """
        dtype = _probe_np_dtype(self.backend)
        u, y = np.asarray(u, dtype=dtype), np.asarray(y, dtype=dtype)
        self._check_shapes(u.shape, y.shape)
        if u.shape[0] == 0 or not (np.all(np.isfinite(u)) and np.all(np.isfinite(y))):
            raise ValueError("DeepONet.predict: u and y must be non-empty and finite.")
        if batch_size is not None and batch_size <= 0:
            raise ValueError("DeepONet.predict: batch_size must be positive.")
        step = batch_size or u.shape[0]
        self._ensure_params()
        y_t = self.backend.tensor(y)
        with _no_grad(self.backend):
            chunks = [
                np.asarray(self.backend.to_numpy(
                    self.forward(self.backend.tensor(u[i:i + step]), y_t)))
                for i in range(0, u.shape[0], step)
            ]
        return np.concatenate(chunks, axis=0)

    def save_weights(self, path: str) -> None:
        """Write all parameters to an ``.npz`` file."""
        self._ensure_params()
        params = self.parameters()
        np.savez(path, **{f"param_{i}": np.asarray(self.backend.to_numpy(p))
                          for i, p in enumerate(params)})

    def load_weights(self, path: str) -> None:
        """Load a file from :meth:`save_weights`. Nothing changes if validation fails."""
        if not str(path).endswith(".npz") and not Path(path).exists():
            path = f"{path}.npz"
        self._ensure_params()
        params = self.parameters()
        with np.load(path) as data:
            names = [f"param_{i}" for i in range(len(params))]
            if set(data.files) != set(names):
                raise ValueError("load_weights: checkpoint does not match this architecture.")
            arrays = [data[name] for name in names]
        for name, param, arr in zip(names, params, arrays):
            expected = np.asarray(self.backend.to_numpy(param)).shape
            if arr.shape != expected:
                raise ValueError(f"load_weights: shape mismatch for {name}: {arr.shape} vs {expected}.")
        loaded = [_assign_param(self.backend, p, a) for p, a in zip(params, arrays)]
        if self.backend.name == "jax":
            import jax
            treedef = jax.tree_util.tree_structure(self._jax_params)
            self.set_jax_params(jax.tree_util.tree_unflatten(treedef, loaded))

    def __repr__(self) -> str:
        return (
            f"DeepONet(backend={self.backend.name}, sensors={self.n_sensors}, "
            f"coord_dim={self.coord_dim}, latent_dim={self.latent_dim}, "
            f"outputs={self.n_output_channels})"
        )


def build_deeponet(backend: AbstractBackend, n_sensors: int, coord_dim: int, **kwargs: Any) -> DeepONet:
    """Convenience factory. Keyword arguments are those of :class:`DeepONet`."""
    return DeepONet(backend, n_sensors, coord_dim, **kwargs)


__all__ = ["DeepONet", "build_deeponet"]