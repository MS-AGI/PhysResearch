"""
physresearch/core/inverse.py

Inverse problems: recover unknown PDE coefficients from observations.

A *forward* PINN solves a PDE whose coefficients (viscosity, diffusivity,
reaction rate, ...) are known. An *inverse* PINN treats some of those
coefficients as trainable unknowns and fits them jointly with the network,
using observations of the solution (``Trainer(data_points=..., data_values=...)``).

Pieces
------
``TrainableCoefficient``
    One unknown *scalar*: name, initial guess, and an optional
    parameterisation that enforces a constraint during optimisation
    (``positive=True`` -> value = exp(raw);  ``bounds=(lo, hi)`` ->
    value = lo + (hi - lo) * sigmoid(raw)).

``TrainableField``
    One unknown *spatially varying* coefficient ``c(x)``, represented by a
    small network of the chosen input coordinates (``input_dims``). Same
    ``positive`` / ``bounds`` constraints, applied to the network output.

``CoefficientSet``
    Backend-specific storage for all unknowns.

    * torch / paddle / tensorflow: real trainable parameters that the
      Trainer adds to the optimizer, gradient clipping, L-BFGS and the
      checkpoint.
    * jax: a separate parameter pytree ``{"scalars": ..., "fields": ...}``
      that the Trainer optimises together with the model pytree (the model's
      own pytree is never modified, so every architecture is supported).

``InverseResidual``
    Wraps any ``PDEResidual`` and, for every evaluation, temporarily
    replaces the named attribute(s) of the wrapped residual (e.g. ``nu`` on
    ``BurgersResidual``) with the current differentiable coefficient value
    (a scalar, or an ``[N, 1]`` tensor for a field evaluated at the points
    being processed). No residual class needs modifying.

Usage
-----
>>> trainer = Trainer(
...     backend, config, model, HeatResidual(backend, alpha=0.5),
...     collocation_points=coll, data_points=x_obs, data_values=u_obs,
...     trainable_coefficients=[TrainableCoefficient("alpha", 0.5, positive=True)],
... )
>>> trainer.train()
>>> trainer.coefficients          # {"alpha": 0.0997...}
>>> trainer.history.coefficients  # per-step trajectory

Requirements / limits
---------------------
* The wrapped residual must read the coefficient from ``self.<attribute>``
  (or from its ``params`` dict, as ``register_pde`` / LaTeX residuals do)
  *at call time* and use it arithmetically (``self.nu * u_xx``).  Residuals
  that precompute derived constants in ``__init__`` or convert the value with
  ``float(...)`` will not respond; ``InverseResidual.check_sensitivity`` (run
  automatically by ``Trainer.train``) warns when a coefficient has no effect
  on the residual output.
* A ``TrainableField`` is substituted as an ``[N, 1]`` tensor, so the residual
  must combine it element-wise with per-point quantities (``self.nu * u_xx``
  with ``u_xx`` of shape ``[N, 1]`` or ``[N]``). ``InverseResidual`` aligns
  the field's trailing singleton dimensions with the residual's output rank.
"""
from __future__ import annotations

import contextlib
import math
import re
import warnings
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from physresearch.backends.base import AbstractBackend, Tensor
from physresearch.core.pde_residual import PDEResidual


# ---------------------------------------------------------------------------
# Shared constraint parameterisation
# ---------------------------------------------------------------------------

class _Constrained:
    """Constraint handling shared by scalar coefficients and fields."""

    name: str
    initial: float
    positive: bool
    bounds: Optional[Tuple[float, float]]
    attribute: str

    def _init_constraint(self, name, initial, positive, bounds, attribute, label) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{label}.name must be a non-empty string.")
        if isinstance(initial, bool) or not isinstance(initial, (int, float, np.floating, np.integer)):
            raise TypeError(f"{label}('{name}'): initial must be a real number, got {initial!r}.")
        initial = float(initial)
        if not math.isfinite(initial):
            raise ValueError(f"{label}('{name}'): initial must be finite, got {initial}.")
        if positive and bounds is not None:
            raise ValueError(f"{label}('{name}'): use either positive=True or bounds=, not both.")
        if positive and initial <= 0.0:
            raise ValueError(f"{label}('{name}'): positive=True requires initial > 0, got {initial}.")
        if bounds is not None:
            if len(bounds) != 2:
                raise ValueError(f"{label}('{name}'): bounds must be (lo, hi).")
            lo, hi = float(bounds[0]), float(bounds[1])
            if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
                raise ValueError(f"{label}('{name}'): bounds must be finite with lo < hi, got {bounds}.")
            if not lo < initial < hi:
                raise ValueError(
                    f"{label}('{name}'): initial={initial} must lie strictly "
                    f"inside bounds=({lo}, {hi})."
                )
            bounds = (lo, hi)
        self.name = name.strip()
        self.initial = initial
        self.positive = bool(positive)
        self.bounds = bounds
        self.attribute = attribute or self.name

    @property
    def kind(self) -> str:
        return "log" if self.positive else ("bounded" if self.bounds else "identity")

    def _extra_repr(self) -> str:
        extra = ", positive=True" if self.positive else (f", bounds={self.bounds}" if self.bounds else "")
        attr = f", attribute={self.attribute!r}" if self.attribute != self.name else ""
        return f"{self.initial}{extra}{attr}"


# ---------------------------------------------------------------------------
# One unknown scalar coefficient
# ---------------------------------------------------------------------------

class TrainableCoefficient(_Constrained):
    """
    One unknown scalar PDE coefficient.

    Parameters
    ----------
    name      : identifier used in ``Trainer.coefficients`` / history, and --
                unless ``attribute`` is given -- the attribute name looked up
                on the wrapped residual (e.g. ``"nu"``).
    initial   : initial guess (in *physical* units, not raw).
    positive  : constrain the value to ``(0, inf)`` via ``exp(raw)``.
                Recommended for diffusivities / viscosities / rates, since
                it also makes the optimisation scale-free.
    bounds    : constrain the value to ``(lo, hi)`` via a scaled sigmoid.
                ``initial`` must lie strictly inside.
    attribute : residual attribute to override if different from ``name``.
    """

    is_field = False

    def __init__(
        self,
        name: str,
        initial: float,
        *,
        positive: bool = False,
        bounds: Optional[Tuple[float, float]] = None,
        attribute: Optional[str] = None,
    ) -> None:
        self._init_constraint(name, initial, positive, bounds, attribute, "TrainableCoefficient")

    # -- parameterisation ------------------------------------------------

    def initial_raw(self) -> float:
        """Raw (unconstrained) value that maps to ``initial``."""
        if self.positive:
            return math.log(self.initial)
        if self.bounds:
            lo, hi = self.bounds
            p = (self.initial - lo) / (hi - lo)
            return math.log(p / (1.0 - p))
        return self.initial

    def to_value_np(self, raw: Union[float, np.ndarray]) -> float:
        """raw -> physical value, in numpy (for logging; no autodiff)."""
        r = float(np.asarray(raw).reshape(-1)[0])
        if self.positive:
            return math.exp(r)
        if self.bounds:
            lo, hi = self.bounds
            return lo + (hi - lo) / (1.0 + math.exp(-r))
        return r

    def to_value(self, backend: AbstractBackend, raw: Tensor) -> Tensor:
        """raw -> physical value as a differentiable backend tensor."""
        if self.positive:
            return backend.exp(raw)
        if self.bounds:
            lo, hi = self.bounds
            return lo + (hi - lo) / (1.0 + backend.exp(-raw))
        return raw

    def __repr__(self) -> str:
        return f"TrainableCoefficient({self.name!r}, {self._extra_repr()})"


# ---------------------------------------------------------------------------
# One unknown spatially varying coefficient
# ---------------------------------------------------------------------------

class TrainableField(_Constrained):
    """
    One unknown spatially (or space-time) varying coefficient ``c(x)``.

    The field is a small network of the coordinates selected by
    ``input_dims`` (column indices of the points the residual receives).
    At initialisation it is approximately the constant ``initial``.

    Parameters
    ----------
    name       : identifier (and residual attribute unless ``attribute`` given).
    initial    : initial constant value of the field (physical units).
    input_dims : columns of the residual's point array the field depends on,
                 e.g. ``(0,)`` for ``c(x)`` or ``(0, 1)`` for ``c(x, t)``.
    hidden     : hidden layer widths of the field network.
    activation : activation of the field network.
    positive / bounds / attribute : as for ``TrainableCoefficient``.
    """

    is_field = True

    def __init__(
        self,
        name: str,
        initial: float,
        *,
        input_dims: Sequence[int],
        hidden: Sequence[int] = (32, 32),
        activation: str = "tanh",
        positive: bool = False,
        bounds: Optional[Tuple[float, float]] = None,
        attribute: Optional[str] = None,
    ) -> None:
        self._init_constraint(name, initial, positive, bounds, attribute, "TrainableField")
        dims = tuple(int(d) for d in input_dims)
        if not dims or any(d < 0 for d in dims) or len(set(dims)) != len(dims):
            raise ValueError(
                f"TrainableField('{self.name}'): input_dims must be a non-empty tuple of "
                f"distinct non-negative column indices, got {tuple(input_dims)}."
            )
        hidden = tuple(int(h) for h in hidden)
        if not hidden or any(h <= 0 for h in hidden):
            raise ValueError(f"TrainableField('{self.name}'): hidden must be positive widths.")
        self.input_dims = dims
        self.hidden = hidden
        self.activation = activation

    def _offset(self) -> float:
        """Shift added to the raw network output so it starts at ``initial``."""
        if self.bounds:
            lo, hi = self.bounds
            p = (self.initial - lo) / (hi - lo)
            return math.log(p / (1.0 - p))
        return 0.0

    def to_value(self, backend: AbstractBackend, raw: Tensor) -> Tensor:
        """Network output -> physical field values (differentiable)."""
        if self.positive:
            return self.initial * backend.exp(raw)
        if self.bounds:
            lo, hi = self.bounds
            return lo + (hi - lo) / (1.0 + backend.exp(-(raw + self._offset())))
        return self.initial + raw

    def __repr__(self) -> str:
        return (
            f"TrainableField({self.name!r}, {self._extra_repr()}, "
            f"input_dims={self.input_dims}, hidden={self.hidden})"
        )


# ---------------------------------------------------------------------------
# Backend storage
# ---------------------------------------------------------------------------

def _make_trainable_scalar(backend: AbstractBackend, value: float, dtype: str, name: str) -> Any:
    """Create a trainable scalar for the eager/stateful backends."""
    bname = backend.name
    if bname == "torch":
        import torch
        return torch.nn.Parameter(
            backend.tensor(value, dtype=getattr(torch, dtype))
        )
    if bname == "tensorflow":
        import tensorflow as tf
        return tf.Variable(np.asarray(value, dtype=dtype), trainable=True, name=f"physresearch_coef_{name}")
    if bname == "paddle":
        import paddle
        return paddle.create_parameter(
            shape=[1], dtype=dtype,
            default_initializer=paddle.nn.initializer.Assign(np.asarray([value], dtype=dtype)),
        )
    raise NotImplementedError(f"Trainable coefficients are not supported on backend '{bname}'.")


def _assign_param(backend_name: str, param: Any, array: np.ndarray, dtype: str) -> None:
    """In-place overwrite of an eager-backend parameter from a numpy array."""
    if backend_name == "torch":
        import torch
        with torch.no_grad():
            param.copy_(torch.as_tensor(np.asarray(array), dtype=param.dtype).reshape(param.shape))
    elif backend_name == "tensorflow":
        import tensorflow as tf
        param.assign(np.asarray(array, dtype=param.dtype.as_numpy_dtype).reshape(tuple(param.shape)))
    elif backend_name == "paddle":
        import paddle
        param.set_value(paddle.to_tensor(np.asarray(array).reshape(tuple(param.shape)), dtype=param.dtype))
    else:
        raise NotImplementedError(f"Cannot assign parameters on backend '{backend_name}'.")


def _trailing_index(key: str) -> int:
    m = re.search(r"(\d+)$", key)
    return int(m.group(1)) if m else -1


class CoefficientSet:
    """
    The set of trainable unknowns (scalars and fields) of one inverse
    problem, bound to a backend. See the module docstring for how storage
    differs per backend.
    """

    def __init__(
        self,
        backend: AbstractBackend,
        coefficients: Union[Sequence[Any], Mapping[str, Any]],
        dtype: str = "float32",
    ) -> None:
        if isinstance(coefficients, Mapping):
            coefficients = list(coefficients.values())
        items = list(coefficients)
        if not items:
            raise ValueError("CoefficientSet needs at least one TrainableCoefficient or TrainableField.")
        names = [c.name for c in items if hasattr(c, "name")]
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate coefficient names: {names}.")
        for c in items:
            if not isinstance(c, (TrainableCoefficient, TrainableField)):
                raise TypeError(
                    f"Expected TrainableCoefficient or TrainableField, got {type(c).__name__}."
                )
        if backend.name not in {"torch", "tensorflow", "paddle", "jax"}:
            raise NotImplementedError(f"Trainable coefficients are not supported on backend '{backend.name}'.")

        self.backend = backend
        self.dtype = dtype
        self.coefficients: Dict[str, TrainableCoefficient] = {
            c.name: c for c in items if isinstance(c, TrainableCoefficient)
        }
        self.fields: Dict[str, TrainableField] = {
            c.name: c for c in items if isinstance(c, TrainableField)
        }
        self._order: List[str] = names
        self._raw: Dict[str, Any] = {}
        self._nets: Dict[str, Any] = {}
        self._jax_tree: Optional[Dict[str, Any]] = None

        if backend.name != "jax":
            for c in self.coefficients.values():
                self._raw[c.name] = _make_trainable_scalar(backend, c.initial_raw(), dtype, c.name)
        if self.fields:
            from physresearch.models.pinn import PINN
            for f in self.fields.values():
                sizes = (len(f.input_dims),) + tuple(f.hidden) + (1,)
                net = PINN(backend, sizes, f.activation)
                self._nets[f.name] = net
                if backend.name != "jax":
                    _zero_field_output_layer(net)

    # -- access ----------------------------------------------------------

    @property
    def names(self) -> List[str]:
        return list(self._order)

    @property
    def scalar_names(self) -> List[str]:
        return list(self.coefficients)

    def spec(self, name: str) -> Any:
        return self.coefficients[name] if name in self.coefficients else self.fields[name]

    def raw_parameters(self) -> List[Any]:
        """Trainable tensors to append to the optimizer's parameter list on
        torch / paddle / tensorflow (empty on JAX, which uses ``jax_init``)."""
        if self.backend.name == "jax":
            return []
        params: List[Any] = list(self._raw.values())
        for net in self._nets.values():
            params.extend(net.parameters())
        return params

    def scalar_raw_parameters(self) -> List[Any]:
        """Only the raw tensors of the scalar coefficients (no field-network weights)."""
        if self.backend.name == "jax":
            return []
        return list(self._raw.values())

    # -- evaluation ------------------------------------------------------

    def _scalar_raw(self, name: str) -> Any:
        if self.backend.name != "jax":
            return self._raw[name]
        if self._jax_tree is None:
            raise RuntimeError(
                "JAX coefficients are not initialised yet; the Trainer does this "
                "in init_jax() / train()."
            )
        return self._jax_tree["scalars"][name]

    def _field_inputs(self, f: TrainableField, points: Tensor) -> Tensor:
        n_cols = int(points.shape[-1])
        if max(f.input_dims) >= n_cols:
            raise ValueError(
                f"TrainableField('{f.name}') uses input_dims={f.input_dims} but the "
                f"points have only {n_cols} column(s)."
            )
        cols = [points[:, i:i + 1] for i in f.input_dims]
        return cols[0] if len(cols) == 1 else self.backend.concatenate(cols, axis=-1)

    def field_value(self, name: str, points: Tensor) -> Tensor:
        """Field ``name`` evaluated at ``points`` as an ``[N, 1]`` tensor."""
        f = self.fields[name]
        raw = self._nets[name].forward(self._field_inputs(f, points))
        return f.to_value(self.backend, raw)

    def values(self, points: Optional[Tensor] = None) -> Dict[str, Tensor]:
        """Current values as differentiable backend tensors. Fields need ``points``."""
        out: Dict[str, Tensor] = {}
        for n in self._order:
            if n in self.coefficients:
                out[n] = self.coefficients[n].to_value(self.backend, self._scalar_raw(n))
            else:
                if points is None:
                    raise ValueError(
                        f"TrainableField('{n}') can only be evaluated at points; "
                        "pass the points the residual is being evaluated on."
                    )
                out[n] = self.field_value(n, points)
        return out

    def floats(self) -> Dict[str, float]:
        """Current *scalar* coefficient values as plain Python floats."""
        out: Dict[str, float] = {}
        for n, c in self.coefficients.items():
            raw = np.asarray(self.backend.to_numpy(self._scalar_raw(n)))
            out[n] = c.to_value_np(raw)
        return out

    def field_values_np(self, name: str, points: Any) -> np.ndarray:
        """Field ``name`` at ``points`` (numpy array or backend tensor) as numpy."""
        b = self.backend
        pts = points if not isinstance(points, np.ndarray) else b.tensor(points)
        return np.asarray(b.to_numpy(self.field_value(name, pts))).reshape(-1)

    # -- JAX -------------------------------------------------------------

    def jax_init(self) -> Dict[str, Any]:
        """Create the JAX parameter pytree ``{"scalars": ..., "fields": ...}``
        and bind it. Field networks are initialised here."""
        import jax.numpy as jnp
        scalars = {
            n: jnp.asarray(c.initial_raw(), dtype=self.dtype)
            for n, c in self.coefficients.items()
        }
        fields: Dict[str, Any] = {}
        for n, f in self.fields.items():
            net = self._nets[n]
            params = net.init_jax_params(self.backend.zeros((1, len(f.input_dims))))
            if params is None:
                raise RuntimeError(
                    "TrainableField on JAX requires flax (the pure-JAX MLP fallback has no "
                    "parameter pytree). Install it with 'pip install \"physresearch[jax]\"'."
                )
            import jax
            import jax.numpy as jnp
            leaves, treedef = jax.tree_util.tree_flatten(params)
            if len(leaves) < 2:
                raise RuntimeError("TrainableField output layer must have a kernel and bias.")
            leaves[-2:] = [jnp.zeros_like(value) for value in leaves[-2:]]
            params = jax.tree_util.tree_unflatten(treedef, leaves)
            net.set_jax_params(params)
            fields[n] = params
        tree = {"scalars": scalars, "fields": fields}
        self.jax_bind(tree)
        return tree

    def jax_bind(self, tree: Dict[str, Any]) -> None:
        """Make ``tree`` the parameters used by ``values()`` (inside a traced
        loss this is the traced pytree)."""
        self._jax_tree = tree
        for n, net in self._nets.items():
            net.set_jax_params(tree["fields"][n])

    # -- checkpointing ---------------------------------------------------

    def state_arrays(self) -> Dict[str, np.ndarray]:
        """Numpy snapshot of all unknowns (every backend; JAX reads the bound tree)."""
        b = self.backend
        out: Dict[str, np.ndarray] = {}
        for n in self.coefficients:
            out[f"coef::{n}"] = np.asarray(b.to_numpy(self._scalar_raw(n))).reshape(-1)[:1].copy()
        for n, net in self._nets.items():
            for pname, p in net.named_parameters().items():
                out[f"field::{n}::{pname}"] = np.asarray(b.to_numpy(p)).copy()
        return out

    def load_state(self, arrays: Mapping[str, np.ndarray]) -> None:
        """Restore from ``state_arrays()`` output (eager backends: in place;
        JAX: rebinds a rebuilt pytree)."""
        bname = self.backend.name
        if bname == "jax":
            import jax
            import jax.numpy as jnp
            if self._jax_tree is None:
                raise RuntimeError("Call jax_init() before load_state() on JAX.")
            scalars = dict(self._jax_tree["scalars"])
            for n in self.coefficients:
                key = f"coef::{n}"
                if key in arrays:
                    scalars[n] = jnp.asarray(np.asarray(arrays[key]).reshape(-1)[0], dtype=self.dtype)
            fields = dict(self._jax_tree["fields"])
            for n in self.fields:
                prefix = f"field::{n}::"
                items = [(k, v) for k, v in arrays.items() if k.startswith(prefix)]
                if not items:
                    continue
                items.sort(key=lambda kv: _trailing_index(kv[0]))
                treedef = jax.tree_util.tree_structure(fields[n])
                fields[n] = jax.tree_util.tree_unflatten(treedef, [jnp.asarray(v) for _, v in items])
            self.jax_bind({"scalars": scalars, "fields": fields})
            return
        for n, raw in self._raw.items():
            key = f"coef::{n}"
            if key in arrays:
                _assign_param(bname, raw, np.asarray(arrays[key]).reshape(-1)[:1], self.dtype)
        for n, net in self._nets.items():
            named = net.named_parameters()
            for pname, p in named.items():
                key = f"field::{n}::{pname}"
                if key in arrays:
                    _assign_param(bname, p, arrays[key], self.dtype)

    @property
    def jax_tree(self) -> Optional[Dict[str, Any]]:
        return self._jax_tree


# ---------------------------------------------------------------------------
# Residual wrapper
# ---------------------------------------------------------------------------

def _numeric_attributes(obj: Any) -> List[str]:
    names = {
        k for k, v in vars(obj).items()
        if not k.startswith("_") and isinstance(v, (int, float)) and not isinstance(v, bool)
    }
    for attribute in ("params", "parameters"):
        mapping = getattr(obj, attribute, None)
        if isinstance(mapping, dict):
            names.update(
                name for name, value in mapping.items()
                if isinstance(name, str) and isinstance(value, (int, float, np.number))
                and not isinstance(value, (bool, np.bool_))
            )
    return sorted(names)


def _zero_field_output_layer(net: Any) -> None:
    """Zero the final affine layer so a new field starts at its initial value."""
    backend = net.backend
    params = net.parameters()
    if len(params) < 2:
        raise RuntimeError("TrainableField output layer must have a kernel and bias.")
    output_params = params[-2:]
    if backend.name == "torch":
        import torch
        with torch.no_grad():
            for param in output_params:
                param.zero_()
    elif backend.name == "tensorflow":
        for param in output_params:
            param.assign(backend.zeros(param.shape))
    elif backend.name == "paddle":
        for param in output_params:
            param.set_value(backend.zeros(param.shape))


class InverseResidual(PDEResidual):
    """
    Wraps a ``PDEResidual`` so named attributes or parameter-map entries are
    replaced, on every evaluation, by the current trainable coefficient values.

    Behaves as a ``PDEResidual`` itself (``__call__`` and ``loss``), so the
    Trainer, RAR resampling and the composite loss need no special handling.
    Unknown attributes are forwarded to the wrapped residual.
    """

    _physresearch_inverse = True

    def __init__(self, residual: PDEResidual, coefficients: CoefficientSet) -> None:
        if not callable(residual):
            raise TypeError("InverseResidual needs a callable residual.")
        backend = getattr(residual, "backend", None) or coefficients.backend
        super().__init__(backend, diff_mode=getattr(residual, "diff_mode", "reverse"))
        self.residual = residual
        self.coefficients = coefficients
        self._field_output_ndim: Optional[int] = None
        attributes: Dict[str, str] = {}
        for n in coefficients.names:
            c = coefficients.spec(n)
            if c.attribute in attributes:
                raise ValueError(
                    f"Trainable coefficients '{attributes[c.attribute]}' and '{n}' "
                    f"both target residual attribute '{c.attribute}'."
                )
            attributes[c.attribute] = n
            params = self._parameter_mapping(residual, c.attribute)
            in_params = isinstance(params, dict) and c.attribute in params
            if not hasattr(residual, c.attribute) and not in_params:
                raise ValueError(
                    f"{type(residual).__name__} has no attribute '{c.attribute}' for "
                    f"coefficient '{c.name}'. Numeric attributes available: "
                    f"{_numeric_attributes(residual) or 'none'}. "
                    f"Use TrainableCoefficient(..., attribute=...) to target one."
                )
            current = getattr(residual, c.attribute) if hasattr(residual, c.attribute) else params[c.attribute]
            if isinstance(current, bool) or not isinstance(current, (int, float, np.floating, np.integer)):
                raise TypeError(
                    f"{type(residual).__name__}.{c.attribute} is {type(current).__name__}, "
                    f"not a scalar number; it cannot be made trainable."
                )

    @staticmethod
    def _parameter_mapping(
        residual: PDEResidual,
        name: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        mappings = []
        for attribute in ("params", "parameters"):
            mapping = getattr(residual, attribute, None)
            if isinstance(mapping, dict):
                mappings.append(mapping)
        if name is not None:
            for mapping in mappings:
                if name in mapping:
                    return mapping
        return mappings[0] if mappings else None

    def _field_aligned_values(
        self,
        model_fn: Callable,
        points: Tensor,
        overrides: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        values = dict(self.coefficients.values(points) if overrides is None else overrides)
        if not self.coefficients.fields:
            return values

        if self._field_output_ndim is None:
            probe = dict(values)
            for name in self.coefficients.fields:
                probe[name] = self.coefficients.spec(name).initial
            with self._bound(points, probe):
                result = self.residual(model_fn, points)
            outputs = (
                list(result.values()) if isinstance(result, Mapping)
                else list(result) if isinstance(result, (list, tuple))
                else [result]
            )
            shapes = [tuple(output.shape) for output in outputs]
            ranks = {len(shape) for shape in shapes}
            if not shapes or len(ranks) != 1:
                raise ValueError(
                    "TrainableField requires residual outputs with a consistent "
                    "per-point rank."
                )
            output_ndim = ranks.pop()
            if output_ndim < 1 or any(shape[0] != points.shape[0] for shape in shapes):
                raise ValueError(
                    "TrainableField requires residual outputs whose first axis "
                    "matches the number of input points."
                )
            self._field_output_ndim = output_ndim

        field_shape = (points.shape[0],) + (1,) * (self._field_output_ndim - 1)
        for name in self.coefficients.fields:
            values[name] = self.backend.reshape(values[name], field_shape)
        return values

    # -- forwarding ----------------------------------------------------------

    def __getattr__(self, item: str) -> Any:
        # Only called when normal lookup fails.
        if item in ("residual", "coefficients", "__setstate__"):
            raise AttributeError(item)
        return getattr(self.residual, item)

    # -- binding ---------------------------------------------------------

    @contextlib.contextmanager
    def _bound(self, points: Optional[Tensor] = None, overrides: Optional[Mapping[str, Any]] = None) -> Iterator[None]:
        vals = self.coefficients.values(points) if overrides is None else overrides
        inner = self.residual
        saved: List[Tuple[str, bool, Any, Optional[Dict[str, Any]], bool, Any]] = []
        try:
            for name in self.coefficients.names:
                attr = self.coefficients.spec(name).attribute
                params = self._parameter_mapping(inner, attr)
                had_attr = hasattr(inner, attr)
                had_param = isinstance(params, dict) and attr in params
                saved.append((
                    attr, had_attr, getattr(inner, attr) if had_attr else None,
                    params, had_param, params.get(attr) if had_param else None,
                ))
                setattr(inner, attr, vals[name])
                if had_param:
                    params[attr] = vals[name]
            yield
        finally:
            for attr, had_attr, old, params, had_param, old_param in reversed(saved):
                if had_attr:
                    setattr(inner, attr, old)
                else:
                    try:
                        delattr(inner, attr)
                    except AttributeError:
                        pass
                if had_param and params is not None:
                    params[attr] = old_param

    # -- PDEResidual API -----------------------------------------------------

    def __call__(self, model_fn: Callable, points: Tensor) -> Any:
        values = self._field_aligned_values(model_fn, points)
        with self._bound(points, values):
            return self.residual(model_fn, points)

    def loss(self, model_fn: Callable, points: Tensor) -> Tensor:
        values = self._field_aligned_values(model_fn, points)
        with self._bound(points, values):
            inner = self.residual
            if hasattr(inner, "loss"):
                return inner.loss(model_fn, points)
            r = inner(model_fn, points)
            return self.backend.mean(self.backend.square(r))

    # -- diagnostics -----------------------------------------------------

    def _residual_np(self, model_fn: Callable, points: Tensor, overrides: Mapping[str, Any]) -> np.ndarray:
        b = self.backend
        values = self._field_aligned_values(model_fn, points, overrides)
        with self._bound(points, values):
            r = self.residual(model_fn, points)
        if isinstance(r, Mapping):
            r = list(r.values())
        if isinstance(r, (list, tuple)):
            return np.concatenate([np.asarray(b.to_numpy(x)).reshape(-1) for x in r])
        return np.asarray(b.to_numpy(r)).reshape(-1)

    def check_sensitivity(self, model_fn: Callable, points: Tensor, max_points: int = 16) -> List[str]:
        """
        Evaluate the residual with each coefficient scaled by 1.5 (and shifted
        slightly) and warn about any whose change leaves the output untouched
        (the residual does not actually read it at call time). Returns the
        unresponsive names.
        """
        pts = points[:max_points]
        try:
            current = self.coefficients.values(pts)
            base = self._residual_np(model_fn, pts, current)
        except Exception as exc:  # noqa: BLE001
            warnings.warn(
                f"Could not verify that coefficients influence the residual "
                f"({type(exc).__name__}: {exc}).", UserWarning, stacklevel=2,
            )
            return []
        dead: List[str] = []
        for name in self.coefficients.names:
            alt = dict(current)
            alt[name] = current[name] * 1.5 + 0.25
            try:
                changed = self._residual_np(model_fn, pts, alt)
            except Exception:  # noqa: BLE001
                continue
            if changed.shape == base.shape and float(np.max(np.abs(changed - base))) == 0.0:
                dead.append(name)
        if dead:
            warnings.warn(
                f"Trainable coefficient(s) {dead} have no effect on "
                f"{type(self.residual).__name__}'s output: the residual does not read "
                f"them from the overridden attribute at call time (it may precompute "
                f"derived constants in __init__ or convert them with float()). "
                f"They will not be learned.",
                UserWarning, stacklevel=2,
            )
        return dead


__all__ = [
    "TrainableCoefficient",
    "TrainableField",
    "CoefficientSet",
    "InverseResidual",
]