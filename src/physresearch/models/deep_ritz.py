"""Deep Ritz models and training for variational PDEs.

Deep Ritz represents the unknown field with a neural network and minimizes
the problem's energy functional. The user supplies its pointwise density;
this module handles quadrature/Monte Carlo integration, optional Dirichlet
penalties, optimization, callbacks, and training history.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, List, Optional, Sequence, Tuple, Union

import numpy as np

from physresearch.backends.base import AbstractBackend, Tensor
from physresearch.core.inverse import CoefficientSet, TrainableCoefficient, TrainableField
from physresearch.models.pinn import DirichletConstraint, PINN


class DeepRitz(PINN):
    """Neural field of arbitrary component shape for variational energies.

    ``layer_sizes`` describes a flattened output, while ``field_shape``
    restores its semantic shape on output. For example, a 2-vector uses
    ``layer_sizes=(d, 64, 64, 2), field_shape=(2,)`` and a rank-2 tensor uses
    ``layer_sizes=(d, 64, 64, 16), field_shape=(4, 4)``. The default
    ``field_shape=(1,)`` is scalar. Optimization is performed by
    :class:`DeepRitzTrainer` using a problem-specific energy density.

    Complex fields can be represented by a final real/imaginary component
    axis (for example, ``field_shape=(spinor_components, 2)``), which works
    with real-valued MLP backends.
    """

    arch = "deep_ritz"

    def __init__(
        self,
        backend: AbstractBackend,
        layer_sizes: Sequence[int],
        activation: str = "tanh",
        *,
        field_shape: Optional[Union[int, Sequence[int]]] = None,
        use_residual: bool = False,
        constraint: Optional[DirichletConstraint] = None,
        dtype: Optional[Any] = None,
    ) -> None:
        sizes = tuple(layer_sizes)
        if len(sizes) < 2 or any(
            not isinstance(size, int) or isinstance(size, bool) or size <= 0
            for size in sizes
        ):
            raise ValueError("DeepRitz layer_sizes must contain positive integer widths.")
        if field_shape is None:
            shape = (1,)
        elif isinstance(field_shape, int) and not isinstance(field_shape, bool):
            shape = (field_shape,)
        else:
            shape = tuple(field_shape)
        if not shape or any(
            not isinstance(size, int) or isinstance(size, bool) or size <= 0
            for size in shape
        ):
            raise ValueError("field_shape must contain one or more positive integer dimensions.")
        component_count = int(np.prod(shape))
        if sizes[-1] != component_count:
            raise ValueError(
                f"DeepRitz layer output width {sizes[-1]} does not match "
                f"field_shape={shape} ({component_count} components)."
            )
        self.spatial_dim = sizes[0]
        self.field_shape: Tuple[int, ...] = shape
        self.n_components = component_count
        super().__init__(
            backend,
            sizes,
            activation=activation,
            use_residual=use_residual,
            constraint=constraint,
            dtype=dtype,
        )

    def forward(self, x: Tensor) -> Tensor:
        """Evaluate the field as ``[N, *field_shape]`` (scalar is ``[N, 1]``)."""
        flat = super().forward(x)
        if len(self.field_shape) == 1:
            return flat
        return self.backend.reshape(flat, (x.shape[0],) + self.field_shape)


def build_deep_ritz(
    backend: AbstractBackend,
    spatial_dim: int,
    hidden_sizes: Sequence[int] = (128, 128, 128),
    *,
    field_shape: Optional[Union[int, Sequence[int]]] = None,
    activation: str = "tanh",
    use_residual: bool = False,
    constraint: Optional[DirichletConstraint] = None,
    dtype: Optional[Any] = None,
) -> DeepRitz:
    """Build a Deep Ritz field over ``spatial_dim`` coordinates.

    ``field_shape`` may describe a scalar, vector, spinor, or tensor output.
    Its dimensions are flattened only in the final linear layer; the returned
    field retains the requested shape.
    """
    if not isinstance(spatial_dim, int) or isinstance(spatial_dim, bool) or spatial_dim <= 0:
        raise ValueError("build_deep_ritz spatial_dim must be a positive integer.")
    hidden = tuple(hidden_sizes)
    if any(not isinstance(size, int) or isinstance(size, bool) or size <= 0 for size in hidden):
        raise ValueError("build_deep_ritz hidden_sizes must contain positive integers.")
    shape = (1,) if field_shape is None else (
        (field_shape,) if isinstance(field_shape, int) and not isinstance(field_shape, bool)
        else tuple(field_shape)
    )
    if not shape or any(not isinstance(size, int) or isinstance(size, bool) or size <= 0 for size in shape):
        raise ValueError("build_deep_ritz field_shape must contain positive integer dimensions.")
    return DeepRitz(
        backend,
        (spatial_dim,) + hidden + (int(np.prod(shape)),),
        activation=activation,
        field_shape=shape,
        use_residual=use_residual,
        constraint=constraint,
        dtype=dtype,
    )


def field_jacobian(model: DeepRitz, points: Tensor) -> Tensor:
    """Return each output component's coordinate derivative.

    Output shape is ``[N, *model.field_shape, spatial_dim]``. This avoids
    summing different vector/tensor components into one gradient, which
    would be physically incorrect for coupled variational densities.
    """
    backend = model.backend
    if getattr(points, "ndim", 0) != 2 or points.shape[1] != model.spatial_dim:
        raise ValueError(
            f"field_jacobian expects points with shape [N, {model.spatial_dim}]."
        )
    if backend.name == "jax":
        jacobian_one = backend.grad(
            lambda point: model.model_fn(point[None, :])[0], mode="forward",
        )
        jacobian = backend.vmap(jacobian_one)(points)
    else:
        component_gradients = []
        for component in range(model.n_components):
            grad_component = backend.grad(
                lambda batch, index=component: backend.reshape(
                    model.model_fn(batch), (batch.shape[0], model.n_components),
                )[:, index]
            )(points)
            component_gradients.append(grad_component)
        jacobian = backend.stack(component_gradients, axis=1)
    return backend.reshape(
        jacobian,
        (points.shape[0],) + model.field_shape + (model.spatial_dim,),
    )


def poisson_energy_density(
    backend: AbstractBackend,
    source: Optional[Callable[[Tensor], Tensor]] = None,
    conductivity: Optional[str] = None,
) -> Callable[..., Tensor]:
    r"""Return the Ritz density for ``-Delta(u) = f``:

    .. math:: \frac12 |\mathrm{grad}(u)|^2 - f u.

    With ``conductivity="k"`` the density becomes ``0.5 * k * |grad u|^2 - f u``
    for the trainable coefficient or field named ``k`` (see
    ``DeepRitzTrainer(trainable_coefficients=...)``); the returned callable then
    accepts the trainer's third ``coefficients`` argument.

    ``source(points)`` must return one forcing value per point. With
    homogeneous Dirichlet data, minimizing the integral gives the weak
    solution of the Poisson problem. Nonzero Dirichlet data should be
    enforced through a hard ``DirichletConstraint`` or the trainer's
    boundary penalty.
    """
    def density(model_fn: Callable[[Tensor], Tensor], points: Tensor, coefficients: Optional[dict] = None) -> Tensor:
        values = model_fn(points)
        if getattr(values, "ndim", 0) != 2 or values.shape[-1] != 1:
            raise ValueError(
                "poisson_energy_density is for one scalar field; use a custom "
                "energy_density for vector, spinor, or tensor fields."
            )
        if backend.name == "jax":
            grad_one = backend.grad(
                lambda point: model_fn(point[None, :])[0, 0]
            )
            grad_u = backend.vmap(grad_one)(points)
        else:
            grad_u = backend.grad(
                lambda batch: model_fn(batch)[..., 0]
            )(points)
        u = values[..., 0]
        forcing = 0.0 if source is None else source(points)
        if getattr(forcing, "ndim", 0) == 2 and forcing.shape[-1] == 1:
            forcing = forcing[..., 0]
        grad_energy = 0.5 * backend.sum(backend.square(grad_u), axis=-1)
        if conductivity is not None:
            if not coefficients or conductivity not in coefficients:
                raise ValueError(
                    f"poisson_energy_density(conductivity='{conductivity}') needs a trainable "
                    "coefficient/field with that name (DeepRitzTrainer(trainable_coefficients=...))."
                )
            k = coefficients[conductivity]
            if getattr(k, "ndim", 0) == 2:
                k = k[..., 0]
            grad_energy = k * grad_energy
        return grad_energy - forcing * u

    return density


class DeepRitzTrainer:
    """Minimize a pointwise energy density with a Deep Ritz field.

    Parameters
    ----------
    model : DeepRitz scalar, vector, spinor, or tensor field.
    energy_density : ``energy_density(model_fn, points)`` returning one
        Lagrangian/energy-density value per point. Its coordinate derivatives
        must use the supplied backend's differentiable operations.
    interior_points : integration samples with shape ``[N, spatial_dim]``.
    domain_volume : domain measure used for Monte Carlo integration when
        ``integration_weights`` are omitted.
    integration_weights : optional quadrature weights, one per interior point;
        their weighted sum approximates the integral directly.
    boundary_points, boundary_values : optional Dirichlet samples and target
        values. ``boundary_weight`` scales their mean-square penalty.
    trainable_coefficients : optional list of ``TrainableCoefficient`` /
        ``TrainableField`` unknowns of the energy functional (inverse problem).
        ``energy_density`` is then called as ``energy_density(model_fn, points,
        coefficients)`` where ``coefficients`` maps each name to its current
        differentiable value (a scalar, or an ``[N, 1]`` tensor for a field).
        Requires ``data_points``/``data_values`` (observations of the field), whose
        mean-square misfit, scaled by ``data_weight``, is added to the objective.
    """

    def __init__(
        self,
        model: DeepRitz,
        energy_density: Callable[[Callable[[Tensor], Tensor], Tensor], Tensor],
        interior_points: Any,
        *,
        domain_volume: float = 1.0,
        integration_weights: Optional[Any] = None,
        boundary_points: Optional[Any] = None,
        boundary_values: Optional[Any] = None,
        boundary_weight: float = 0.0,
        trainable_coefficients: Optional[Sequence[Union[TrainableCoefficient, TrainableField]]] = None,
        data_points: Optional[Any] = None,
        data_values: Optional[Any] = None,
        data_weight: float = 1.0,
        val_points: Optional[Any] = None,
        val_boundary_points: Optional[Any] = None,
        val_boundary_values: Optional[Any] = None,
        optimizer: str = "adam",
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        batch_size: Optional[int] = None,
        callbacks: Optional[List[Any]] = None,
        log_every: int = 100,
        seed: Optional[int] = None,
    ) -> None:
        if not callable(energy_density):
            raise TypeError("energy_density must be callable.")
        if not np.isfinite(domain_volume) or domain_volume <= 0:
            raise ValueError("domain_volume must be finite and positive.")
        if not np.isfinite(boundary_weight) or boundary_weight < 0:
            raise ValueError("boundary_weight must be finite and non-negative.")
        if not np.isfinite(lr) or lr <= 0:
            raise ValueError("lr must be finite and positive.")
        if not np.isfinite(weight_decay) or weight_decay < 0:
            raise ValueError("weight_decay must be finite and non-negative.")
        if batch_size is not None and (
            not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0
        ):
            raise ValueError("batch_size must be a positive integer or None.")
        if not isinstance(log_every, int) or isinstance(log_every, bool) or log_every < 0:
            raise ValueError("log_every must be a non-negative integer.")
        if not callable(getattr(model, "model_fn", None)):
            raise TypeError("model must expose a callable model_fn.")

        self.model = model
        self.backend = model.backend
        self.energy_density = energy_density
        self.domain_volume = float(domain_volume)
        self.boundary_weight = float(boundary_weight)
        self.batch_size = batch_size
        self.log_every = log_every
        self.optimizer_name = optimizer
        self.lr = float(lr)
        self._rng = np.random.default_rng(seed)
        self._step_count = 0
        self._stop_flag = False
        self._t0 = 0.0

        self._x = self._points(interior_points, "interior_points")
        if self._x.shape[0] == 0:
            raise ValueError("interior_points must contain at least one point.")
        self._weights = None
        if integration_weights is not None:
            weights = self._to_numpy(integration_weights).reshape(-1)
            if weights.shape != (len(self._x),) or not np.all(np.isfinite(weights)):
                raise ValueError("integration_weights must contain one finite weight per interior point.")
            self._weights = weights.astype(np.float64)

        if (boundary_points is None) != (boundary_values is None):
            raise ValueError("boundary_points and boundary_values must be supplied together.")
        if boundary_weight and boundary_points is None:
            raise ValueError("boundary_weight > 0 requires boundary_points and boundary_values.")
        self._bx = self._points(boundary_points, "boundary_points", optional=True)
        self._by = self._values(
            boundary_values, len(self._bx) if self._bx is not None else 0,
            "boundary_values", optional=True,
        )

        if (data_points is None) != (data_values is None):
            raise ValueError("data_points and data_values must be supplied together.")
        if not np.isfinite(data_weight) or data_weight < 0:
            raise ValueError("data_weight must be finite and non-negative.")
        self._coef_set: Optional[CoefficientSet] = None
        self.data_weight = float(data_weight)
        self._dx = self._points(data_points, "data_points", optional=True)
        self._dy = self._values(
            data_values, len(self._dx) if self._dx is not None else 0,
            "data_values", optional=True,
        )
        if trainable_coefficients:
            if self._dx is None:
                raise ValueError(
                    "trainable_coefficients need observations: an energy functional alone does not "
                    "identify its coefficients. Pass data_points and data_values."
                )
            self._coef_set = CoefficientSet(self.backend, trainable_coefficients, dtype=str(self._x.dtype))
        elif self._dx is not None and self.data_weight:
            pass  # plain data-fidelity term on a forward problem is allowed

        if val_points is not None:
            self._vx = self._points(val_points, "val_points")
        else:
            self._vx = None
        if (val_boundary_points is None) != (val_boundary_values is None):
            raise ValueError("val_boundary_points and val_boundary_values must be supplied together.")
        self._vbx = self._points(val_boundary_points, "val_boundary_points", optional=True)
        self._vby = self._values(
            val_boundary_values, len(self._vbx) if self._vbx is not None else 0,
            "val_boundary_values", optional=True,
        )
        if self._vx is None and self._vbx is not None:
            raise ValueError("validation boundary data requires val_points for energy evaluation.")

        self._tf_holder = None
        if self.backend.name == "tensorflow":
            class _VariableHolder:
                @property
                def trainable_variables(inner_self):
                    return self._all_params()
            self._tf_holder = _VariableHolder()
        if self.backend.name == "jax":
            self.model.init_jax_params(self.backend.tensor(self._x[:1]))
            self._optimizer = self.backend.build_optimizer(None, optimizer, lr, weight_decay=weight_decay)
            if self._coef_set is not None:
                self._jax_all = {"model": self.model._init_params, "coef": self._coef_set.jax_init()}
                self._opt_state = self._optimizer.init(self._jax_all)
            else:
                self._opt_state = self._optimizer.init(self.model._init_params)
        else:
            self._optimizer = self.backend.build_optimizer(
                self._all_params(), optimizer, lr, weight_decay=weight_decay,
            )
            self._opt_state = None

        from physresearch.trainer import PrintCallback, TrainingHistory
        self.history = TrainingHistory()
        self.callbacks = callbacks if callbacks is not None else (
            [PrintCallback(log_every)] if log_every else []
        )

    def _all_params(self) -> List[Any]:
        params = list(self.model.parameters())
        if self._coef_set is not None:
            params += self._coef_set.raw_parameters()
        return params

    @property
    def coefficients(self) -> dict:
        """Current values of the trainable scalar coefficients (empty if none)."""
        if self._coef_set is None or not self._coef_set.coefficients:
            return {}
        return self._coef_set.floats()

    def field_values(self, name: str, points: Any) -> np.ndarray:
        """Evaluate trainable field ``name`` at ``points`` as a numpy array."""
        if self._coef_set is None or name not in self._coef_set.fields:
            raise KeyError(f"No trainable field named '{name}'.")
        return self._coef_set.field_values_np(name, points)

    def _jax_bind_all(self, tree: Any) -> None:
        self.model.set_jax_params(tree["model"])
        self._coef_set.jax_bind(tree["coef"])

    def _points(self, value: Any, name: str, *, optional: bool = False) -> Optional[np.ndarray]:
        if value is None:
            if optional:
                return None
            raise ValueError(f"{name} is required.")
        array = self._to_numpy(value)
        if array.ndim != 2 or array.shape[1] != self.model.spatial_dim:
            raise ValueError(f"{name} must have shape [N, {self.model.spatial_dim}]; got {array.shape}.")
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name} must contain only finite values.")
        return array

    def _values(self, value: Any, count: int, name: str, *, optional: bool = False) -> Optional[np.ndarray]:
        if value is None:
            if optional:
                return None
            raise ValueError(f"{name} is required.")
        array = self._to_numpy(value)
        expected_shape = (count,) + self.model.field_shape
        if array.shape == (count, self.model.n_components) and len(self.model.field_shape) > 1:
            array = array.reshape(expected_shape)
        elif array.shape == (count,) and self.model.field_shape == (1,):
            array = array[:, None]
        if array.shape != expected_shape or not np.all(np.isfinite(array)):
            raise ValueError(f"{name} must have shape {expected_shape} and contain finite values.")
        return array

    def _to_numpy(self, value: Any) -> np.ndarray:
        if isinstance(value, (np.ndarray, list, tuple)):
            return np.asarray(value)
        return np.asarray(self.backend.to_numpy(value))

    def _energy(self, points: Tensor, weights: Optional[np.ndarray] = None) -> Tensor:
        b = self.backend
        if self._coef_set is not None:
            density = self.energy_density(self.model.model_fn, points, self._coef_set.values(points))
        else:
            density = self.energy_density(self.model.model_fn, points)
        if getattr(density, "ndim", 0) == 2 and density.shape[-1] == 1:
            density = density[..., 0]
        if getattr(density, "ndim", 0) != 1 or density.shape[0] != points.shape[0]:
            raise ValueError("energy_density must return one scalar per input point, shape [N] or [N, 1].")
        if weights is None:
            return self.domain_volume * b.mean(density)
        return (len(self._x) / points.shape[0]) * b.sum(density * b.tensor(weights))

    def _objective(
        self,
        points: Tensor,
        boundary_points: Optional[Tensor] = None,
        boundary_values: Optional[Tensor] = None,
        weights: Optional[np.ndarray] = None,
    ) -> tuple:
        b = self.backend
        energy = self._energy(points, weights)
        if self.boundary_weight and boundary_points is not None:
            prediction = self.model.model_fn(boundary_points)
            boundary = b.mean(b.square(prediction - boundary_values))
        else:
            boundary = b.sum(b.zeros((1,)))
        if self._coef_set is not None:
            prediction = self.model.model_fn(b.tensor(self._dx))
            data = b.mean(b.square(prediction - b.tensor(self._dy)))
            total = energy + self.boundary_weight * boundary + self.data_weight * data
            return total, energy, boundary, data
        return energy + self.boundary_weight * boundary, energy, boundary

    def _train_batch(self, x: np.ndarray, indices: np.ndarray) -> tuple:
        b = self.backend
        points = b.tensor(x[indices])
        if self._weights is None:
            weights = None
        else:
            weights = self._weights[indices]
        bx = b.tensor(self._bx) if self._bx is not None else None
        by = b.tensor(self._by) if self._by is not None else None

        if b.name == "jax":
            import jax
            import optax

            if self._coef_set is not None:
                def objective_all(tree):
                    self._jax_bind_all(tree)
                    return self._objective(points, bx, by, weights)[0]

                loss, grads = jax.value_and_grad(objective_all)(self._jax_all)
                updates, self._opt_state = self._optimizer.update(grads, self._opt_state, self._jax_all)
                self._jax_all = optax.apply_updates(self._jax_all, updates)
                self._jax_bind_all(self._jax_all)
            else:
                # Hold the concrete parameters: ``objective`` rebinds the model to tracers.
                current = self.model._init_params

                def objective(params):
                    self.model.set_jax_params(params)
                    return self._objective(points, bx, by, weights)[0]

                loss, grads = jax.value_and_grad(objective)(current)
                updates, self._opt_state = self._optimizer.update(grads, self._opt_state, current)
                self.model.set_jax_params(optax.apply_updates(current, updates))
            values = self._objective(points, bx, by, weights)
        elif b.name == "tensorflow":
            import tensorflow as tf
            with tf.GradientTape() as tape:
                values = self._objective(points, bx, by, weights)
            b.optimizer_step(self._optimizer, values[0], model=self._tf_holder, tape=tape)
        else:
            values = self._objective(points, bx, by, weights)
            b.optimizer_step(self._optimizer, values[0])
        return tuple(float(np.asarray(b.to_numpy(v)).reshape(-1)[0]) for v in values)

    def evaluate(self) -> float:
        """Evaluate the energy objective on the optional validation set."""
        if self._vx is None:
            raise ValueError("No val_points were supplied.")
        b = self.backend
        values = self._objective(
            b.tensor(self._vx),
            b.tensor(self._vbx) if self._vbx is not None else None,
            b.tensor(self._vby) if self._vby is not None else None,
        )
        return float(np.asarray(b.to_numpy(values[0])).reshape(-1)[0])

    def train(
        self,
        epochs: int,
        *,
        save_path: Optional[Union[str, Path]] = None,
    ) -> Any:
        """Optimize the energy; optionally save the trained model to an NPZ checkpoint."""
        if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs < 1:
            raise ValueError("epochs must be an integer >= 1.")
        self._stop_flag = False
        self._t0 = time.perf_counter()
        for callback in self.callbacks:
            callback.on_train_begin(self)
        try:
            count = len(self._x)
            batch_size = self.batch_size or count
            for epoch in range(epochs):
                if self._stop_flag:
                    break
                order = self._rng.permutation(count)
                batches = [order[start:start + batch_size] for start in range(0, count, batch_size)]
                batch_metrics = np.asarray([
                    self._train_batch(self._x, batch) for batch in batches
                ])
                batch_sizes = np.asarray([len(batch) for batch in batches], dtype=float)
                metrics = np.average(batch_metrics, axis=0, weights=batch_sizes)
                val = self.evaluate() if self._vx is not None else None
                step = self._step_count
                elapsed = time.perf_counter() - self._t0
                values = list(map(float, metrics))
                total = values[0]
                terms = {"energy": values[1], "boundary": values[2]}
                if self._coef_set is not None:
                    terms["data"] = values[3]
                self.history.record(
                    step, total, terms, self.lr, elapsed, val=val,
                    coefficients=self.coefficients,
                )
                self._step_count += 1
                for callback in self.callbacks:
                    callback.on_epoch_end(self, step, total, terms)
        finally:
            for callback in self.callbacks:
                callback.on_train_end(self)
        if save_path is not None:
            from physresearch.trainer import _checkpoint_base_path
            self.save_checkpoint(_checkpoint_base_path(save_path))
        return self.history

    def save_checkpoint(self, path: str) -> None:
        """Save model parameters and training history to a portable NPZ file."""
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
        for name, values in self.history.coefficients.items():
            arrays[f"history::coef::{name}"] = np.asarray(values)
        if self._coef_set is not None:
            arrays.update(self._coef_set.state_arrays())
        if self.history.val_loss:
            arrays["history::val_loss"] = np.asarray(self.history.val_loss)
        np.savez(path, **arrays)


__all__ = [
    "DeepRitz", "DeepRitzTrainer", "build_deep_ritz", "field_jacobian",
    "poisson_energy_density",
]