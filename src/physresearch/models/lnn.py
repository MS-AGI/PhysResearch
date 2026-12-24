"""Lagrangian Neural Networks for learning second-order mechanics.

An LNN learns a scalar ``L(q, q_dot)``. Its acceleration is obtained from
the Euler-Lagrange equations by solving

    (d^2 L / d q_dot^2) q_ddot = dL/dq - (d^2 L / d q_dot d q) q_dot.

Inputs use ``[q, q_dot]`` ordering, optionally followed by explicit time
``t`` for nonautonomous Lagrangians. ``model_fn`` returns ``q_ddot`` so the
model can use the shared supervised ``Trainer`` with acceleration labels.
"""
from __future__ import annotations

from math import prod
from typing import Any, Callable, Optional, Sequence, Tuple, Union

from physresearch.backends.base import AbstractBackend, Tensor
from physresearch.models.deep_ritz import DeepRitz
from physresearch.models.pinn import PINN


class LNN(PINN):
    """Scalar Lagrangian network with Euler-Lagrange acceleration output.

    ``layer_sizes`` must begin with either ``2 * dim`` inputs ordered as
    ``[q, q_dot]`` or ``2 * dim + 1`` inputs ordered as ``[q, q_dot, t]``,
    and end in one scalar Lagrangian value. The Hessian with respect to
    generalized velocities must be nonsingular in the region of interest;
    this is the regularity condition for solving the equations of motion for
    acceleration.
    """

    arch = "lnn"

    def __init__(
        self,
        backend: AbstractBackend,
        layer_sizes: Sequence[int],
        activation: str = "tanh",
        *,
        use_residual: bool = False,
        diff_mode: str = "reverse",
        dtype: Optional[Any] = None,
    ) -> None:
        sizes = tuple(layer_sizes)
        if len(sizes) < 2 or any(
            not isinstance(size, int) or isinstance(size, bool) or size <= 0
            for size in sizes
        ):
            raise ValueError("LNN: layer_sizes must contain positive integer widths.")
        if sizes[0] % 2:
            if sizes[0] < 3:
                raise ValueError("LNN: timed inputs require [q, q_dot, t] and at least one q coordinate.")
            self.time_dependent = True
            self.dim = (sizes[0] - 1) // 2
        else:
            self.time_dependent = False
            self.dim = sizes[0] // 2
        if sizes[-1] != 1:
            raise ValueError("LNN: the network must output one scalar Lagrangian value.")
        if diff_mode != "reverse":
            raise ValueError("LNN currently requires diff_mode='reverse' for Euler-Lagrange Hessians.")
        self.diff_mode = diff_mode
        super().__init__(
            backend,
            sizes,
            activation=activation,
            use_residual=use_residual,
            dtype=dtype,
        )

    def _check_states(self, states: Tensor) -> None:
        expected = 2 * self.dim + int(self.time_dependent)
        if getattr(states, "ndim", 0) != 2 or int(states.shape[-1]) != expected:
            raise ValueError(
                f"LNN(dim={self.dim}) expects a rank-2 batch [N, {expected}] "
                f"in [q, q_dot{', t' if self.time_dependent else ''}] order; "
                f"got shape {tuple(states.shape)}."
            )

    def lagrangian(self, states: Tensor) -> Tensor:
        """Evaluate ``L(q, q_dot[, t])``; returns shape ``[N, 1]``."""
        self._check_states(states)
        return self.forward(states)

    def acceleration(self, states: Tensor) -> Tensor:
        """Compute ``q_ddot`` from the Euler-Lagrange equations per sample."""
        self._check_states(states)
        b, d = self.backend, self.dim

        if b.name == "jax":
            grad_one = b.grad(
                lambda state: self.forward(state[None, :])[0, 0],
            )
            d_l = b.vmap(grad_one)(states)
            hessian = b.vmap(
                lambda state: b.hessian(
                    lambda point: self.forward(point[None, :])[0, 0], state,
                )
            )(states)
        else:
            d_l = b.grad(lambda batch: self.forward(batch)[..., 0])(states)
            velocity_gradient = lambda batch: b.grad(
                lambda points: self.forward(points)[..., 0],
            )(batch)[..., d:]
            hessian_rows = [
                b.grad(
                    lambda batch, index=index: velocity_gradient(batch)[:, index],
                )(states)
                for index in range(d)
            ]
            velocity_hessian_rows = b.stack(hessian_rows, axis=1)

        q_dot = states[:, d:2 * d]
        if b.name == "jax":
            mixed = hessian[:, d:2 * d, :d]
            mass = hessian[:, d:2 * d, d:2 * d]
        else:
            mixed = velocity_hessian_rows[..., :d]
            mass = velocity_hessian_rows[..., d:2 * d]

        rhs = d_l[:, :d] - b.einsum("nij,nj->ni", mixed, q_dot)
        if self.time_dependent:
            time_mixed = (
                hessian[:, d:2 * d, 2 * d]
                if b.name == "jax"
                else velocity_hessian_rows[..., 2 * d]
            )
            rhs = rhs - time_mixed
        return b.solve(mass, rhs)

    @property
    def model_fn(self):
        """Acceleration callable consumed by the shared supervised Trainer."""
        return self.acceleration


def build_lnn(
    backend: AbstractBackend,
    dim: Optional[int] = None,
    hidden_sizes: Sequence[int] = (128, 128, 128),
    *,
    layer_sizes: Optional[Sequence[int]] = None,
    activation: str = "tanh",
    use_residual: bool = False,
    diff_mode: str = "reverse",
    time_dependent: Optional[bool] = None,
    dtype: Optional[Any] = None,
) -> LNN:
    """Build an LNN from its number of generalized coordinates.

    ``layer_sizes`` can be taken from
    ``config.model.layer_sizes`` when using
    ``ProblemSpec(pde_name='lagrangian', model_arch='lnn', ...)``.
    """
    if time_dependent is not None and not isinstance(time_dependent, bool):
        raise ValueError("build_lnn time_dependent must be a bool or None.")
    if layer_sizes is None:
        if dim is None or not isinstance(dim, int) or isinstance(dim, bool) or dim <= 0:
            raise ValueError("build_lnn requires a positive dim or explicit layer_sizes.")
        hidden = tuple(hidden_sizes)
        if any(not isinstance(size, int) or isinstance(size, bool) or size <= 0 for size in hidden):
            raise ValueError("build_lnn hidden_sizes must contain positive integers.")
        input_dim = 2 * dim + int(bool(time_dependent))
        layer_sizes = (input_dim,) + hidden + (1,)
    else:
        layer_sizes = tuple(layer_sizes)
        if not layer_sizes:
            raise ValueError("build_lnn layer_sizes cannot be empty.")
        if dim is not None:
            if layer_sizes[0] not in {2 * dim, 2 * dim + 1}:
                raise ValueError("build_lnn: layer_sizes input width must equal 2 * dim or 2 * dim + 1.")
            if time_dependent is not None and layer_sizes[0] != 2 * dim + int(time_dependent):
                raise ValueError("build_lnn: layer_sizes input width conflicts with time_dependent.")
        elif time_dependent is not None and bool(time_dependent) != (layer_sizes[0] % 2 == 1):
            raise ValueError("build_lnn: input width conflicts with time_dependent.")

    return LNN(
        backend,
        layer_sizes,
        activation=activation,
        use_residual=use_residual,
        diff_mode=diff_mode,
        dtype=dtype,
    )


class LagrangianFieldNetwork(DeepRitz):
    """Coordinate-to-field network for field-theory Euler-Lagrange systems.

    Unlike :class:`LNN`, which maps finite-dimensional generalized
    coordinates to accelerations, this model maps spacetime coordinates to
    a structured field. Pair it with :class:`LagrangianFieldResidual` and
    the residual-based ``Trainer``.
    """

    arch = "field_lnn"


class LagrangianFieldResidual:
    r"""Euler-Lagrange residual from a user-supplied first-order density.

    The callback has signature ``density(field, field_gradient, coords)``:
    ``field`` is ``[N, *field_shape]``, ``field_gradient`` is flattened to
    ``[N, n_components, coordinate_dim]``, and ``coords`` is ``[N, D]``.
    It returns one Lagrangian-density value per point. The residual is

    .. math::
       \partial \mathcal{L}/\partial \phi_a -
       \partial_\mu(\partial \mathcal{L}/\partial(\partial_\mu\phi_a))=0.

    This supports arbitrary real output shapes, including packed complex
    spinors and symmetric-tensor components. The density must be first-order
    in field derivatives; encode the metric, measure, and any constraints in
    the callback or field parameterization.
    """

    def __init__(
        self,
        backend: AbstractBackend,
        density: Callable[[Tensor, Tensor, Tensor], Tensor],
    ) -> None:
        if not callable(density):
            raise TypeError("LagrangianFieldResidual density must be callable.")
        self.backend = backend
        self.density = density

    def _jacobian(
        self, model_fn: Callable[[Tensor], Tensor], points: Tensor,
    ) -> Tuple[Tensor, Tensor, Tuple[int, ...]]:
        b = self.backend
        field = model_fn(points)
        shape = tuple(field.shape[1:])
        components = prod(shape) if shape else 1
        flat = b.reshape(field, (points.shape[0], components))
        if b.name == "jax":
            jac = b.vmap(lambda point: b.jacobian(
                lambda coordinate: b.reshape(model_fn(coordinate[None, :]), (components,)),
                point,
            ))(points)
        else:
            rows = [
                b.grad(
                    lambda batch, index=index: b.reshape(
                        model_fn(batch), (batch.shape[0], components),
                    )[:, index]
                )(points)
                for index in range(components)
            ]
            jac = b.stack(rows, axis=1)
        return flat, jac, shape

    def _density_batch(self, flat_field: Tensor, gradient: Tensor, points: Tensor, shape: Tuple[int, ...]) -> Tensor:
        field = self.backend.reshape(flat_field, (points.shape[0],) + shape)
        density = self.density(field, gradient, points)
        if getattr(density, "ndim", 0) == 2 and density.shape[-1] == 1:
            density = density[..., 0]
        if getattr(density, "ndim", 0) != 1 or density.shape[0] != points.shape[0]:
            raise ValueError("Lagrangian density must return one scalar per point, shape [N] or [N, 1].")
        return density

    def _partials(
        self, flat_field: Tensor, gradient: Tensor, points: Tensor, shape: Tuple[int, ...],
    ) -> Tuple[Tensor, Tensor]:
        b = self.backend
        if b.name == "jax":
            def partial_one(phi, dphi, point):
                phi_batch = phi[None, :]
                grad_batch = dphi[None, :, :]
                point_batch = point[None, :]
                d_l_dphi = b.grad(
                    lambda candidate: self._density_batch(
                        candidate[None, :], grad_batch, point_batch, shape,
                    )[0]
                )(phi)
                d_l_dgrad = b.grad(
                    lambda candidate: self._density_batch(
                        phi_batch, candidate[None, :, :], point_batch, shape,
                    )[0]
                )(dphi)
                return d_l_dphi, d_l_dgrad

            return b.vmap(partial_one)(flat_field, gradient, points)

        d_l_dphi = b.grad(
            lambda candidate: self._density_batch(candidate, gradient, points, shape)
        )(flat_field)
        d_l_dgrad = b.grad(
            lambda candidate: self._density_batch(flat_field, candidate, points, shape)
        )(gradient)
        return d_l_dphi, d_l_dgrad

    def _momentum(self, model_fn: Callable[[Tensor], Tensor], points: Tensor) -> Tensor:
        flat, gradient, shape = self._jacobian(model_fn, points)
        _, momentum = self._partials(flat, gradient, points, shape)
        return momentum

    def __call__(self, model_fn: Callable[[Tensor], Tensor], points: Tensor) -> Tensor:
        b = self.backend
        if getattr(points, "ndim", 0) != 2:
            raise ValueError("LagrangianFieldResidual expects coordinates with shape [N, D].")
        flat, field_gradient, shape = self._jacobian(model_fn, points)
        d_l_dfield, _ = self._partials(flat, field_gradient, points, shape)
        components, coordinate_dim = flat.shape[1], points.shape[1]

        if b.name == "jax":
            def momentum_one(point):
                value = self._momentum(model_fn, point[None, :])[0]
                return b.reshape(value, (components * coordinate_dim,))

            momentum_jac = b.vmap(lambda point: b.jacobian(momentum_one, point))(points)
            momentum_jac = b.reshape(
                momentum_jac,
                (points.shape[0], components, coordinate_dim, coordinate_dim),
            )
        else:
            momentum_rows = [
                b.grad(
                    lambda batch, index=index: b.reshape(
                        self._momentum(model_fn, batch),
                        (batch.shape[0], components * coordinate_dim),
                    )[:, index]
                )(points)
                for index in range(components * coordinate_dim)
            ]
            momentum_jac = b.reshape(
                b.stack(momentum_rows, axis=1),
                (points.shape[0], components, coordinate_dim, coordinate_dim),
            )

        divergence = b.zeros((points.shape[0], components))
        for axis in range(coordinate_dim):
            divergence = divergence + momentum_jac[:, :, axis, axis]
        residual = d_l_dfield - divergence
        return b.reshape(residual, (points.shape[0],) + shape)


def build_field_lnn(
    backend: AbstractBackend,
    coordinate_dim: int,
    field_shape: Union[int, Sequence[int]],
    hidden_sizes: Sequence[int] = (128, 128, 128),
    *,
    layer_sizes: Optional[Sequence[int]] = None,
    activation: str = "tanh",
    use_residual: bool = False,
) -> LagrangianFieldNetwork:
    """Build a coordinate-to-field LNN for a first-order action density."""
    if isinstance(field_shape, bool):
        raise ValueError("build_field_lnn field_shape must contain positive integer dimensions.")
    shape = (
        (field_shape,) if isinstance(field_shape, int) and not isinstance(field_shape, bool)
        else tuple(field_shape)
    )
    if not shape or any(not isinstance(size, int) or isinstance(size, bool) or size <= 0 for size in shape):
        raise ValueError("build_field_lnn field_shape must contain positive integer dimensions.")
    if not isinstance(coordinate_dim, int) or isinstance(coordinate_dim, bool) or coordinate_dim <= 0:
        raise ValueError("build_field_lnn coordinate_dim must be a positive integer.")
    if layer_sizes is None:
        hidden = tuple(hidden_sizes)
        if any(not isinstance(size, int) or isinstance(size, bool) or size <= 0 for size in hidden):
            raise ValueError("build_field_lnn hidden_sizes must contain positive integers.")
        layer_sizes = (coordinate_dim,) + hidden + (prod(shape),)
    else:
        layer_sizes = tuple(layer_sizes)
        if len(layer_sizes) < 2 or layer_sizes[0] != coordinate_dim:
            raise ValueError("build_field_lnn layer_sizes must begin with coordinate_dim.")
        if layer_sizes[-1] != prod(shape):
            raise ValueError("build_field_lnn output width must equal the product of field_shape.")
    return LagrangianFieldNetwork(
        backend,
        layer_sizes,
        field_shape=shape,
        activation=activation,
        use_residual=use_residual,
    )


__all__ = [
    "LNN", "build_lnn", "LagrangianFieldNetwork", "LagrangianFieldResidual",
    "build_field_lnn",
]
