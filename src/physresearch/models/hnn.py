"""Hamiltonian Neural Networks for learning conservative dynamics.

An HNN represents a scalar Hamiltonian ``H(q, p)`` and obtains the vector
field by differentiating it:

    q_dot =  dH/dp,       p_dot = -dH/dq.

States use the canonical ordering ``[q_1, ..., q_d, p_1, ..., p_d]``. The
model's ``forward``/``hamiltonian`` methods return energy, while ``model_fn``
returns the canonical vector field so it can be trained by ``Trainer`` with
paired ``data_points`` and ``data_values``.
"""
from __future__ import annotations

from math import prod
from typing import Any, Optional, Sequence, Tuple, Union

from physresearch.backends.base import AbstractBackend, Tensor
from physresearch.models.pinn import PINN


class HNN(PINN):
    """Scalar-energy neural network with its Hamiltonian vector field.

    Parameters
    ----------
    backend : PhysResearch backend.
    layer_sizes : MLP sizes. Input width must be ``2 * dim`` and output
        width must be one.
    activation : hidden-layer activation.
    use_residual : use residual connections when supported by the backend.
    diff_mode : autodiff mode for ``dH/dz`` (defaults to reverse mode).

    Notes
    -----
    ``Trainer`` fits the vector field from state/derivative pairs by passing
    these states as ``data_points`` and measured ``[q_dot, p_dot]`` values as
    ``data_values``. This requires no PDE residual or collocation points.
    """

    arch = "hnn"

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
        if len(sizes) < 2:
            raise ValueError("HNN: layer_sizes must contain input and output widths.")
        if any(not isinstance(size, int) or isinstance(size, bool) for size in sizes):
            raise ValueError("HNN: layer_sizes must contain integers.")
        if any(size <= 0 for size in sizes):
            raise ValueError("HNN: layer_sizes must contain positive widths.")
        if sizes[0] % 2:
            raise ValueError("HNN: input width must be even for canonical [q, p] states.")
        if sizes[-1] != 1:
            raise ValueError("HNN: the network must output one scalar Hamiltonian value.")
        if diff_mode not in {"reverse", "forward"}:
            raise ValueError("HNN: diff_mode must be 'reverse' or 'forward'.")
        self.dim = sizes[0] // 2
        self.diff_mode = diff_mode
        super().__init__(
            backend,
            sizes,
            activation=activation,
            use_residual=use_residual,
            dtype=dtype,
        )

    def hamiltonian(self, states: Tensor) -> Tensor:
        """Evaluate ``H``; returns shape ``[..., 1]`` through ``forward``."""
        self._check_states(states)
        return self.forward(states)

    def _check_states(self, states: Tensor) -> None:
        if getattr(states, "ndim", 0) < 1 or int(states.shape[-1]) != 2 * self.dim:
            raise ValueError(
                f"HNN(dim={self.dim}) expects states with last axis {2 * self.dim} "
                f"in [q, p] order; got shape {tuple(states.shape)}."
            )

    def vector_field(self, states: Tensor) -> Tensor:
        """Return canonical Hamiltonian dynamics ``[dH/dp, -dH/dq]``.

        This method expects a batch ``[N, 2 * dim]``. For JAX, the scalar
        energy gradient is vmapped over samples because ``jax.grad`` requires
        a scalar output. Other backends compute the gradient of the summed
        batch energies; the pointwise MLP has no cross-sample operations, so
        this yields the same per-state gradients.
        """
        self._check_states(states)
        if getattr(states, "ndim", 0) != 2:
            raise ValueError("HNN.vector_field expects a rank-2 batch [N, 2 * dim].")

        if self.backend.name == "jax":
            grad_one = self.backend.grad(
                lambda state: self.forward(state[None, :])[0, 0],
                mode=self.diff_mode,
            )
            d_h_dz = self.backend.vmap(grad_one)(states)
        else:
            d_h_dz = self.backend.grad(
                lambda batch: self.forward(batch)[..., 0],
                mode=self.diff_mode,
            )(states)

        q_dot = d_h_dz[..., self.dim:]
        p_dot = -d_h_dz[..., :self.dim]
        return self.backend.concatenate([q_dot, p_dot], axis=-1)

    @property
    def model_fn(self):
        """Vector-field callable consumed by the shared supervised Trainer."""
        return self.vector_field


def build_hnn(
    backend: AbstractBackend,
    dim: Optional[int] = None,
    hidden_sizes: Sequence[int] = (128, 128, 128),
    *,
    layer_sizes: Optional[Sequence[int]] = None,
    activation: str = "tanh",
    use_residual: bool = False,
    diff_mode: str = "reverse",
    dtype: Optional[Any] = None,
) -> HNN:
    """Build an HNN from its phase-space dimension or a configured MLP.

    ``layer_sizes`` may be taken directly from ``config.model.layer_sizes``
    when using ``ProblemSpec(model_arch="hnn", pde_name="hamiltonian", ...)``.
    """
    if layer_sizes is None:
        if dim is None or not isinstance(dim, int) or isinstance(dim, bool) or dim <= 0:
            raise ValueError("build_hnn requires a positive phase-space dim or explicit layer_sizes.")
        hidden = tuple(hidden_sizes)
        if any(not isinstance(size, int) or isinstance(size, bool) or size <= 0 for size in hidden):
            raise ValueError("build_hnn hidden_sizes must contain positive integers.")
        layer_sizes = (2 * dim,) + hidden + (1,)
    else:
        layer_sizes = tuple(layer_sizes)
        if not layer_sizes:
            raise ValueError("build_hnn layer_sizes cannot be empty.")
        if dim is not None and layer_sizes[0] != 2 * dim:
            raise ValueError("build_hnn: layer_sizes input width must equal 2 * dim.")

    return HNN(
        backend,
        layer_sizes,
        activation=activation,
        use_residual=use_residual,
        diff_mode=diff_mode,
        dtype=dtype,
    )


def pack_field_phase_space(
    backend: AbstractBackend,
    field: Tensor,
    conjugate_momentum: Tensor,
) -> Tensor:
    """Flatten a semidiscrete field and momentum into canonical ``[q, p]``.

    Inputs have shape ``[N, *field_shape]``. The output is ``[N, 2M]`` with
    all field degrees of freedom first, followed by all conjugate momenta,
    matching :class:`HNN` and :class:`SympNet` state ordering. Spatial
    derivatives and quadrature weights belong in the user's discretized
    Hamiltonian/action; this helper only packs degrees of freedom.
    """
    if getattr(field, "ndim", 0) < 2 or getattr(conjugate_momentum, "ndim", 0) != field.ndim:
        raise ValueError("field and conjugate_momentum must have matching [N, *field_shape] ranks.")
    if tuple(field.shape) != tuple(conjugate_momentum.shape):
        raise ValueError("field and conjugate_momentum must have identical shapes.")
    batch = field.shape[0]
    dofs = prod(field.shape[1:])
    q = backend.reshape(field, (batch, dofs))
    p = backend.reshape(conjugate_momentum, (batch, dofs))
    return backend.concatenate([q, p], axis=-1)


def unpack_field_phase_space(
    backend: AbstractBackend,
    states: Tensor,
    field_shape: Union[int, Sequence[int]],
) -> Tuple[Tensor, Tensor]:
    """Restore flattened canonical states to ``(field, momentum)`` arrays."""
    if isinstance(field_shape, bool):
        raise ValueError("field_shape must contain positive integer dimensions.")
    shape = (field_shape,) if isinstance(field_shape, int) and not isinstance(field_shape, bool) else tuple(field_shape)
    if not shape or any(not isinstance(size, int) or isinstance(size, bool) or size <= 0 for size in shape):
        raise ValueError("field_shape must contain positive integer dimensions.")
    dofs = prod(shape)
    if getattr(states, "ndim", 0) != 2 or states.shape[-1] != 2 * dofs:
        raise ValueError(f"states must have shape [N, {2 * dofs}] for field_shape={shape}.")
    field = backend.reshape(states[:, :dofs], (states.shape[0],) + shape)
    momentum = backend.reshape(states[:, dofs:], (states.shape[0],) + shape)
    return field, momentum


__all__ = ["HNN", "build_hnn", "pack_field_phase_space", "unpack_field_phase_space"]