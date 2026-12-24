"""
physresearch/trainer.py

Unified, backend-agnostic training engine for PhysResearch.

Responsibilities
----------------
* Consumes a RuntimeConfig emitted by AutoOptimizer (or a manually-built one).
* Orchestrates the full training loop: Adam warm-up → optional L-BFGS fine-tune.
* Implements Residual-Adaptive Refinement (RAR) collocation resampling.
* Supports learning-rate scheduling (cosine, step, exponential).
* Gradient clipping (backend-agnostic).
* Checkpoint save/restore (numpy-serialised, framework-independent).
* Structured history logging with per-term loss tracking.
* TensorFlow GradientTape context management is handled transparently.
* JAX functional-update pattern is encapsulated behind a common step API.

Design constraints
------------------
* Zero .detach() calls — graphs stay alive for higher-order AD.
* No Python control flow over tensor values (no if tensor > 0).
* Every mutation path (param updates, LR changes) goes through backend
  primitives so the Trainer is backend-agnostic up to the optimizer_step shim.
"""
from __future__ import annotations

import math
import os
import tempfile
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from physresearch.backends.base import AbstractBackend, Tensor
from physresearch.core.auto_optimizer import (
    AutoOptimizer,
    DomainSpec,
    RuntimeConfig,
    _uniform_sample,
    _no_grad_context,
)
from physresearch.core.losses import (
    WeightedLossComposite,
    causal_weighted_loss,
    data_loss,
    mse_loss,
    dirichlet_loss,
    neumann_loss,
    robin_loss,
    periodic_loss,
)
from physresearch.core.inverse import (
    CoefficientSet,
    InverseResidual,
    TrainableCoefficient,
    TrainableField,
)
from physresearch.core.pde_residual import build_residual, MixedResidual, PDEResidual
from physresearch.geometry import BoundaryConditionSet, Geometry
from physresearch.hardware import apply_runtime_settings
# Single seeding implementation lives in physresearch.utils; re-exported here so
# ``from physresearch.trainer import set_global_seed`` keeps working.
from physresearch.utils import (
    JSONLogger,
    combine_gradients,
    compute_metrics,
    grid_loss,
    set_global_seed,
    suggest_lr,
)
from physresearch._rng import resolve_rng


def _checkpoint_base_path(path: Union[str, Path]) -> str:
    checkpoint_path = Path(path)
    if checkpoint_path.suffix.lower() == ".npz":
        checkpoint_path = checkpoint_path.with_suffix("")
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    return str(checkpoint_path)


def _atomic_savez(path: Union[str, Path], **arrays: Any) -> None:
    """Write an ``.npz`` archive atomically.

    The archive is written to a temporary file in the destination directory
    and moved into place with ``os.replace``, so a crash or kill mid-write
    leaves either the previous complete file or the new complete file --
    never a truncated checkpoint.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.stem + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            np.savez(fh, **arrays)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:  # pragma: no cover - fsync unsupported on some FS
                pass
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


# ---------------------------------------------------------------------------
# Training history
# ---------------------------------------------------------------------------

@dataclass
class TrainingHistory:
    """Structured record of every logged training step."""
    steps:       List[int]            = field(default_factory=list)
    total_loss:  List[float]          = field(default_factory=list)
    terms:       Dict[str, List[float]] = field(default_factory=dict)
    lr:          List[float]          = field(default_factory=list)
    wall_time:   List[float]          = field(default_factory=list)
    # Populated if validation points provided
    val_loss:    List[float]          = field(default_factory=list)
    # Per-step physical values of trainable scalar coefficients (inverse problems)
    coefficients: Dict[str, List[float]] = field(default_factory=dict)

    def record(
        self,
        step: int,
        total: float,
        breakdown: Dict[str, float],
        lr: float,
        t: float,
        val: Optional[float] = None,
        coefficients: Optional[Dict[str, float]] = None,
    ) -> None:
        self.steps.append(step)
        self.total_loss.append(total)
        self.lr.append(lr)
        self.wall_time.append(t)
        for k, v in breakdown.items():
            self.terms.setdefault(k, []).append(v)
        if val is not None:
            self.val_loss.append(val)
        if coefficients:
            for k, v in coefficients.items():
                self.coefficients.setdefault(k, []).append(float(v))

    def as_dict(self) -> Dict[str, Any]:
        return {
            "steps":      self.steps,
            "total_loss": self.total_loss,
            "terms":      self.terms,
            "lr":         self.lr,
            "wall_time":  self.wall_time,
            "val_loss":   self.val_loss,
            "coefficients": self.coefficients,
        }

    def save_npz(self, path: str) -> None:
        arrays: Dict[str, np.ndarray] = {
            "steps":      np.array(self.steps),
            "total_loss": np.array(self.total_loss),
            "lr":         np.array(self.lr),
            "wall_time":  np.array(self.wall_time),
        }
        for k, v in self.terms.items():
            arrays[f"term_{k}"] = np.array(v)
        if self.val_loss:
            arrays["val_loss"] = np.array(self.val_loss)
        for k, v in self.coefficients.items():
            arrays[f"coef_{k}"] = np.array(v)
        _atomic_savez(path if str(path).endswith('.npz') else str(path) + '.npz', **arrays)


# ---------------------------------------------------------------------------
# Callback protocol
# ---------------------------------------------------------------------------

class Callback:
    """
    Base callback. Override any hook you need.
    All hooks receive the Trainer instance so they can inspect any state.
    """
    def on_train_begin(self, trainer: "Trainer") -> None:
        pass

    def on_epoch_end(
        self,
        trainer: "Trainer",
        step: int,
        loss: float,
        breakdown: Dict[str, float],
    ) -> None:
        pass

    def on_lbfgs_begin(self, trainer: "Trainer") -> None:
        pass

    def on_train_end(self, trainer: "Trainer") -> None:
        pass

    def on_rar_step(self, trainer: "Trainer", step: int) -> None:
        pass


class EarlyStoppingCallback(Callback):
    """Stop training when the monitored quantity stops improving.

    Parameters
    ----------
    patience     : log intervals without improvement before stopping.
    min_delta    : minimum decrease that counts as an improvement.
    monitor      : ``"loss"`` (training loss, default) or ``"val_loss"``
                   (latest validation loss; steps without one are skipped).
    restore_best : on stop / train end, reload the parameters from the best
                   monitored step (in-memory snapshot, no disk I/O).
    """

    def __init__(
        self,
        patience: int = 20,
        min_delta: float = 1e-8,
        *,
        monitor: str = "loss",
        restore_best: bool = False,
    ) -> None:
        if monitor not in ("loss", "val_loss"):
            raise ValueError("EarlyStoppingCallback: monitor must be 'loss' or 'val_loss'.")
        self.patience     = patience
        self.min_delta    = min_delta
        self.monitor      = monitor
        self.restore_best = restore_best
        self._best        = float("inf")
        self._best_step: Optional[int] = None
        self._best_state: Optional[Dict[str, np.ndarray]] = None
        self._no_improve  = 0
        self._seen_val    = 0

    def on_train_begin(self, trainer):
        self._best, self._best_step, self._best_state = float("inf"), None, None
        self._no_improve = 0
        self._seen_val = 0

    def on_epoch_end(self, trainer, step, loss, breakdown):
        if self.monitor == "val_loss":
            hist = getattr(trainer, "history", None)
            if hist is None or not hist.val_loss or hist.steps[-1:] != [step] or \
                    len(hist.val_loss) == self._seen_val:
                return
            self._seen_val = len(hist.val_loss)
            value = hist.val_loss[-1]
        else:
            value = loss
        if not math.isfinite(value):
            return
        if self._best - value > self.min_delta:
            self._best       = value
            self._best_step  = step
            self._no_improve = 0
            if self.restore_best and hasattr(trainer, "_snapshot_state"):
                self._best_state = trainer._snapshot_state()
        else:
            self._no_improve += 1
        if self._no_improve >= self.patience:
            trainer._stop_flag = True

    def on_train_end(self, trainer):
        if self.restore_best and self._best_state is not None:
            trainer._restore_state(self._best_state)


class CheckpointCallback(Callback):
    """Save model parameters to disk every ``every`` steps.

    Parameters
    ----------
    directory : output directory (created if missing).
    every     : save interval in steps.
    keep_last : if set, keep only the newest ``keep_last`` periodic
                checkpoints (``best.npz`` is never pruned).
    save_best : also keep ``best.npz``, rewritten whenever the training
                loss reaches a new minimum.
    """

    def __init__(
        self,
        directory: str,
        every: int = 1000,
        *,
        keep_last: Optional[int] = None,
        save_best: bool = False,
    ) -> None:
        if keep_last is not None and keep_last < 1:
            raise ValueError("CheckpointCallback: keep_last must be >= 1 or None.")
        self.directory = Path(directory)
        self.every     = every
        self.keep_last = keep_last
        self.save_best = save_best
        self._best     = float("inf")
        self._saved: List[Path] = []
        self.directory.mkdir(parents=True, exist_ok=True)

    def on_epoch_end(self, trainer, step, loss, breakdown):
        if step % self.every == 0:
            base = self.directory / f"ckpt_step{step:07d}"
            trainer.save_checkpoint(str(base))
            self._saved.append(base.with_suffix(".npz"))
            if self.keep_last is not None:
                while len(self._saved) > self.keep_last:
                    old = self._saved.pop(0)
                    try:
                        old.unlink()
                    except FileNotFoundError:
                        pass
        if self.save_best and math.isfinite(loss) and loss < self._best:
            self._best = loss
            trainer.save_checkpoint(str(self.directory / "best"))


class PrintCallback(Callback):
    """Formatted console output at each log step."""

    def __init__(self, every: int = 100) -> None:
        self.every = every
        self._t0   = time.perf_counter()

    def on_train_begin(self, trainer):
        self._t0 = time.perf_counter()
        print(f"\n{'─'*70}")
        print(f"  PhysResearch Trainer  |  backend={trainer.backend.name}  "
              f"|  device={trainer.backend.default_device()}")
        print(f"{'─'*70}")

    def on_epoch_end(self, trainer, step, loss, breakdown):
        if step % self.every == 0:
            elapsed  = time.perf_counter() - self._t0
            terms_str = "  ".join(
                f"{k}={v:.3e}" for k, v in breakdown.items()
            )
            lr_now = trainer.history.lr[-1] if trainer.history.lr else 0.0
            print(
                f"  step {step:>7d}  |  loss={loss:.4e}  |  "
                f"lr={lr_now:.2e}  |  {terms_str}  |  {elapsed:.1f}s"
            )

    def on_lbfgs_begin(self, trainer):
        print(f"\n{'─'*70}")
        print("  Switching to L-BFGS fine-tuning phase …")
        print(f"{'─'*70}")

    def on_train_end(self, trainer):
        elapsed = time.perf_counter() - self._t0
        best    = min(trainer.history.total_loss) if trainer.history.total_loss else float("nan")
        print(f"\n{'─'*70}")
        print(f"  Training complete  |  best_loss={best:.4e}  |  elapsed={elapsed:.1f}s")
        print(f"{'─'*70}\n")


# ---------------------------------------------------------------------------
# Backend-specific gradient-clip shim
# ---------------------------------------------------------------------------

class JSONLoggerCallback(Callback):
    """Append one JSON-Lines record per ``every`` steps (loss, lr, per-term values)
    using :class:`physresearch.utils.JSONLogger`. The file is closed when training ends."""

    def __init__(self, path: Union[str, Path], every: int = 1, overwrite: bool = True) -> None:
        self.path = str(path)
        self.every = max(1, int(every))
        self.overwrite = overwrite
        self._logger: Optional[JSONLogger] = None

    def on_train_begin(self, trainer):
        if self._logger is None:
            self._logger = JSONLogger(self.path, overwrite=self.overwrite)

    def on_epoch_end(self, trainer, step, loss, breakdown):
        if self._logger is None or step % self.every != 0:
            return
        lr = trainer.history.lr[-1] if trainer.history.lr else None
        self._logger.log(
            step=int(step), loss=float(loss), lr=lr,
            **{f"term_{k}": float(v) for k, v in breakdown.items()},
        )

    def on_train_end(self, trainer):
        if self._logger is not None:
            self._logger.close()
            self._logger = None


def _clip_gradients(
    backend: AbstractBackend,
    params: List[Tensor],
    max_norm: float,
) -> None:
    """
    In-place gradient clipping for PyTorch (only backend that accumulates
    gradients on the parameter objects themselves).
    JAX / TF handle gradients functionally; clipping is done before the
    optimizer update step in those paths.
    """
    if backend.name in ("torch", "paddle"):
        # Both are eager frameworks that accumulate gradients directly
        # on the parameter objects (unlike JAX/TF's functional grad
        # pytrees), so both clip the same way.
        if backend.name == "torch":
            import torch
            torch.nn.utils.clip_grad_norm_(params, max_norm)
        else:
            import paddle
            paddle.nn.utils.clip_grad_norm_(params, max_norm)


def _clip_grad_dict(
    backend: AbstractBackend,
    grads: Any,
    max_norm: float,
) -> Any:
    """
    Clip a gradient pytree by global norm. Used for JAX and TensorFlow
    functional update paths.

    JAX (Flax-style) params/grads are a genuinely *nested* pytree —
    typically ``{"Dense_0": {"bias": ..., "kernel": ...}, "Dense_1": {...},
    ...}`` — not a flat dict of leaf tensors. A single level of
    ``dict.values()`` flattening only reaches the per-layer sub-dicts, not
    the actual tensors inside them, so ``backend.square()`` was being
    called on a ``dict`` and crashing. JAX gets its own branch using
    ``jax.tree_util.tree_leaves``/``tree_map``, which flatten/rebuild a
    pytree of arbitrary nesting depth correctly. TensorFlow's path passes
    a flat list (one gradient per variable, since
    ``tape.gradient(total, self.model.parameters())`` already returns a
    flat list matching the flat ``self.model.parameters()`` list) so the
    simpler single-level logic below is correct and sufficient for it.
    """
    b = backend

    if b.name == "jax":
        import jax
        leaves = jax.tree_util.tree_leaves(grads)
        total_sq = sum(
            float(b.to_numpy(b.sum(b.square(g))))
            for g in leaves if g is not None
        )
        global_norm = float(np.sqrt(total_sq + 1e-12))
        clip_coeff  = min(max_norm / (global_norm + 1e-6), 1.0)
        return jax.tree_util.tree_map(lambda g: g * clip_coeff, grads)

    # Flatten to list of tensors
    if isinstance(grads, (list, tuple)):
        flat = list(grads)
    elif isinstance(grads, dict):
        flat = list(grads.values())
    else:
        flat = [grads]

    total_sq = sum(
        float(b.to_numpy(b.sum(b.square(g))))
        for g in flat if g is not None
    )
    global_norm = float(np.sqrt(total_sq + 1e-12))
    clip_coeff  = min(max_norm / (global_norm + 1e-6), 1.0)

    if isinstance(grads, (list, tuple)):
        return type(grads)(g * clip_coeff if g is not None else g for g in grads)
    if isinstance(grads, dict):
        return {k: (v * clip_coeff if v is not None else v) for k, v in grads.items()}
    return grads * clip_coeff


# ---------------------------------------------------------------------------
# LR schedule application (backend-agnostic)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class Trainer:
    """
    Unified physics-informed training engine.

    Usage
    -----
    ::

        backend = get_backend("torch")
        config  = AutoOptimizer(backend).analyse(spec)

        pinn    = build_pinn(backend, n_input=2, n_output=1,
                             hidden_sizes=(128,)*4)
        residual = build_residual("burgers", backend, nu=0.01)

        trainer = Trainer(
            backend   = backend,
            config    = config,
            model     = pinn,
            residual  = residual,
            collocation_points = x_coll,
            bc_points          = x_bc,
            bc_values          = u_bc,
        )
        history = trainer.train()

    Parameters
    ----------
    backend            : AbstractBackend
    config             : RuntimeConfig from AutoOptimizer (or built manually)
    model              : PINN or FNO instance
    residual           : PDEResidual instance (or any callable returning residual)
    collocation_points : interior collocation points  [N_coll, d] (optional
                         for grid-supervised FNO training)
    bc_points          : boundary condition points    [N_bc, d]  — simple
                         Dirichlet-only path, kept for backward
                         compatibility with box-shaped domains.
    bc_values          : prescribed BC values         [N_bc, n_out]
    boundary_conditions: a ``physresearch.geometry.BoundaryConditionSet``
                         describing arbitrary (possibly mixed) Dirichlet /
                         Neumann / Robin / periodic conditions over
                         *any* geometry (box, CSG shape, custom SDF, or
                         an uploaded mesh). When given, the trainer draws
                         boundary points from ``boundary_conditions.
                         geometry.sample_boundary(...)`` itself, tags them
                         by region, and adds one loss term per condition —
                         this supersedes ``bc_points``/``bc_values`` and
                         the two should not both be given non-None.
    n_bc_samples       : number of boundary points to draw when
                         ``boundary_conditions`` is given (defaults to
                         ``config.training.n_bc_points``)
    ic_points          : initial condition points     [N_ic, d]  (optional)
    ic_values          : prescribed IC values         [N_ic, n_out]  (optional)
    data_points        : observation locations        [N_data, d]  (optional)
    data_values        : observation values           [N_data, n_out]  (optional)
    grid_inputs        : FNO input fields              [N, C_in, *grid] (optional)
    grid_targets       : FNO target fields             [N, C_out, *grid] (optional)
                         Complete grids are batched as samples; grid points
                         are never split across batches.
    grid_val_inputs    : validation input fields       [N_val, C_in, *grid]
    grid_val_targets   : validation target fields      [N_val, C_out, *grid]
    val_points         : validation points            (optional)
    val_values         : validation values            (optional)
    callbacks          : list of Callback instances
    log_every          : log interval in steps
    nan_policy         : what to do on a non-finite loss: 'stop' (warn, halt,
                         skip L-BFGS; default), 'raise' (FloatingPointError)
                         or 'ignore' (previous behaviour)
    seed               : if given, seed Python/NumPy/framework RNGs first
    auto_optimizer     : AutoOptimizer instance for RAR (created if None)
    coefficient_lr_scale : learning-rate multiplier for the *scalar* trainable coefficients
                         (torch only; other backends share one rate). A positive coefficient
                         is learned as ``log(value)``, so moving it by a factor of 3 needs a
                         log-distance of ~1.1; at the network's planned rate (~1e-3, cosine
                         decayed) that is slow, so scalars get ``coefficient_lr_scale`` times
                         the scheduled rate. Use 1.0 for the old shared-rate behaviour.
    trainable_coefficients : list of ``TrainableCoefficient`` (unknown scalars)
                         and/or ``TrainableField`` (unknown c(x) fields) of the
                         residual, identified jointly with the network from
                         ``data_points``/``data_values`` (inverse problem). Works on
                         every backend; current values are in ``trainer.coefficients``
                         and their trajectories in ``trainer.history.coefficients``.
                         See ``physresearch.core.inverse``.

    Notes
    -----
    For ``config.model.arch == "spectral_element"`` (the USENO CP-factored
    model, see ``physresearch.models.spectral_element`` / ``spectralpinn``), do
    not use this constructor directly — the collocation/BC/IC point-cloud
    interface above doesn't apply to that model at all (it takes a batch
    of scalar time points, not spatial collocation points, and its "loss"
    is a CP-tensor-norm residual plus element-interface continuity terms,
    not a per-point PDE residual). Use ``Trainer.for_spectral_element(...)``
    instead — it builds the right objects via
    ``physresearch.models.build_spectral_element_trainer`` and reuses this
    class's ``train()`` loop, ``TrainingHistory``, callbacks, and
    checkpointing, but *not* RAR resampling, the validation-loss hook, or
    the L-BFGS fine-tuning phase, none of which have a meaningful
    equivalent for this architecture (see ``for_spectral_element`` and
    ``_train_spectral_element`` docstrings for exactly what is and isn't
    shared).

    For ``config.model.arch == "hnn"``, train a Hamiltonian network from
    observed phase-space states and vector-field values using
    ``data_points``/``data_values``. This data-only mode does not take a PDE
    residual or collocation points; ``model.model_fn`` is the canonical
    Hamiltonian vector field, while ``model.forward(states)`` returns H.

    For ``config.model.arch == "lnn"``, the same data-only mode accepts
    generalized-coordinate states ``[q, q_dot]`` (optionally followed by
    explicit time ``t``) and measured accelerations ``q_ddot``;
    ``model.model_fn`` derives acceleration from the learned scalar
    Lagrangian through the Euler-Lagrange equations.

    For a field theory, use ``model_arch="field_lnn"`` with a structured
    coordinate-to-field network and ``LagrangianFieldResidual``. It follows
    the ordinary residual-training path over spacetime collocation points.

    ``config.model.arch == "deep_ritz"`` describes a variational energy
    minimization problem and must be trained with
    ``physresearch.models.DeepRitzTrainer``; this residual-based Trainer rejects
    that architecture so it cannot silently optimize the wrong objective.
    """

    nan_policy: str = "stop"
    seed: Optional[int] = None
    diverged: bool = False
    # Training-tool routing (see TrainingConfig); defaults = historical behaviour.
    _data_norm: str = "mse"
    _operator_loss: str = "mse"
    _grad_combination: str = "sum"
    _causal_chunks: int = 0
    _causal_min_weight: Optional[float] = None

    def __init__(
        self,
        backend: AbstractBackend,
        config: RuntimeConfig,
        model: Any,
        residual: Any = None,
        *,
        collocation_points: Optional[Tensor] = None,
        bc_points: Optional[Tensor] = None,
        bc_values: Optional[Tensor] = None,
        boundary_conditions: Optional[BoundaryConditionSet] = None,
        n_bc_samples: Optional[int] = None,
        ic_points: Optional[Tensor] = None,
        ic_values: Optional[Tensor] = None,
        data_points: Optional[Tensor] = None,
        data_values: Optional[Tensor] = None,
        grid_inputs: Optional[Tensor] = None,
        grid_targets: Optional[Tensor] = None,
        grid_val_inputs: Optional[Tensor] = None,
        grid_val_targets: Optional[Tensor] = None,
        trunk_points: Optional[Tensor] = None,
        val_points: Optional[Tensor] = None,
        val_values: Optional[Tensor] = None,
        callbacks: Optional[List[Callback]] = None,
        log_every: int = 100,
        nan_policy: str = "stop",
        seed: Optional[int] = None,
        auto_optimizer: Optional[AutoOptimizer] = None,
        trainable_coefficients: Optional[Sequence[Union[TrainableCoefficient, TrainableField]]] = None,
        coefficient_lr_scale: float = 3.0,
        live_dashboard: bool = False,
        dashboard_chat: bool = False,
        dashboard_model_path: Optional[str] = None,
        dashboard_report_file: Optional[str] = "physresearch_training_report.pdf",
        diff_mode: str = "reverse",
        compile: Optional[bool] = None,
        compile_kwargs: Optional[Dict[str, Any]] = None,
        extra_loss_terms: Optional[Sequence[Tuple[str, Callable[[], Tensor], float]]] = None,
    ) -> None:
        """
        live_dashboard : if True, attach a live ``rich`` terminal dashboard
            (replaces the default ``PrintCallback`` unless ``callbacks`` is
            also given, in which case the dashboard is appended). Requires
            the optional 'rich' dependency: ``pip install physresearch[dashboard]``.
        dashboard_chat  : if True (and live_dashboard=True), also spin up a
            local llama.cpp chat panel next to the training logs. Requires
            ``pip install physresearch[chat]`` and ``dashboard_model_path``.
        dashboard_model_path : path to a local GGUF model for the chat panel.
        dashboard_report_file : PDF training summary path written when the
            dashboard run ends; set to None to disable report generation.
        diff_mode : first-order differentiation strategy ("reverse" |
            "forward") used by the Trainer's *own* derivative helper
            (``_spatial_grad``, used for Neumann/Robin boundary condition
            evaluation). This is independent of any ``diff_mode`` already
            configured on ``residual`` itself — set that on the residual
            instance to control the PDE residual's derivative computation.
            Taylor mode is a second-order derivative operation, not a
            general first-order strategy. Default "reverse" matches prior
            behavior exactly.
        extra_loss_terms : optional ``[(name, fn, weight), ...]`` registered next to the
            PDE / BC / IC / data terms. ``fn`` is a zero-argument closure returning a
            scalar tensor, e.g. a structural penalty from ``physresearch.core.losses``
            (``divergence_penalty``, ``curl_penalty_2d``, ``sobolev_loss``,
            ``spectral_energy_loss`` ...). They take part in adaptive weighting and in
            ``TrainingConfig.gradient_combination`` like any other term.
        compile : if True, compile the per-step loss computation. Default
            ``None`` means True on the JAX backend and False on every other
            backend; pass ``compile=False`` to force eager execution on JAX.
            (``self._composite`` — the actual PDE/BC/IC/data loss
            assembly, called once per training step) via
            ``backend.jit()`` instead of running it eager every step.

            Only meaningfully supported for ``backend.name in {"torch",
            "tensorflow"}`` — both ship a real ahead-of-time/graph
            compiler (``torch.compile``'s TorchInductor, TF's XLA via
            ``jit_compile=True``) that fuses ops and removes per-op
            Python dispatch overhead, which is where most of the
            achievable speedup actually lives for typical PINN/FNO
            training steps (see the design discussion this flag came
            from — an AOT-to-native-exe pipeline was considered and
            rejected because it wouldn't beat this by any meaningful
            margin, since both frameworks' eager mode already just
            dispatches into the same C++ kernels this would use).

            For ``jax`` the whole training step (loss + gradient + clip
            + optax update) is wrapped in ``jax.jit``. Without it JAX
            dispatches every op eagerly and re-traces the loss each
            step, which is far slower. The compiled step is cached and
            automatically re-traced whenever something the loss closes
            over changes: collocation points (RAR), boundary / initial /
            data points, the optimizer, the residual object, or the set
            of loss terms. Loss-term weights are passed in as arguments,
            so ``grad_norm`` reweighting does not recompile. Mutating
            other Python state the loss reads (for example a plain float
            on a residual) between steps is not detected; set
            ``trainer._jax_step_cache = None`` after doing so. If the
            first compiled call fails, training falls back to eager
            with a warning.

            For ``paddle`` the loss is wrapped in ``paddle.jit.to_static``.
            The first call checks its parameter gradients against eager mode
            and falls back to eager, with a warning, if they differ or fail.

            Compilation only happens lazily on the first training
            step (so ``compile=True`` costs nothing until ``train()``
            actually runs), and only once per ``Trainer`` instance.
        compile_kwargs : extra keyword arguments forwarded to
            ``backend.jit()`` when ``compile=True``. For torch this
            reaches ``torch.compile(func, **compile_kwargs)`` (e.g.
            ``{"mode": "max-autotune"}``). For jax it reaches
            ``jax.jit(step, **compile_kwargs)``. For tensorflow this reaches
            ``tf.function(func, **compile_kwargs)`` — pass
            ``{"jit_compile": True}`` explicitly to actually enable
            XLA (the default plain ``tf.function`` wrap alone gives a
            smaller win than XLA does, so it's opt-in via this dict
            rather than silently assumed).
        """
        if diff_mode not in {"reverse", "forward"}:
            raise ValueError(
                "Trainer diff_mode must be 'reverse' or 'forward'; "
                "'taylor' computes second-order derivatives and cannot "
                "be used for first-order boundary gradients."
            )

        if trainable_coefficients:
            _arch = getattr(config.model, "arch", None)
            if grid_inputs is not None:
                raise ValueError(
                    "trainable_coefficients need a PDE residual; grid-supervised FNO mode has none. "
                    "Use pointwise FNO training with a residual and collocation_points."
                )
            if _arch in ("hnn", "lnn"):
                raise NotImplementedError(
                    f"arch='{_arch}' fits a scalar energy from state/derivative pairs; it has no PDE "
                    "residual coefficients to identify, so trainable_coefficients does not apply."
                )
            if _arch == "spectral_element":
                raise NotImplementedError(
                    "trainable_coefficients are not supported for arch='spectral_element': its "
                    "operator matrices are assembled once from numeric dim_coeffs."
                )
            if _arch == "deep_ritz":
                raise ValueError(
                    "Use physresearch.models.DeepRitzTrainer(..., trainable_coefficients=...) for Deep Ritz."
                )
            if residual is None:
                raise ValueError("trainable_coefficients require a residual.")
            if all(v is None for v in (data_points, ic_points, bc_points, boundary_conditions)):
                raise ValueError(
                    "trainable_coefficients need observations to be identifiable: pass "
                    "data_points/data_values (and/or IC/BC data)."
                )
            if data_points is None:
                warnings.warn(
                    "Inverse problem without data_points/data_values: coefficients are only "
                    "constrained by IC/BC data and may be poorly identifiable.",
                    UserWarning, stacklevel=2,
                )

        for points, values, label in (
            (bc_points, bc_values, "boundary"),
            (ic_points, ic_values, "initial-condition"),
            (data_points, data_values, "data"),
            (val_points, val_values, "validation"),
        ):
            if (points is None) != (values is None):
                raise ValueError(
                    f"Trainer: {label} points and values must be supplied together."
                )
            if points is not None:
                if getattr(points, "ndim", None) != 2:
                    raise ValueError(
                        f"Trainer: {label} points must be rank 2 [N, d]."
                    )
                if points.shape[0] == 0:
                    raise ValueError(f"Trainer: {label} points must not be empty.")
                if getattr(values, "ndim", None) not in (1, 2):
                    raise ValueError(
                        f"Trainer: {label} values must be rank 1 or 2 [N, n_out]."
                    )
                if points.shape[0] != values.shape[0]:
                    raise ValueError(
                        f"Trainer: {label} points and values must have the same row count; "
                        f"got {points.shape[0]} and {values.shape[0]}."
                    )

        if not isinstance(log_every, int) or isinstance(log_every, bool) or log_every <= 0:
            raise ValueError("Trainer: log_every must be a positive integer.")
        if nan_policy not in ("stop", "raise", "ignore"):
            raise ValueError("Trainer: nan_policy must be 'stop', 'raise' or 'ignore'.")
        if seed is not None:
            # deterministic=False: the Trainer never forced cuDNN determinism; only
            # the explicit public ``physresearch.set_global_seed(seed)`` does by default.
            set_global_seed(seed, backend, deterministic=False)
        self.nan_policy = nan_policy
        self.seed       = seed
        if boundary_conditions is not None and n_bc_samples is not None:
            if not isinstance(n_bc_samples, int) or isinstance(n_bc_samples, bool) or n_bc_samples <= 0:
                raise ValueError("Trainer: n_bc_samples must be a positive integer.")

        self.backend    = backend
        self.config     = config
        apply_runtime_settings(backend, config.training)  # no-op unless hardware-planned
        self.model      = model
        self.residual   = residual
        self.diff_mode  = diff_mode
        self._coef_set: Optional[CoefficientSet] = None
        self._inverse_checked = False
        if trainable_coefficients:
            self._setup_inverse(trainable_coefficients)

        # Default (None): compile on JAX, where eager execution is far slower;
        # stay eager on torch / tensorflow / paddle. An explicit True/False wins.
        self._compile        = (backend.name == "jax") if compile is None else bool(compile)
        # TrainingConfig.use_jit is a permission flag for the *default*: False
        # keeps the default eager (an explicit compile=True still wins).
        if compile is None and not getattr(config.training, "use_jit", True):
            self._compile = False
        self._compile_kwargs = compile_kwargs or {}
        self._composite_compiled: Optional[Callable] = None
        self._compile_unsupported_warned = False

        # Collocation points (mutable — updated by RAR)
        self._coll   = collocation_points
        # Memory-planned runs evaluate the PDE loss on rotating batch windows.
        self._minibatch = bool(getattr(config.training, "minibatch_collocation", False))
        if self._minibatch and self._compile:
            warnings.warn(
                "TrainingConfig.minibatch_collocation is ignored under compile=True "
                "(compiled steps are full-batch). The memory plan assumed minibatching: "
                "pass compile=False, or lower n_collocation to fit.",
                UserWarning, stacklevel=2,
            )
            self._minibatch = False
        self._warn_precision_mismatch()
        self._bc_pts = bc_points
        self._bc_val = bc_values

        if boundary_conditions is not None and (bc_points is not None or bc_values is not None):
            raise ValueError(
                "Trainer: pass either (bc_points, bc_values) OR "
                "boundary_conditions, not both — they're two different "
                "ways of specifying the same loss terms."
            )
        self._bcs = boundary_conditions
        self._n_bc_samples = n_bc_samples
        self._ic_pts = ic_points
        self._ic_val = ic_values
        self._d_pts  = data_points
        self._d_val  = data_values
        self._v_pts  = val_points
        self._v_val  = val_values
        self._grid_x = grid_inputs
        self._grid_y = grid_targets
        self._grid_vx = grid_val_inputs
        self._grid_vy = grid_val_targets
        self._trunk_pts = trunk_points

        if (grid_inputs is None) != (grid_targets is None):
            raise ValueError("Trainer: grid_inputs and grid_targets must be supplied together.")
        if (grid_val_inputs is None) != (grid_val_targets is None):
            raise ValueError("Trainer: grid_val_inputs and grid_val_targets must be supplied together.")
        if grid_inputs is not None and (data_points is not None or data_values is not None):
            raise ValueError(
                "Trainer: use either pointwise data_points/data_values or "
                "grid_inputs/grid_targets, not both."
            )
        is_deeponet = getattr(model, "arch", None) == "deeponet"
        if is_deeponet and (grid_inputs is None or trunk_points is None):
            raise ValueError(
                "DeepONet training is supervised: pass grid_inputs, grid_targets and trunk_points."
            )
        if trunk_points is not None and not is_deeponet:
            raise ValueError("Trainer: trunk_points is only used by DeepONet models.")

        if is_deeponet:
            if trunk_points.ndim != 2 or trunk_points.shape[1] != model.coord_dim:
                raise ValueError(f"DeepONet trunk_points must have shape [P, {model.coord_dim}].")
            for inputs, targets in ((grid_inputs, grid_targets), (grid_val_inputs, grid_val_targets)):
                if inputs is None:
                    continue
                flat = (model.n_sensors,)
                full = (model.n_input_channels, model.n_sensors)
                shape = tuple(inputs.shape[1:])
                if shape != full and not (model.n_input_channels == 1 and shape == flat):
                    raise ValueError(
                        f"DeepONet inputs must have shape [N, {full[0]}, {full[1]}] "
                        f"(or [N, {full[1]}] for one channel); got {tuple(inputs.shape)}."
                    )
                expected = (inputs.shape[0], model.n_output_channels, trunk_points.shape[0])
                if inputs.shape[0] == 0 or tuple(targets.shape) != expected:
                    raise ValueError(
                        f"DeepONet targets must have shape [N, n_out, P] = {expected}; "
                        f"got {tuple(targets.shape)}."
                    )
            if residual is not None or any(value is not None for value in (
                collocation_points, bc_points, bc_values, boundary_conditions,
                ic_points, ic_values, val_points, val_values,
            )):
                raise ValueError(
                    "DeepONet trains from grid data only; omit residual, collocation, "
                    "BC, IC and pointwise validation arguments."
                )
        elif grid_inputs is not None:
            if not hasattr(model, "forward") or not hasattr(model, "ndim"):
                raise TypeError("Trainer grid_inputs/grid_targets are supported for FNO models only.")
            if backend.name not in {"torch", "tensorflow", "jax", "paddle"}:
                raise NotImplementedError(
                    "Grid-supervised FNO training is unavailable for backend "
                    f"{backend.name!r}."
                )
            if grid_inputs.ndim != model.ndim + 2 or grid_targets.ndim != model.ndim + 2:
                raise ValueError(
                    f"FNO grid data must have shape [N, C, *{model.ndim}D-grid]; "
                    f"got input rank {grid_inputs.ndim} and target rank {grid_targets.ndim}."
                )
            if grid_inputs.shape[0] != grid_targets.shape[0]:
                raise ValueError("Trainer: grid input and target sample counts must match.")
            if grid_inputs.shape[0] == 0:
                raise ValueError("Trainer: grid training data must contain at least one sample.")
            if tuple(grid_inputs.shape[2:]) != tuple(grid_targets.shape[2:]):
                raise ValueError("Trainer: grid input and target spatial shapes must match.")
            if grid_inputs.shape[1] != model.n_input_channels:
                raise ValueError(
                    f"FNO expects {model.n_input_channels} input channels, got {grid_inputs.shape[1]}."
                )
            if grid_targets.shape[1] != model.n_output_channels:
                raise ValueError(
                    f"FNO expects {model.n_output_channels} target channels, got {grid_targets.shape[1]}."
                )
            if residual is not None or collocation_points is not None:
                raise ValueError(
                    "Grid-supervised FNO mode currently trains from grid targets only; "
                    "omit residual and collocation_points."
                )
            if any(value is not None for value in (
                bc_points, bc_values, boundary_conditions, ic_points, ic_values,
                val_points, val_values,
            )):
                raise ValueError(
                    "Grid-supervised FNO mode accepts grid_val_inputs/grid_val_targets "
                    "for validation and does not accept pointwise BC, IC, or validation data."
                )
        elif config.model.arch == "hnn":
            if residual is not None or collocation_points is not None:
                raise ValueError(
                    "HNN supervised mode uses data_points/data_values only; "
                    "omit residual and collocation_points."
                )
            if data_points is None or data_values is None:
                raise ValueError(
                    "HNN training requires data_points=[N, 2d] states and "
                    "data_values=[N, 2d] Hamiltonian vector-field targets."
                )
            if any(value is not None for value in (
                bc_points, bc_values, boundary_conditions, ic_points, ic_values,
            )):
                raise ValueError(
                    "HNN supervised mode accepts phase-space state/derivative "
                    "pairs and optional validation pairs, not PDE BC/IC data."
                )
            if getattr(model, "arch", None) != "hnn" or not hasattr(model, "dim"):
                raise TypeError("config.model.arch='hnn' requires a physresearch HNN model.")
            if data_points.ndim != 2 or data_points.shape[1] != 2 * model.dim:
                raise ValueError(
                    f"HNN states must have shape [N, {2 * model.dim}]; got {tuple(data_points.shape)}."
                )
            if data_values.ndim != 2 or data_values.shape != data_points.shape:
                raise ValueError(
                    f"HNN vector-field targets must match state shape {tuple(data_points.shape)}; "
                    f"got {tuple(data_values.shape)}."
                )
            if (val_points is None) != (val_values is None):
                raise ValueError("HNN validation requires both val_points and val_values.")
            if val_points is not None and (
                val_points.ndim != 2
                or val_points.shape[1] != 2 * model.dim
                or val_values.ndim != 2
                or val_values.shape != val_points.shape
            ):
                raise ValueError(
                    f"HNN validation states and vector-field targets must have matching shape "
                    f"[N, {2 * model.dim}]."
                )
        elif config.model.arch == "lnn":
            if residual is not None or collocation_points is not None:
                raise ValueError(
                    "LNN supervised mode uses data_points/data_values only; "
                    "omit residual and collocation_points."
                )
            if data_points is None or data_values is None:
                raise ValueError(
                    "LNN training requires data_points=[N, 2d] [q, q_dot] states "
                    "and data_values=[N, d] acceleration targets."
                )
            if any(value is not None for value in (
                bc_points, bc_values, boundary_conditions, ic_points, ic_values,
            )):
                raise ValueError(
                    "LNN supervised mode accepts generalized-coordinate state/acceleration "
                    "pairs and optional validation pairs, not PDE BC/IC data."
                )
            if getattr(model, "arch", None) != "lnn" or not hasattr(model, "dim"):
                raise TypeError("config.model.arch='lnn' requires a physresearch LNN model.")
            state_width = 2 * model.dim + int(model.time_dependent)
            if data_points.ndim != 2 or data_points.shape[1] != state_width:
                raise ValueError(
                    f"LNN states must have shape [N, {state_width}]; "
                    f"got {tuple(data_points.shape)}."
                )
            if data_values.ndim != 2 or data_values.shape != (data_points.shape[0], model.dim):
                raise ValueError(
                    f"LNN acceleration targets must have shape [N, {model.dim}]; "
                    f"got {tuple(data_values.shape)}."
                )
            if (val_points is None) != (val_values is None):
                raise ValueError("LNN validation requires both val_points and val_values.")
            if val_points is not None and (
                val_points.ndim != 2
                or val_points.shape[1] != state_width
                or val_values.ndim != 2
                or val_values.shape != (val_points.shape[0], model.dim)
            ):
                raise ValueError(
                    f"LNN validation states must have shape [N, {state_width}] "
                    f"and acceleration targets [N, {model.dim}]."
                )
        elif config.model.arch == "deep_ritz":
            raise ValueError(
                "Deep Ritz minimizes a variational energy density. Use "
                "physresearch.models.DeepRitzTrainer instead of the residual-based Trainer."
            )
        elif config.model.arch == "field_lnn":
            if residual is None or collocation_points is None:
                raise ValueError(
                    "Field LNN training requires a LagrangianFieldResidual and "
                    "spacetime collocation_points."
                )
            if getattr(model, "arch", None) != "field_lnn" or not hasattr(model, "field_shape"):
                raise TypeError(
                    "config.model.arch='field_lnn' requires a LagrangianFieldNetwork."
                )
            if config.model.field_shape is not None and tuple(model.field_shape) != tuple(config.model.field_shape):
                raise ValueError(
                    "field_lnn model field_shape must match config.model.field_shape."
                )
            if collocation_points is not None and (
                collocation_points.ndim != 2
                or collocation_points.shape[1] != model.spatial_dim
            ):
                raise ValueError(
                    f"Field LNN collocation points must have shape [N, {model.spatial_dim}]."
                )
        elif residual is None or collocation_points is None:
            raise ValueError("Pointwise Trainer mode requires both residual and collocation_points.")
        elif getattr(collocation_points, "ndim", None) != 2 or collocation_points.shape[0] == 0:
            raise ValueError("Trainer: collocation_points must be a non-empty rank-2 [N, d] tensor.")

        self.log_every      = log_every

        if live_dashboard:
            # Lazy import: 'rich' (and 'llama_cpp' if chat is requested)
            # stay optional dependencies, only touched when this feature
            # is actually used.
            from physresearch.dashboard import RichDashboardCallback

            dashboard_cb = RichDashboardCallback(
                total_steps=config.problem.max_epochs,
                enable_chat=dashboard_chat,
                model_path=dashboard_model_path,
                report_file=dashboard_report_file,
            )
            self.callbacks = list(callbacks) + [dashboard_cb] if callbacks else [dashboard_cb]
        else:
            self.callbacks = callbacks or [PrintCallback(log_every)]

        self._stop_flag     = False
        self.history        = TrainingHistory()
        self._step          = 0
        self._t0            = 0.0

        self._auto_opt = auto_optimizer or AutoOptimizer(backend, verbose=False)

        # Build optimizer
        tc     = config.training
        self._optimizer_model = getattr(model, "_model", None)
        if self._optimizer_model is None:
            self._optimizer_model = model.parameters()
        _opt_target = self._optimizer_model
        if self._coef_set is not None and backend.name in ("torch", "paddle"):
            # eager backends: coefficient (and field-network) parameters join the optimizer
            _base = _opt_target.parameters() if hasattr(_opt_target, "parameters") else _opt_target
            _scalars = self._coef_set.scalar_raw_parameters()
            if backend.name == "torch" and _scalars and coefficient_lr_scale != 1.0:
                # Parameter groups: network (+ field nets) at the scheduled rate, scalar
                # coefficients at coefficient_lr_scale times it (see _apply_lr).
                _scalar_ids = {id(p) for p in _scalars}
                _others = [p for p in list(_base) + self._coef_set.raw_parameters()
                           if id(p) not in _scalar_ids]
                _opt_target = [
                    {"params": _others, "lr_scale": 1.0},
                    {"params": _scalars, "lr_scale": float(coefficient_lr_scale)},
                ]
            else:
                _opt_target = list(_base) + self._coef_set.raw_parameters()
        self._optimizer = backend.build_optimizer(
            model          = _opt_target,
            optimizer_name = tc.optimizer_name,
            lr             = tc.learning_rate,
            weight_decay   = tc.weight_decay if tc.weight_decay > 0 else 0.0,
        )

        self._data_norm = str(getattr(tc, "data_loss_norm", "mse"))
        self._operator_loss = str(getattr(tc, "operator_loss", "mse"))
        self._causal_chunks = self._resolve_causal(tc)

        # Loss composite. The balancing strategy is chosen by AutoOptimizer
        # (TrainingConfig.loss_strategy): gradient-norm self-adaptive
        # weights for residual-based PINN training by default.
        self._loss_strategy = self._resolve_loss_strategy(tc)
        # JAX cannot reweight inside the traced loss (it needs concrete
        # values), so there the composite stays "fixed" and the Trainer
        # updates its weights eagerly between steps — see
        # _update_jax_loss_weights.
        self._jax_grad_norm = (
            backend.name == "jax" and self._loss_strategy == "grad_norm"
        )
        self._composite = WeightedLossComposite(
            backend          = backend,
            strategy         = "fixed" if self._jax_grad_norm else self._loss_strategy,
            reweight_every   = max(1, int(getattr(tc, "loss_reweight_every", 100))),
            grad_norm_target = getattr(tc, "grad_norm_target", "pde"),
            grad_norm_ema    = float(getattr(tc, "grad_norm_ema", 0.0)),
        )

        # If an arbitrary-geometry BoundaryConditionSet was given, sample
        # its boundary points now (before loss terms are registered, since
        # registration checks which BC data is present).
        self._bc_targets: Dict[str, Dict[str, Any]] = {}
        if self._bcs is not None:
            self.resample_boundary_conditions()

        self._setup_loss_terms()
        for _name, _fn, _weight in (extra_loss_terms or ()):
            self.add_loss_term(_name, _fn, _weight)
        self._grad_combination = self._resolve_gradient_combination(tc)

    # ------------------------------------------------------------------
    # Alternate constructor — "spectral_element" arch (USENO)
    # ------------------------------------------------------------------

    @classmethod
    def for_spectral_element(
        cls,
        config: RuntimeConfig,
        dim_coeffs: List[Dict[int, float]],
        t_points: "torch.Tensor",
        nonlinear_fn: Callable,
        element_widths: Optional[Tensor] = None,
        lr: float = 1e-4,
        callbacks: Optional[List[Callback]] = None,
        log_every: int = 100,
    ) -> "Trainer":
        """
        Build a ``Trainer`` for ``config.model.arch == "spectral_element"``
        (the USENO CP-factored spectral-element model) — the actual
        integration point between that architecture and this class's
        shared ``train()`` loop / ``TrainingHistory`` / callbacks /
        checkpointing, since the normal ``Trainer(...)`` constructor's
        collocation/BC/IC point-cloud interface doesn't apply here (see
        the class docstring).

        Internally this calls ``physresearch.models.build_spectral_element_trainer``
        (which sizes ``USENOCPModule`` from ``config.model.n_elements`` /
        ``n_modes`` / ``rank``, set by ``AutoOptimizer`` for this arch) and
        wraps the resulting ``USENOPINNTrainer`` so ``train()`` delegates
        each step to it instead of running the generic PDE/BC/IC
        composite-loss machinery.

        Parameters
        ----------
        config       : RuntimeConfig with ``model.arch == "spectral_element"``
        dim_coeffs   : per-axis derivative-order -> coefficient dicts —
                       see ``build_separable_linear_operator``'s docstring,
                       including its documented limitation on where a
                       zeroth-order (reaction) term must go.
        t_points     : ``(batch, 1)`` tensor of scalar time samples fed to
                       ``USENOCPModule`` each step (this model's backbone
                       takes only a time input — see that class's
                       docstring). Re-sampling this per call is the
                       caller's responsibility; unlike RAR for the
                       collocation-point archs, there is no automatic
                       resampling here (see ``_train_spectral_element``).
        nonlinear_fn : ``(spatial_1, spatial_2) -> spatial_result``, the
                       PDE's actual nonlinear term, forwarded to
                       ``USENOCPModule.compute_residuals_and_boundaries``
                       every step (e.g. Burgers' ``u*u`` — pass
                       ``lambda a, b: a * b`` — or a cubic NLS
                       nonlinearity — pass something like
                       ``lambda a, b: a * b * b``). Passing ``None`` here
                       falls back to the plain product, which is only
                       correct if that's actually your PDE's nonlinearity.
        element_widths, lr : forwarded to ``build_spectral_element_trainer``.
        callbacks, log_every : same meaning as the main constructor —
                       ``on_train_begin``/``on_epoch_end``/``on_train_end``
                       all fire normally; ``on_rar_step``/``on_lbfgs_begin``
                       never fire for this arch (see
                       ``_train_spectral_element``).

        Notes
        -----
        What is NOT shared with the generic constructor's instances, and
        why: RAR resampling (there are no collocation points to
        re-sample), the validation-loss hook (no ``val_points``/
        ``val_values`` concept here — plug validation into a custom
        callback if needed), and the L-BFGS fine-tuning phase (USENO
        trains with AdamW + AMP + gradient clipping internally, per the
        reference paper; grafting a second, unrelated optimizer phase on
        top isn't something this integration attempts).
        """
        if config.model.arch != "spectral_element":
            raise ValueError(
                "Trainer.for_spectral_element requires config.model.arch "
                f"== 'spectral_element', got '{config.model.arch}'. Use "
                "the normal Trainer(...) constructor for 'pinn'/'fno'."
            )

        from physresearch.backends import get_backend
        from physresearch.models import build_spectral_element_trainer

        backend = get_backend(config.problem.backend_name)
        model, usenopinn = build_spectral_element_trainer(
            config, dim_coeffs, element_widths=element_widths, lr=lr, backend=backend,
        )

        self = cls.__new__(cls)  # bypass __init__: its point-cloud args don't apply
        self.backend   = backend
        self.config    = config
        apply_runtime_settings(backend, config.training)  # no-op unless hardware-planned
        self.model     = model
        self.residual  = None
        self.diff_mode = "reverse"

        self._coll, self._bc_pts, self._bc_val = None, None, None
        self._bcs, self._n_bc_samples = None, None
        self._ic_pts, self._ic_val = None, None
        self._d_pts, self._d_val = None, None
        self._v_pts, self._v_val = None, None
        self._bc_targets = {}

        self.log_every  = log_every
        self.callbacks  = callbacks or [PrintCallback(log_every)]
        self._stop_flag = False
        self.history    = TrainingHistory()
        self._step      = 0
        self._t0        = 0.0
        self._auto_opt  = AutoOptimizer(self.backend, verbose=False)

        self._optimizer = usenopinn.optimizer  # torch AdamW — reuse _apply_lr as-is
        self._composite = None

        self._useno          = usenopinn
        self._useno_t        = backend.tensor(t_points)
        self._useno_nonlinear_fn = nonlinear_fn
        self.model.spatial_bounds = tuple(config.problem.domain.bounds)

        return self

    def _train_spectral_element(self, extra_epochs: Optional[int]) -> TrainingHistory:
        """
        ``train()``'s delegate for ``config.model.arch == "spectral_element"``
        — same overall shape (LR schedule, step, log, callbacks, history,
        convergence check) as the generic loop, but each step calls
        ``USENOPINNTrainer.train_step`` instead of the composite PDE/BC/IC
        loss, and skips RAR resampling, the validation-loss hook, and the
        L-BFGS phase (none apply to this architecture — see
        ``for_spectral_element``'s docstring for why).
        """
        max_epochs = (extra_epochs or 0) + self.config.problem.max_epochs
        self._t0 = time.perf_counter()

        for cb in self.callbacks:
            cb.on_train_begin(self)

        for step in range(self._step, max_epochs):
            if self._stop_flag:
                break

            lr_now = self._auto_opt.lr_at_step(self.config, step)
            self._apply_lr(lr_now)

            metrics = self._useno.train_step(self._useno_t, self._useno_nonlinear_fn)
            total_val = metrics["loss_total"]
            bd_val = {k: v for k, v in metrics.items() if k != "loss_total"}

            elapsed = time.perf_counter() - self._t0
            self.history.record(step, total_val, bd_val, lr_now, elapsed, val=None)

            for cb in self.callbacks:
                cb.on_epoch_end(self, step, total_val, bd_val)

            if total_val < self.config.problem.target_loss:
                break

            self._step = step + 1

        for cb in self.callbacks:
            cb.on_train_end(self)

        return self.history

    # ------------------------------------------------------------------
    # Adaptive loss balancing
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Inverse problems (trainable PDE coefficients / fields)
    # ------------------------------------------------------------------

    def _setup_inverse(self, items: Sequence[Any]) -> None:
        """Wrap the residual so the named coefficients become trainable."""
        cs = CoefficientSet(self.backend, items, dtype=self.config.training.dtype)
        self._coef_set = cs
        self.residual = InverseResidual(self.residual, cs)

    def _all_params(self) -> List[Any]:
        """Model parameters plus trainable coefficient / field parameters
        (torch / paddle / tensorflow; on JAX they live in the combined pytree)."""
        params = list(self.model.parameters())
        cs = getattr(self, "_coef_set", None)
        if cs is not None:
            params += cs.raw_parameters()
        return params

    @property
    def coefficients(self) -> Dict[str, float]:
        """Current values of the trainable scalar coefficients (empty if none)."""
        cs = getattr(self, "_coef_set", None)
        if cs is None or not cs.coefficients:
            return {}
        return cs.floats()

    def field_values(self, name: str, points: Any) -> np.ndarray:
        """Evaluate trainable field ``name`` at ``points`` and return a numpy array."""
        cs = getattr(self, "_coef_set", None)
        if cs is None or name not in cs.fields:
            raise KeyError(f"No trainable field named '{name}'.")
        return cs.field_values_np(name, points)

    def _jax_bind(self, params: Any) -> None:
        """Bind a JAX parameter pytree to the model (and to the coefficient
        set when this is an inverse problem, where it is ``{"model", "coef"}``)."""
        cs = getattr(self, "_coef_set", None)
        if cs is None:
            self.model.set_jax_params(params)
        else:
            self.model.set_jax_params(params["model"])
            cs.jax_bind(params["coef"])

    def _check_inverse_sensitivity(self) -> None:
        cs = getattr(self, "_coef_set", None)
        if cs is None or self._inverse_checked or self._coll is None:
            return
        self._inverse_checked = True
        self.residual.check_sensitivity(self.model.model_fn, self._collocation_batch())

    def _collocation_batch(self) -> Tensor:
        """
        Collocation points for the current step.  All points unless
        ``minibatch_collocation`` is on, in which case a ``batch_size`` window
        that advances with the step (wrapping around), so every point is used
        once per ``n / batch_size`` steps.  During the L-BFGS phase the step
        counter is frozen, so the window is fixed, which L-BFGS requires.
        Windows are contiguous: keep collocation points in random order.
        """
        pts = self._coll
        if not getattr(self, "_minibatch", False) or pts is None:
            return pts
        n = int(pts.shape[0])
        bs = min(max(1, self.config.training.batch_size), n)
        if bs >= n:
            return pts
        start = (self._step * bs) % n
        end = start + bs
        if end <= n:
            return pts[start:end]
        return self.backend.concatenate([pts[start:], pts[:end - n]], axis=0)

    def _warn_precision_mismatch(self) -> None:
        """TrainingConfig.dtype is advice: it cannot retype tensors that already exist."""
        want = getattr(self.config.training, "dtype", "float32")
        pts = self._coll
        if want != "float64" or pts is None or not hasattr(pts, "dtype"):
            return
        if "64" not in str(pts.dtype):
            warnings.warn(
                "TrainingConfig.dtype is 'float64' but the collocation points are "
                f"{pts.dtype}. Call physresearch.apply_precision(backend, 'float64') before "
                "building the model and points (JAX also needs x64), or accept float32.",
                UserWarning, stacklevel=2,
            )

    def _resolve_loss_strategy(self, tc: Any) -> str:
        """
        Strategy requested by the config, downgraded to ``"fixed"`` (with a
        warning) wherever it cannot run: under ``compile=True`` (per-term
        autograd inside a compiled region), and on JAX for strategies that
        read concrete loss values inside the traced step.
        """
        strategy = getattr(tc, "loss_strategy", "fixed")
        if strategy == "fixed":
            return "fixed"
        if self.backend.name == "jax":
            # grad_norm is applied eagerly, outside the traced step (see
            # ``_update_jax_loss_weights``); the compiled step takes the weights
            # as arguments, so it is safe with or without compile.
            if strategy != "grad_norm":
                warnings.warn(
                    f"loss_strategy='{strategy}' cannot run inside JAX's traced "
                    f"loss; using static loss weights. 'grad_norm' is supported.",
                    UserWarning,
                    stacklevel=3,
                )
                return "fixed"
            return strategy
        if self._compile:
            warnings.warn(
                f"loss_strategy='{strategy}' is not supported with "
                f"Trainer(compile=True); using static loss weights.",
                UserWarning,
                stacklevel=3,
            )
            return "fixed"
        return strategy

    def _resolve_causal(self, tc: Any) -> int:
        """Number of causal time chunks, or 0 where causal training cannot run."""
        n = int(getattr(tc, "causal_chunks", 0) or 0)
        if n < 2:
            return 0
        reason = None
        if self.residual is None or self._coll is None:
            reason = "it needs a PDE residual and collocation points"
        elif self.backend.name not in ("torch", "paddle"):
            reason = f"boolean-mask bucketing is eager-only (backend {self.backend.name!r})"
        elif self._compile:
            reason = "it is not supported with compile=True"
        if reason:
            warnings.warn(f"causal_chunks={n} ignored: {reason}; using the plain PDE loss.",
                          UserWarning, stacklevel=3)
            return 0
        return n

    def _resolve_gradient_combination(self, tc: Any) -> str:
        """``TrainingConfig.gradient_combination``, downgraded to ``"sum"`` (with a warning)
        wherever per-term gradients cannot be formed."""
        method = str(getattr(tc, "gradient_combination", "sum"))
        if method == "sum":
            return "sum"
        reason = None
        if self.backend.name != "torch":
            reason = f"only implemented for the torch backend (got {self.backend.name!r})"
        elif self._compile:
            reason = "it is not supported with compile=True"
        elif self._loss_strategy == "uncertainty":
            reason = "the 'uncertainty' strategy defines its own total loss"
        elif len(self._composite.terms) < 2:
            reason = "it needs at least two loss terms"
        if reason:
            warnings.warn(f"gradient_combination={method!r} ignored: {reason}; summing gradients.",
                          UserWarning, stacklevel=3)
            return "sum"
        return method

    def add_loss_term(self, name: str, fn: Callable[[], Tensor], weight: float = 1.0) -> None:
        """Register an extra loss term. Prefer ``extra_loss_terms=`` in the constructor:
        terms added later are not counted when ``gradient_combination`` is resolved."""
        if any(t.name == name for t in self._composite.terms):
            raise ValueError(f"Trainer: a loss term named {name!r} already exists.")
        self._composite.add(name, fn, weight=float(weight))

    def _prepare_adaptive_losses(self, tape: Any = None) -> None:
        """Give the composite what ``grad_norm`` needs on torch / paddle /
        tensorflow: the shared parameter list and, on TF, the live tape."""
        if getattr(self, "_loss_strategy", "fixed") != "grad_norm":
            return
        if getattr(self, "_jax_grad_norm", False) or self._composite is None:
            return
        self._composite.set_shared_params(list(self.model.parameters()))
        if tape is not None:
            self._composite.set_tape(tape)

    def _update_jax_loss_weights(self, params: Any) -> None:
        """JAX gradient-norm reweighting, run eagerly (outside the traced
        step) every ``loss_reweight_every`` calls."""
        if not getattr(self, "_jax_grad_norm", False) or self._composite is None:
            return
        calls = getattr(self, "_jax_lw_calls", 0)
        self._jax_lw_calls = calls + 1
        if calls % self._composite.reweight_every != 0:
            return
        self._composite.register_jax_params_fns(self._jax_bind)
        self._composite.update_grad_norm_weights_jax(params)
        # the per-term functions rebind the model to traced params
        self._jax_bind(params)

    # ------------------------------------------------------------------
    # Loss term registration
    # ------------------------------------------------------------------

    def _setup_loss_terms(self) -> None:
        tc = self.config.training
        w  = tc.loss_weights

        if self.residual is not None:
            self._composite.add(
                "pde",
                lambda: self._pde_loss(),
                weight=w.get("pde", 1.0),
            )
        if self._bc_pts is not None and self._bc_val is not None:
            self._composite.add(
                "bc",
                lambda: self._bc_loss(),
                weight=w.get("bc", 10.0),
            )
        if self._bcs is not None:
            default_w = w.get("bc", 10.0)
            for bc in self._bcs.conditions:
                # closures capture `bc` by value via the default-arg trick
                self._composite.add(
                    bc.name,
                    lambda _bc=bc: self._bc_condition_loss(_bc),
                    weight=w.get(bc.name, default_w),
                )
        if self._ic_pts is not None and self._ic_val is not None:
            self._composite.add(
                "ic",
                lambda: self._ic_loss(),
                weight=w.get("ic", 5.0),
            )
        if self._d_pts is not None and self._d_val is not None:
            self._composite.add(
                "data",
                lambda: self._data_loss(),
                weight=w.get("data", 1.0),
            )
        if self._grid_x is not None and self._grid_y is not None:
            self._composite.add(
                "data",
                lambda: self._grid_data_loss(),
                weight=w.get("data", 1.0),
            )

    # ------------------------------------------------------------------
    # Individual loss evaluators
    # ------------------------------------------------------------------

    def _pde_loss(self) -> Tensor:
        """
        Evaluate the PDE loss for one training step.

        Historically this called ``self.residual(model_fn, points)`` and
        assumed a single Tensor back (``mean(square(residual))``). That
        assumption breaks for ``MixedResidual``, whose ``__call__`` returns
        a ``Dict[str, Tensor]`` (one raw residual tensor per coupled field)
        so per-term weighting/logging stays available — squaring a dict
        directly would crash.

        Fix: prefer the residual's own ``.loss()`` method when present —
        every ``PDEResidual`` (including ``MixedResidual``) already defines
        one that does the right thing (plain MSE for single-field
        residuals, weighted sum of per-term MSEs for ``MixedResidual``).
        Fall back to the old call-and-square path only for bare callables
        that aren't ``PDEResidual`` instances (e.g. a user-supplied
        function passed directly as ``residual=``), preserving backward
        compatibility for that case.
        """
        b = self.backend
        pts = self._collocation_batch()
        if self._causal_chunks:
            loss = self._causal_pde_loss(pts)
            if loss is not None:
                return loss
        if isinstance(self.residual, PDEResidual) or hasattr(self.residual, "loss"):
            return self.residual.loss(self.model.model_fn, pts)
        res = self.residual(self.model.model_fn, pts)
        return mse_loss(b, res)

    def _causal_pde_loss(self, pts: Tensor) -> Optional[Tensor]:
        """Causal-training PDE loss (Wang et al. 2022): time-ordered chunks, each weighted
        by ``exp(-tol * cumulative earlier loss)``. Returns ``None`` (and disables itself)
        for residuals that return a dict of fields, which keep their own ``.loss``."""
        b = self.backend
        tc = self.config.training
        res = self.residual(self.model.model_fn, pts)
        if isinstance(res, dict):
            warnings.warn("causal_chunks ignored: the residual returns several fields "
                          "(MixedResidual); using its own loss.", UserWarning, stacklevel=2)
            self._causal_chunks = 0
            return None
        n = self._causal_chunks
        axis = int(getattr(tc, "causal_time_axis", -1))
        t = np.asarray(b.to_numpy(pts))[:, axis]
        edges = np.quantile(t, np.linspace(0.0, 1.0, n + 1)[1:-1])
        bucket = np.digitize(t, edges).astype(np.float32)
        loss, weights = causal_weighted_loss(
            b, res, b.tensor(bucket), n, causality_tol=float(getattr(tc, "causal_tol", 1.0)),
        )
        # min weight -> 1 over training means later times are being "unlocked".
        self._causal_min_weight = float(np.min(b.to_numpy(weights)))
        return loss

    def _bc_loss(self) -> Tensor:
        b   = self.backend
        u   = self.model.model_fn(self._bc_pts)
        return data_loss(b, u, self._bc_val, norm=self._data_norm)

    # -- arbitrary-geometry boundary conditions ------------------------

    def resample_boundary_conditions(self) -> None:
        """
        (Re-)draw boundary points from ``self._bcs.geometry`` and tag them
        by condition via ``BoundaryConditionSet.residual_targets``, storing
        backend tensors ready for loss evaluation. Safe to call again later
        (e.g. from a callback) to refresh boundary sampling the same way
        RAR refreshes interior collocation points — useful for curved or
        mesh-based boundaries where a fixed sample can under-cover thin
        features over a long run.
        """
        if self._bcs is None:
            return
        b  = self.backend
        tc = self.config.training
        n  = self._n_bc_samples or tc.n_bc_points

        np_dtype = np.float64 if tc.dtype == "float64" else np.float32
        raw_pts = self._bcs.geometry.sample_boundary(n).astype(np_dtype)
        # residual_targets() (and the BoundaryCondition.region/value
        # callables it drives) only ever operate on *spatial* coordinates —
        # see BoundaryConditionSet.residual_targets / geometry.py — so the
        # spatial-only raw_pts are passed through as-is here.
        targets = self._bcs.residual_targets(raw_pts)

        # For time-dependent problems the model was built for [x..., t]
        # input (n_input = spatial_dims + 1), but every point coming out of
        # residual_targets() above is spatial-only. Append an independently
        # sampled time column per condition below, *after* region/value/
        # normal have already been evaluated on the spatial-only points —
        # normals in particular are a property of the spatial geometry and
        # must not see a time column.
        time_domain = self.config.problem.domain.time_domain
        rng = resolve_rng(None)  # follows Trainer(seed=...) / physresearch.set_global_seed

        def _pad_time(pts_np: np.ndarray) -> np.ndarray:
            if time_domain is None:
                return pts_np
            t0, t1 = time_domain
            t_col = rng.uniform(t0, t1, size=(len(pts_np), 1)).astype(np_dtype)
            return np.concatenate([pts_np, t_col], axis=1)

        built: Dict[str, Dict[str, Any]] = {}
        for bc in self._bcs.conditions:
            entry = targets[bc.name]
            pts_np = np.atleast_2d(entry["points"]).astype(np_dtype)
            item: Dict[str, Any] = {"kind": entry["kind"], "n": len(pts_np)}
            if len(pts_np) == 0:
                built[bc.name] = item
                continue
            if entry["kind"] in ("neumann", "robin"):
                # Normal vectors are purely spatial — compute before padding.
                normal_np = self._bcs.geometry.normal(pts_np).astype(np_dtype)
            full_np = _pad_time(pts_np)
            item["points"] = b.tensor(full_np)
            if entry["kind"] == "periodic":
                pair_np = np.atleast_2d(entry["pair_points"]).astype(np_dtype)
                # Share the same sampled time values as their matching
                # points, since periodic BCs compare u(x_left, t) against
                # u(x_right, t) at the *same* instant, not independent ones.
                if time_domain is None:
                    item["pair_points"] = b.tensor(pair_np)
                else:
                    t_col = b.to_numpy(item["points"])[:, -1:]
                    item["pair_points"] = b.tensor(
                        np.concatenate([pair_np, t_col], axis=1)
                    )
            else:
                value = bc.value(full_np) if bc.time_dependent else entry["target"]
                target_np = np.asarray(value, dtype=np_dtype)
                item["target"] = b.tensor(target_np)
                if entry["kind"] in ("neumann", "robin"):
                    item["normal"] = b.tensor(normal_np)
                if entry["kind"] == "robin":
                    item["coeff_a"] = entry["coeff_a"]
                    item["coeff_b"] = entry["coeff_b"]
            built[bc.name] = item

        self._bc_targets = built

    def _spatial_grad(self, points: Tensor) -> Tensor:
        """
        ∇u(points) w.r.t. the *full* model input (spatial dims, and the
        time column if present. The summed scalar objective makes the
        reverse-mode VJP and forward-mode Jacobian return the same
        per-input gradient shape.
        """
        b = self.backend
        fn = self.model.model_fn
        g_fn = b.grad(lambda x: b.sum(fn(x)), mode=self.diff_mode)
        return g_fn(points)

    def _bc_condition_loss(self, bc: Any) -> Tensor:
        """
        Dispatch a single ``BoundaryCondition`` to the matching loss kernel
        in ``physresearch.core.losses``, using the points/targets/normals cached
        by ``resample_boundary_conditions``. Conditions with zero points
        currently assigned (region matched nothing in this sample) return
        a zero loss rather than erroring, so a thin/rare boundary region
        doesn't crash training on an unlucky sampling draw.
        """
        b = self.backend
        entry = self._bc_targets.get(bc.name)
        if entry is None or entry.get("n", 0) == 0:
            return b.zeros(())

        pts = entry["points"]
        kind = entry["kind"]

        if kind == "dirichlet":
            u = self.model.model_fn(pts)
            return dirichlet_loss(b, u, entry["target"], weight=1.0)

        if kind == "neumann":
            grad_full = self._spatial_grad(pts)
            d = self._bcs.geometry.dim
            grad_spatial = grad_full[..., :d]
            return neumann_loss(
                b, grad_spatial, entry["target"], normal=entry["normal"], weight=1.0,
            )

        if kind == "robin":
            u = self.model.model_fn(pts)
            grad_full = self._spatial_grad(pts)
            d = self._bcs.geometry.dim
            grad_spatial = grad_full[..., :d]
            return robin_loss(
                b, u, grad_spatial,
                alpha=entry["coeff_a"], beta=entry["coeff_b"],
                target=entry["target"], normal=entry["normal"], weight=1.0,
            )

        if kind == "periodic":
            u_left = self.model.model_fn(pts)
            u_right = self.model.model_fn(entry["pair_points"])
            return periodic_loss(b, u_left, u_right, weight=1.0)

        raise ValueError(f"Unknown boundary condition kind '{kind}'.")

    def _ic_loss(self) -> Tensor:
        b   = self.backend
        u   = self.model.model_fn(self._ic_pts)
        return data_loss(b, u, self._ic_val, norm=self._data_norm)

    def _data_loss(self) -> Tensor:
        b   = self.backend
        u   = self.model.model_fn(self._d_pts)
        return data_loss(b, u, self._d_val, norm=self._data_norm)

    def _grid_batch(self, inputs: Tensor, targets: Tensor, step: int) -> Tuple[Tensor, Tensor]:
        """Select a contiguous minibatch of complete grid samples."""
        n = inputs.shape[0]
        batch_size = min(max(1, self.config.training.batch_size), n)
        start = (step * batch_size) % n
        indices = np.arange(start, start + batch_size) % n
        b = self.backend
        return (
            b.stack([inputs[int(i)] for i in indices], axis=0),
            b.stack([targets[int(i)] for i in indices], axis=0),
        )

    def _grid_forward(self, inputs: Tensor) -> Tensor:
        if self._trunk_pts is not None:
            return self.model.forward(inputs, self._trunk_pts)
        return self.model.forward(inputs)

    def _grid_data_loss(self) -> Tensor:
        """Supervised FNO / DeepONet loss on complete input/output fields."""
        b = self.backend
        inputs, targets = self._grid_batch(self._grid_x, self._grid_y, self._step)
        prediction = self._grid_forward(inputs)
        return grid_loss(b, self._operator_loss, prediction, targets)

    def _val_loss(self) -> Optional[float]:
        if self._grid_vx is not None:
            b = self.backend
            with _no_grad_context(b):
                prediction = self._grid_forward(self._grid_vx)
                val = grid_loss(b, self._operator_loss, prediction, self._grid_vy)
            return float(b.to_numpy(val))
        if self._v_pts is None:
            return None
        b = self.backend
        with _no_grad_context(b):
            u   = self.model.model_fn(self._v_pts)
            val = mse_loss(b, u - self._v_val)
        return float(b.to_numpy(val))

    def _apply_lr(self, lr: float) -> None:
        """
        Set the learning rate of the backend-native optimizer for the
        upcoming step. Uniform across all three backends:

        * torch      : mutate ``param_groups`` in place.
        * tensorflow : assign to the optimizer's ``learning_rate`` variable.
        * jax        : the optimizer is built via
                        ``optax.inject_hyperparams`` (see
                        ``JAXBackend.build_optimizer``), which stores
                        ``learning_rate`` as a live entry inside
                        ``opt_state.hyperparams``. We mutate that entry
                        directly so ``AutoOptimizer.lr_at_step`` schedules
                        (cosine / step / exponential / warm-up) actually
                        take effect on JAX, instead of being silently
                        ignored.
        """
        n = self.backend.name
        if n == "torch":
            for pg in self._optimizer.param_groups:
                pg["lr"] = lr * pg.get("lr_scale", 1.0)
        elif n == "tensorflow":
            self._optimizer.learning_rate.assign(lr)
        elif n == "paddle":
            self._optimizer.set_lr(lr)
        elif n == "jax":
            if getattr(self, "_useno", None) is not None:
                state = self._useno._jax_opt_state
            else:
                state = getattr(self, "_jax_opt_state", None)
            if state is not None and hasattr(state, "hyperparams"):
                state.hyperparams["learning_rate"] = lr
            # If init_jax() hasn't run yet, there's no opt_state to patch;
            # the schedule will simply start applying once training begins.
        else:
            raise RuntimeError(f"Unknown backend '{n}'.")

    # ------------------------------------------------------------------
    # Optional compiled loss path (torch.compile / tf.function XLA)
    # ------------------------------------------------------------------

    def _get_composite_fn(self) -> Callable:
        """
        Returns the callable to use for the per-step loss assembly:
        ``self._composite`` compiled via ``backend.jit()`` if
        ``compile=True`` was requested and the active backend actually
        supports it (torch/tensorflow/paddle); the plain eager method otherwise.
        Compiles lazily, once, on first call.
        """
        if not self._compile:
            return self._composite

        name = self.backend.name
        if name not in ("torch", "tensorflow", "paddle"):
            if not self._compile_unsupported_warned:
                warnings.warn(
                    f"Trainer(compile=True) has no meaningful effect for backend "
                    f"'{name}' — only 'torch' (torch.compile), 'tensorflow' (tf.function) "
                    f"and 'paddle' (to_static) are compiled here. Ignoring "
                    f"compile=True and running eager.",
                    stacklevel=2,
                )
                self._compile_unsupported_warned = True
            return self._composite

        if self._composite_compiled is None:
            # History needs concrete values (.numpy()), which a traced graph
            # does not have, so it is recorded after the compiled call.
            def _traced():
                return self._composite(record_history=False)

            jitted = self.backend.jit(_traced, **self._compile_kwargs)

            def compiled_fn():
                total, values = jitted()
                self._composite.record_history_from_values(
                    {k: self.backend.to_numpy(v) for k, v in values.items()}
                )
                return total, values

            def _compiled_with_fallback(*args, **kwargs):
                # torch.compile/tf.function both compile *lazily*, on
                # first call — so a compile-environment failure (e.g. the
                # GPU is too old for Triton, as torch._inductor.exc.
                # GPUTooOldForTriton reports) only surfaces here, not at
                # the `backend.jit(...)` call above. Only the very first
                # invocation gets this safety net: if it fails before
                # ``self._compiled_call_succeeded_once`` is set, that's
                # treated as "this environment can't actually run
                # compiled mode" and permanently falls back to eager, the
                # same degrade-gracefully spirit as the backend-name check
                # above. A failure on a LATER call (after at least one
                # successful compiled call) is NOT swallowed — at that
                # point compilation itself works, so the failure is much
                # more likely a real bug in the loss/model, and hiding
                # that would be worse than the crash.
                if getattr(self, "_compiled_call_succeeded_once", False):
                    return compiled_fn(*args, **kwargs)
                try:
                    if name == "paddle":
                        self._check_paddle_compiled(jitted)
                    result = compiled_fn(*args, **kwargs)
                    self._compiled_call_succeeded_once = True
                    return result
                except Exception as exc:  # noqa: BLE001 - see docstring above
                    warnings.warn(
                        f"Trainer(compile=True): the first compiled call failed "
                        f"in this environment ({type(exc).__name__}: {exc}). "
                        f"Falling back to eager execution for the rest of "
                        f"training instead of crashing. Set compile=False to "
                        f"skip this attempt entirely next time.",
                        UserWarning,
                        stacklevel=2,
                    )
                    self._compile = False
                    self._composite_compiled = None
                    return self._composite(*args, **kwargs)

            self._composite_compiled = _compiled_with_fallback
        return self._composite_compiled

    def _check_paddle_compiled(self, jitted: Callable) -> None:
        """Raise unless the ``to_static`` graph gives the same parameter gradients
        as eager mode. A graph that loses higher-order gradients would otherwise
        train wrongly without any error."""
        import paddle

        params = [p for p in self._all_params() if not p.stop_gradient]

        def grads(total):
            found = paddle.grad(total, params, allow_unused=True, retain_graph=False)
            return [np.zeros(p.shape) if g is None else g.numpy() for p, g in zip(params, found)]

        expected = grads(self._composite(record_history=False)[0])
        actual = grads(jitted()[0])
        for want, got in zip(expected, actual):
            if not np.allclose(got, want, rtol=1e-3, atol=1e-5):
                raise RuntimeError("to_static gradients differ from eager gradients")

    # ------------------------------------------------------------------
    # Single training step — PyTorch path
    # ------------------------------------------------------------------

    def _step_torch(self) -> Tuple[float, Dict[str, float]]:
        import torch
        b   = self.backend
        tc  = self.config.training

        self._optimizer.zero_grad()
        self._prepare_adaptive_losses()
        total, breakdown = self._get_composite_fn()()
        if self._grad_combination != "sum":
            self._combined_backward(breakdown)
        else:
            total.backward()

        if tc.grad_clip_norm is not None:
            _clip_gradients(b, self._all_params(), tc.grad_clip_norm)

        self._optimizer.step()

        total_val = float(total.item())
        bd_val    = {k: float(v.item()) for k, v in breakdown.items()}
        return total_val, bd_val

    def _combined_backward(self, breakdown: Dict[str, Any]) -> None:
        """Fill ``p.grad`` with ``utils.combine_gradients`` of the per-term (weighted)
        gradients (ConFIG / PCGrad) instead of their plain sum."""
        import torch
        params = [p for p in self._all_params() if p.requires_grad]
        weights = {t.name: t.weight for t in self._composite.terms}
        sizes = [int(p.numel()) for p in params]
        rows = []
        for name, value in breakdown.items():
            if not getattr(value, "requires_grad", False):
                rows.append(np.zeros(sum(sizes)))      # constant term (e.g. empty BC region)
                continue
            grads = torch.autograd.grad(
                weights.get(name, 1.0) * value, params, retain_graph=True, allow_unused=True,
            )
            rows.append(np.concatenate([
                np.zeros(n) if g is None else g.detach().cpu().numpy().astype(np.float64).ravel()
                for n, g in zip(sizes, grads)
            ]))
        direction = combine_gradients(np.stack(rows), self._grad_combination)
        offset = 0
        for p, n in zip(params, sizes):
            p.grad = torch.as_tensor(
                direction[offset:offset + n].reshape(tuple(p.shape)), dtype=p.dtype, device=p.device,
            )
            offset += n

    # ------------------------------------------------------------------
    # Single training step — PaddlePaddle path
    # ------------------------------------------------------------------

    def _step_paddle(self) -> Tuple[float, Dict[str, float]]:
        """
        PaddlePaddle is eager/imperative like PyTorch (gradients
        accumulate directly on parameter objects, no separate tape
        object), so this mirrors ``_step_torch`` exactly rather than
        the TensorFlow GradientTape pattern.
        """
        b   = self.backend
        tc  = self.config.training

        self._optimizer.clear_grad()
        self._prepare_adaptive_losses()
        total, breakdown = self._get_composite_fn()()
        total.backward()

        if tc.grad_clip_norm is not None:
            _clip_gradients(b, self._all_params(), tc.grad_clip_norm)

        self._optimizer.step()
        self._optimizer.clear_grad()

        total_val = float(total.item())
        bd_val    = {k: float(v.item()) for k, v in breakdown.items()}
        return total_val, bd_val

    def _step_tf(self) -> Tuple[float, Dict[str, float]]:
        import tensorflow as tf
        b  = self.backend
        tc = self.config.training

        with tf.GradientTape(persistent=True) as tape:
            for var in self._all_params():
                tape.watch(var)
            self._prepare_adaptive_losses(tape)
            total, breakdown = self._get_composite_fn()()

        grads = tape.gradient(total, self._all_params())
        del tape

        if tc.grad_clip_norm is not None:
            grads = _clip_grad_dict(b, grads, tc.grad_clip_norm)

        self._optimizer.apply_gradients(
            zip(grads, self._all_params())
        )

        total_val = float(b.to_numpy(total))
        bd_val    = {k: float(b.to_numpy(v)) for k, v in breakdown.items()}
        return total_val, bd_val

    # ------------------------------------------------------------------
    # Single training step — JAX path
    # ------------------------------------------------------------------

    def _step_jax(self) -> Tuple[float, Dict[str, float]]:
        import jax
        import optax
        b  = self.backend
        tc = self.config.training

        # JAX: params live outside the model; store them on self
        params = getattr(self, "_jax_params", None)
        if params is None:
            raise RuntimeError(
                "JAX parameters are not initialized. Trainer.train() initializes "
                "them automatically; call trainer.init_jax(dummy_input) before "
                "running a training step directly."
            )

        # Eager gradient-norm reweighting (no-op unless loss_strategy is
        # "grad_norm"); must happen outside the traced loss_fn below.
        self._update_jax_loss_weights(params)

        if self._compile:
            compiled = self._step_jax_compiled(params)
            if compiled is not None:
                return compiled

        def loss_fn(p: Any) -> Any:
            # Bind params onto the model itself — forward() reads
            # model._init_params, so this MUST go through set_jax_params().
            self._jax_bind(p)
            # record_history=False: this runs *inside* jax.value_and_grad's
            # trace, where every value is a tracer, not a concrete array —
            # WeightedLossComposite's normal history bookkeeping calls
            # backend.to_numpy() on each term's value, which raises
            # TracerArrayConversionError under tracing. History is instead
            # recorded below, from the concrete post-trace `breakdown`.
            total, breakdown = self._composite(record_history=False)
            return total, breakdown

        (total, breakdown), grads = jax.value_and_grad(
            loss_fn, has_aux=True
        )(params)
        self._composite.record_history_from_values(breakdown)

        if tc.grad_clip_norm is not None:
            grads = _clip_grad_dict(b, grads, tc.grad_clip_norm)

        updates, self._jax_opt_state = self._optimizer.update(
            grads, self._jax_opt_state, params
        )
        self._jax_params = optax.apply_updates(params, updates)
        self._jax_bind(self._jax_params)

        total_val = float(np.asarray(total))
        bd_val    = {k: float(np.asarray(v)) for k, v in breakdown.items()}
        return total_val, bd_val

    # ------------------------------------------------------------------
    # Compiled (jax.jit) training step — JAX path, opt-in via compile=True
    # ------------------------------------------------------------------

    # Trainer attributes the loss closes over. ``jax.jit`` bakes these in as
    # constants at trace time, so the cached step is only reused while every
    # one of them is the *same object* (compared with ``is``, never ``id()``,
    # because ids are recycled after garbage collection).
    _JAX_JIT_STATE_ATTRS = (
        "_coll", "_bc_pts", "_bc_val", "_bc_targets", "_ic_pts", "_ic_val",
        "_d_pts", "_d_val", "_grid_x", "_grid_y", "_trunk_pts", "_optimizer", "residual",
    )

    def _jax_compile_key(self) -> Tuple[Any, ...]:
        # Term *weights* are deliberately not part of the key: they are passed
        # to the compiled step as arguments, so grad-norm reweighting never
        # triggers a recompile. The term names are, because adding or removing
        # a term changes the traced computation.
        terms = self._composite._terms if self._composite is not None else []
        names = tuple(t.name for t in terms)
        objs = tuple(getattr(self, a, None) for a in self._JAX_JIT_STATE_ATTRS)
        return names, objs, self.config.training.grad_clip_norm

    @staticmethod
    def _jax_compile_key_matches(a: Tuple[Any, ...], b: Tuple[Any, ...]) -> bool:
        return (
            a[0] == b[0]
            and a[2] == b[2]
            and len(a[1]) == len(b[1])
            and all(x is y for x, y in zip(a[1], b[1]))
        )

    def _get_jax_compiled_step(self) -> Callable:
        """Return the cached ``jax.jit`` step, re-tracing it if the state the
        loss closes over has changed since it was traced."""
        import jax
        import optax

        key = self._jax_compile_key()
        cached = getattr(self, "_jax_step_cache", None)
        if cached is not None and self._jax_compile_key_matches(cached[0], key):
            return cached[1]

        b = self.backend
        clip = self.config.training.grad_clip_norm
        terms = list(self._composite._terms)

        def step(params: Any, opt_state: Any, weights: Any) -> Any:
            def loss_fn(p: Any) -> Any:
                self._jax_bind(p)
                # record_history=False: values are tracers here; history is
                # recorded afterwards from the concrete post-step breakdown.
                _total, values = self._composite(record_history=False)
                # Weighted sum built here from the *argument* weights (Python
                # floats become weak-typed scalars, so dtype promotion matches
                # the eager path exactly).
                total = sum(w * values[t.name] for w, t in zip(weights, terms))
                return total, values

            (total, breakdown), grads = jax.value_and_grad(
                loss_fn, has_aux=True
            )(params)
            if clip is not None:
                grads = _clip_grad_dict(b, grads, clip)
            updates, new_state = self._optimizer.update(grads, opt_state, params)
            return optax.apply_updates(params, updates), new_state, total, breakdown

        fn = jax.jit(step, **self._compile_kwargs)
        self._jax_step_cache = (key, fn)
        return fn

    def _step_jax_compiled(self, params: Any) -> Optional[Tuple[float, Dict[str, float]]]:
        """One jitted JAX step. Returns ``None`` (after warning once) if the
        very first compiled call fails, so the caller falls back to eager."""
        weights = tuple(float(t.weight) for t in self._composite._terms)
        try:
            step_fn = self._get_jax_compiled_step()
            new_params, new_state, total, breakdown = step_fn(
                params, self._jax_opt_state, weights
            )
        except Exception as exc:  # noqa: BLE001
            if getattr(self, "_jax_compiled_succeeded_once", False):
                # Compilation worked before, so this is far more likely a real
                # bug in the loss/model than an environment limitation.
                raise
            warnings.warn(
                f"Trainer(compile=True): the first jax.jit call failed "
                f"({type(exc).__name__}: {exc}). Falling back to eager "
                f"execution for the rest of training. Set compile=False to "
                f"skip this attempt next time.",
                UserWarning,
                stacklevel=3,
            )
            self._compile = False
            self._jax_step_cache = None
            # A failed trace can leave tracers bound on the model.
            self._jax_bind(params)
            return None

        self._jax_compiled_succeeded_once = True
        self._composite.record_history_from_values(breakdown)
        self._jax_params = new_params
        self._jax_opt_state = new_state
        self._jax_bind(new_params)
        total_val = float(np.asarray(total))
        bd_val = {k: float(np.asarray(v)) for k, v in breakdown.items()}
        return total_val, bd_val

    # ------------------------------------------------------------------
    # Dispatch
    # ------------------------------------------------------------------

    def _single_step(self) -> Tuple[float, Dict[str, float]]:
        n = self.backend.name
        if n == "torch":
            return self._step_torch()
        if n == "tensorflow":
            return self._step_tf()
        if n == "paddle":
            return self._step_paddle()
        if n == "jax":
            return self._step_jax()
        raise RuntimeError(f"Unknown backend '{n}'.")

    # ------------------------------------------------------------------
    # JAX initialisation helper
    # ------------------------------------------------------------------

    def init_jax(self, dummy_input: Tensor) -> None:
        """
        Initialize JAX model parameters and optimizer state explicitly.

        ``Trainer.train()`` calls this automatically on the first run, using
        collocation points (or one complete input grid for supervised FNO).
        Call it directly only when a JAX step is needed before ``train()``.
        """
        import optax
        model_params = self.model.init_jax_params(dummy_input)
        cs = getattr(self, "_coef_set", None)
        if cs is None:
            self._jax_params = model_params
        else:
            if model_params is None:
                raise RuntimeError(
                    "trainable_coefficients on JAX need a flax-backed model with a parameter "
                    "pytree (install 'physresearch[jax]')."
                )
            self._jax_params = {"model": model_params, "coef": cs.jax_init()}
            self._jax_bind(self._jax_params)
        self._jax_opt_state = self._optimizer.init(self._jax_params)

    # ------------------------------------------------------------------
    # Fine-tuning phase after the main Adam/optax warm-up.
    #
    # Real, backend-native L-BFGS on every backend:
    #   * torch      : torch.optim.LBFGS (strong-Wolfe line search)
    #   * jax        : optax.lbfgs (optax >= 0.2.0), via the standard
    #                  value_and_grad_from_state + zoom line-search pattern
    #   * tensorflow : tensorflow_probability.optimizer.lbfgs_minimize,
    #                  which requires flattening all trainable variables
    #                  into one vector (tfp's optimizer is backend-generic,
    #                  not Keras-native, so this glue is unavoidable)
    #
    # If the optional dependency for a given backend (optax>=0.2 / tfp)
    # isn't installed, we fall back to a low-LR first-order fine-tuning
    # pass rather than silently skipping the phase.
    # ------------------------------------------------------------------

    def _lbfgs_phase(self) -> None:
        # L-BFGS line searches need a fixed objective: freeze the current
        # (adapted) loss weights for the phase, then restore the strategy.
        comp = self._composite
        saved = (
            getattr(comp, "strategy", "fixed"),
            getattr(self, "_loss_strategy", "fixed"),
            getattr(self, "_jax_grad_norm", False),
        )
        if comp is not None:
            comp.strategy = "fixed"
        self._loss_strategy, self._jax_grad_norm = "fixed", False
        try:
            self._lbfgs_phase_dispatch()
        finally:
            if comp is not None:
                comp.strategy = saved[0]
            self._loss_strategy, self._jax_grad_norm = saved[1], saved[2]

    def _lbfgs_phase_dispatch(self) -> None:
        n = self.backend.name
        if n == "torch":
            self._lbfgs_phase_torch()
        elif n == "jax":
            self._lbfgs_phase_jax()
        elif n == "tensorflow":
            self._lbfgs_phase_tf()
        elif n == "paddle":
            self._lbfgs_phase_paddle()
        else:
            raise RuntimeError(f"Unknown backend '{n}'.")

    def _lbfgs_phase_paddle(self) -> None:
        """
        Paddle exposes L-BFGS only as a functional, flatten-all-params
        routine (``paddle.incubate.optimizer.functional.minimize_lbfgs``)
        with a very different calling convention from torch's stateful
        ``torch.optim.LBFGS`` (closure-based) or optax's
        ``value_and_grad_from_state`` pattern — wiring it in blind here,
        untested against this file's actual loss-closure shape, risks
        silently getting the flatten/unflatten step wrong. Rather than
        guess, this follows the same documented policy already used
        elsewhere in this method for a missing/awkward optional
        dependency: fall back to a low-LR first-order fine-tuning pass
        instead of skipping the phase silently.
        """
        warnings.warn(
            "True L-BFGS fine-tuning is not yet wired up for the paddle "
            "backend (paddle.incubate.optimizer.functional.minimize_lbfgs "
            "has a functional, flatten-all-params calling convention "
            "that needs its own tested integration, not a blind port of "
            "the torch/tf paths). Falling back to low-LR fine-tuning.",
            UserWarning,
        )
        self._fine_tune_phase_fallback()

    def _lbfgs_phase_torch(self) -> None:
        import torch
        for cb in self.callbacks:
            cb.on_lbfgs_begin(self)

        tc       = self.config.training
        lbfgs_opt = torch.optim.LBFGS(
            self._all_params(),
            max_iter    = tc.lbfgs_max_iter,
            history_size = 50,
            line_search_fn = "strong_wolfe",
        )

        def closure() -> torch.Tensor:
            lbfgs_opt.zero_grad()
            total, breakdown = self._composite()
            total.backward()
            return total

        lbfgs_opt.step(closure)

    def _lbfgs_phase_jax(self) -> None:
        try:
            import jax
            import optax
        except ImportError:
            warnings.warn(
                "optax is required for JAX L-BFGS. Falling back to "
                "low-LR fine-tuning.",
                UserWarning,
            )
            self._fine_tune_phase_fallback()
            return

        if not hasattr(optax, "lbfgs"):
            warnings.warn(
                "optax.lbfgs requires optax>=0.2.0 (install via "
                "'pip install physresearch[jax]'). Falling back to low-LR "
                "fine-tuning instead of true L-BFGS.",
                UserWarning,
            )
            self._fine_tune_phase_fallback()
            return

        params = getattr(self, "_jax_params", None)
        if params is None:
            raise RuntimeError(
                "JAX L-BFGS requires trainer.init_jax(dummy_input) to have "
                "been called before train()."
            )

        for cb in self.callbacks:
            cb.on_lbfgs_begin(self)

        tc = self.config.training

        def _loss_only(p: Any) -> Any:
            # Same side-effecting bind-then-evaluate pattern as _step_jax,
            # and the same record_history=False requirement: optax's
            # value_and_grad_from_state traces this function too, so a
            # concrete-value history append here would hit the same
            # TracerArrayConversionError _step_jax's docstring explains.
            self._jax_bind(p)
            total, _breakdown = self._composite(record_history=False)
            return total

        lbfgs_opt   = optax.lbfgs(memory_size=50)
        lbfgs_state = lbfgs_opt.init(params)
        value_and_grad_fun = optax.value_and_grad_from_state(_loss_only)

        def _iterate(p: Any, state: Any) -> Tuple[Any, Any]:
            value, grad = value_and_grad_fun(p, state=state)
            updates, state = lbfgs_opt.update(
                grad, state, p,
                value=value, grad=grad, value_fn=_loss_only,
            )
            return optax.apply_updates(p, updates), state

        # Compiled like the Adam step: eager L-BFGS on JAX is orders of magnitude slower.
        iterate = jax.jit(_iterate, **self._compile_kwargs) if self._compile else _iterate

        for i in range(tc.lbfgs_max_iter):
            try:
                params, lbfgs_state = iterate(params, lbfgs_state)
            except Exception as exc:  # noqa: BLE001
                if i or iterate is _iterate:
                    raise
                warnings.warn(
                    f"JAX L-BFGS could not be compiled ({type(exc).__name__}: {exc}); "
                    f"running it eagerly.",
                    UserWarning,
                )
                self._jax_bind(params)  # a failed trace can leave tracers bound
                iterate = _iterate
                params, lbfgs_state = iterate(params, lbfgs_state)

        self._jax_bind(params)
        self._jax_params = params
        # One concrete (non-traced) evaluation to record a final history
        # point for the L-BFGS phase — per-iteration history isn't
        # available here since `_loss_only` only returns a scalar (optax's
        # value_and_grad_from_state doesn't support has_aux breakdown the
        # way jax.value_and_grad does in _step_jax), but the phase's net
        # effect on each term is still worth one data point.
        _total, _breakdown = self._composite()

    def _lbfgs_phase_tf(self) -> None:
        try:
            import tensorflow as tf
            import tensorflow_probability as tfp
        except ImportError:
            warnings.warn(
                "tensorflow_probability is required for TensorFlow L-BFGS "
                "(install via 'pip install physresearch[tensorflow]'). Falling "
                "back to low-LR fine-tuning instead of true L-BFGS.",
                UserWarning,
            )
            self._fine_tune_phase_fallback()
            return

        for cb in self.callbacks:
            cb.on_lbfgs_begin(self)

        tc        = self.config.training
        variables = self._all_params()
        shapes    = [v.shape for v in variables]
        sizes     = [int(tf.reduce_prod(s)) for s in shapes]

        def _flatten(vars_list: List[Any]) -> Any:
            return tf.concat([tf.reshape(v, [-1]) for v in vars_list], axis=0)

        def _assign_flat(flat: Any) -> None:
            splits = tf.split(flat, sizes)
            for v, s, shp in zip(variables, splits, shapes):
                v.assign(tf.reshape(s, shp))

        def _value_and_gradients(flat_params: Any) -> Tuple[Any, Any]:
            _assign_flat(flat_params)
            with tf.GradientTape() as tape:
                for v in variables:
                    tape.watch(v)
                total, _breakdown = self._composite()
            grads = tape.gradient(total, variables)
            grads = [
                g if g is not None else tf.zeros_like(v)
                for g, v in zip(grads, variables)
            ]
            return total, _flatten(grads)

        init_position = _flatten(variables)
        results = tfp.optimizer.lbfgs_minimize(
            _value_and_gradients,
            initial_position=init_position,
            max_iterations=tc.lbfgs_max_iter,
        )
        _assign_flat(results.position)

    def _fine_tune_phase_fallback(self) -> None:
        """
        First-order fine-tuning fallback, used only when the optional
        L-BFGS dependency for the active backend (optax>=0.2 for jax,
        tensorflow_probability for tensorflow) isn't installed. Runs at
        a fixed low learning rate (1% of the scheduled base rate, floored
        at 1e-6) for `lbfgs_max_iter` steps.
        """
        tc = self.config.training
        fine_tune_lr = max(tc.learning_rate * 0.01, 1e-6)
        self._apply_lr(fine_tune_lr)

        for _ in range(tc.lbfgs_max_iter):
            self._single_step()



    # ------------------------------------------------------------------
    # RAR resampling
    # ------------------------------------------------------------------

    def _maybe_rar(self, step: int) -> None:
        tc = self.config.training
        if not tc.rar_enabled or self.residual is None:
            return
        if step == 0 or step % tc.rar_interval != 0:
            return
        self._coll = self._auto_opt.rar_resample(
            config         = self.config,
            model_fn       = self.model.model_fn,
            current_points = self._coll,
            backend        = self.backend,
            residual       = self.residual,
        )
        for cb in self.callbacks:
            cb.on_rar_step(self, step)

    # ------------------------------------------------------------------
    # Main training loop
    # ------------------------------------------------------------------

    def train(
        self,
        extra_epochs: Optional[int] = None,
        *,
        save_path: Optional[Union[str, Path]] = None,
    ) -> TrainingHistory:
        """
        Run the full training procedure defined by ``self.config``.

        Parameters
        ----------
        extra_epochs : if provided, run this many additional epochs
                       on top of config.problem.max_epochs (useful for
                       resume-from-checkpoint).
        save_path : optional checkpoint path. If provided, save the trained
                    model to this ``.npz`` path after successful training.

        Returns
        -------
        TrainingHistory
        """
        if self.config.model.arch == "spectral_element":
            history = self._train_spectral_element(extra_epochs)
            if save_path is not None:
                self.save_checkpoint(_checkpoint_base_path(save_path))
            return history

        if self.backend.name == "jax" and getattr(self, "_jax_params", None) is None:
            if self._grid_x is not None:
                dummy_input = self._grid_x[:1]
            elif self._coll is not None:
                dummy_input = self._coll
            else:
                dummy_input = self._d_pts[:1]
            self.init_jax(dummy_input)

        from physresearch.chat_setup import ensure_chat_consent
        self.chat_enabled = ensure_chat_consent()

        tc         = self.config.training
        max_epochs = (extra_epochs or 0) + self.config.problem.max_epochs
        self._t0   = time.perf_counter()
        self.diverged = False

        self._check_inverse_sensitivity()

        for cb in self.callbacks:
            cb.on_train_begin(self)

        for step in range(self._step, max_epochs):
            if self._stop_flag:
                break

            # Learning-rate schedule
            lr_now = self._auto_opt.lr_at_step(self.config, step)
            self._apply_lr(lr_now)

            # Gradient step
            total_val, bd_val = self._single_step()

            if self.nan_policy != "ignore" and not math.isfinite(total_val):
                self.diverged = True
                msg = (f"Trainer: non-finite loss ({total_val}) at step {step}; "
                       f"parameters are no longer trustworthy.")
                if self.nan_policy == "raise":
                    raise FloatingPointError(msg)
                warnings.warn(msg + " Stopping training (nan_policy='stop').",
                              RuntimeWarning, stacklevel=2)
                self._stop_flag = True
                break

            # RAR resampling
            self._maybe_rar(step)

            # Logging
            elapsed = time.perf_counter() - self._t0
            val_loss = None
            if step % self.log_every == 0:
                val_loss = self._val_loss()
            self.history.record(
                step, total_val, bd_val, lr_now, elapsed, val_loss,
                coefficients=self.coefficients,
            )

            # Callbacks
            for cb in self.callbacks:
                cb.on_epoch_end(self, step, total_val, bd_val)

            # Convergence
            if total_val < self.config.problem.target_loss:
                break

            self._step = step + 1

        # Optional L-BFGS fine-tune
        if tc.use_lbfgs_phase and not self._stop_flag:
            self._lbfgs_phase()

        for cb in self.callbacks:
            cb.on_train_end(self)

        if save_path is not None:
            self.save_checkpoint(_checkpoint_base_path(save_path))
        return self.history

    # ------------------------------------------------------------------
    # Checkpoint
    # ------------------------------------------------------------------

    def save_checkpoint(self, path: str) -> None:
        """
        Save model parameters + training state as a ``.npz`` archive.
        Backend-agnostic: everything is converted to numpy first.

        Keys are ``f"param::{name}"`` where ``name`` comes straight from
        ``self.model.named_parameters()`` — NOT re-prefixed with
        ``"param_"``, because for every non-torch backend
        ``named_parameters()`` already returns auto-generated keys of the
        form ``"param_0"``, ``"param_1"``, ... (see ``PINN.
        named_parameters``); re-prefixing those produced double-prefixed
        keys like ``"param_param_0"`` that ``load_checkpoint``'s TF branch
        then failed to match against its own (differently-derived, single-
        prefixed) key set — silently restoring nothing at all. Using the
        same ``name`` verbatim on both sides, with a separator ("::") that
        can't collide with either backend's own naming convention, is what
        actually keeps save and load in agreement.
        """
        path = str(path)
        if path.endswith(".npz"):
            path = path[:-4]
        _atomic_savez(path + ".npz", **self._snapshot_state())

    def _snapshot_state(self) -> Dict[str, np.ndarray]:
        """Copy of model (and coefficient) state as plain numpy arrays."""
        b     = self.backend
        state = {"_step": np.array(self._step)}
        for name, param in dict(self.model.named_parameters()).items():
            state[f"param::{name}"] = np.array(b.to_numpy(param), copy=True)
        cs = getattr(self, "_coef_set", None)
        if cs is not None:
            state.update({k: np.array(v, copy=True) for k, v in cs.state_arrays().items()})
        return state

    def _restore_state(self, state: Dict[str, np.ndarray]) -> None:
        """Inverse of :meth:`_snapshot_state` (shared by load_checkpoint)."""
        self._apply_state(state)

    def load_checkpoint(self, path: str) -> None:
        """
        Restore model parameters from a ``.npz`` checkpoint.
        Only PyTorch in-place copy is supported for now; JAX/TF require
        re-initialisation from the loaded arrays.
        """
        with np.load(path if path.endswith(".npz") else path + ".npz",
                     allow_pickle=False) as _npz:
            archive = {k: _npz[k] for k in _npz.files}
        self._apply_state(archive)

    def _apply_state(self, archive: Dict[str, np.ndarray]) -> None:
        self._step = int(archive["_step"])
        b          = self.backend
        prefix     = "param::"
        cs         = getattr(self, "_coef_set", None)

        if b.name == "torch":
            import torch
            # NOTE: use the model's own `.named_parameters()` (a native
            # nn.Module method every torch model here exposes — whether
            # it's the PINN/FNO wrapper's proxy or, for the
            # "spectral_element" arch, USENOCPModule itself, which has no
            # `._model` attribute at all since it *is* the nn.Module)
            # rather than reaching inside a wrapper-specific `._model`.
            # Both return references to the same underlying nn.Parameter
            # tensors, so `.copy_()` still mutates the real weights either
            # way — this is strictly more general, not a behavior change
            # for existing PINN/FNO checkpoints.
            named = dict(self.model.named_parameters())
            matched = 0
            for key, arr in archive.items():
                if key.startswith(prefix):
                    pname = key[len(prefix):]
                    if pname in named:
                        with torch.no_grad():
                            named[pname].copy_(torch.tensor(arr))
                        matched += 1
            if matched != len(named):
                warnings.warn(
                    f"load_checkpoint: restored {matched} of {len(named)} model "
                    f"parameters; the checkpoint does not match this model.",
                    RuntimeWarning, stacklevel=2,
                )
        elif b.name == "tensorflow":
            # Rebuild the *same* name -> variable mapping save_checkpoint
            # used (named_parameters() is a pure function of parameter
            # order, so calling it again here reproduces identical keys).
            named = dict(self.model.named_parameters())
            for key, arr in archive.items():
                if key.startswith(prefix):
                    pname = key[len(prefix):]
                    var = named.get(pname)
                    if var is not None:
                        var.assign(arr)
        elif b.name == "paddle":
            # Same name -> variable reconstruction as the tensorflow
            # branch (named_parameters() is a pure function of parameter
            # order). Paddle's in-place mutation API is
            # `.set_value(...)`, not `.assign(...)`/`.copy_()`.
            import paddle
            named = dict(self.model.named_parameters())
            for key, arr in archive.items():
                if key.startswith(prefix):
                    pname = key[len(prefix):]
                    var = named.get(pname)
                    if var is not None:
                        var.set_value(paddle.to_tensor(arr, dtype=var.dtype))
        elif b.name == "jax":
            # Rebuild param pytree from archive. Keys are "param::param_0",
            # "param::param_1", ... — sort by the *numeric* index, not the
            # raw string: lexicographic order puts "param::param_10" before
            # "param::param_2", silently scrambling the pytree unflatten
            # order for any model with 10+ parameters.
            import jax
            import re

            def _index(k: str) -> int:
                m = re.search(r"(\d+)$", k)
                return int(m.group(1)) if m else -1

            items = [(k, arr) for k, arr in archive.items() if k.startswith(prefix)]
            items.sort(key=lambda kv: _index(kv[0]))
            leaves = [arr for _, arr in items]
            model_tree = self._jax_params if cs is None else self._jax_params["model"]
            treedef = jax.tree_util.tree_structure(model_tree)
            restored = jax.tree_util.tree_unflatten(treedef, leaves)
            if cs is None:
                self._jax_params = restored
            else:
                cs.load_state(dict(archive))
                self._jax_params = {"model": restored, "coef": cs.jax_tree}
                self._jax_bind(self._jax_params)
        if cs is not None and b.name != "jax":
            cs.load_state(dict(archive))

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def evaluate(self, points: Tensor, reference: Any) -> Dict[str, float]:
        """Accuracy of the model against ``reference`` values at ``points``:
        ``rel_l2``, ``rel_linf``, ``rmse`` and ``r2`` (``utils.compute_metrics``)."""
        pred = np.asarray(self.backend.to_numpy(self.predict(points)))
        ref = reference if isinstance(reference, np.ndarray) else self.backend.to_numpy(reference)
        ref = np.asarray(ref)
        if ref.shape != pred.shape and ref.size == pred.size:
            ref = ref.reshape(pred.shape)
        return compute_metrics(pred, ref)

    def find_lr(
        self,
        lr_min: float = 1e-7,
        lr_max: float = 1.0,
        n_steps: int = 100,
        smooth: float = 0.8,
        diverge_factor: float = 4.0,
    ) -> Optional[float]:
        """Learning-rate range test (torch only).

        Sweeps the rate geometrically from ``lr_min`` to ``lr_max`` with real optimizer steps,
        stops early once the loss exceeds ``diverge_factor`` times its best value, and returns
        the rate at the steepest descent of the smoothed curve (``utils.suggest_lr``), or
        ``None`` if the sweep is inconclusive. Model, optimizer and loss-composite state are
        restored afterwards, so training can start as if nothing happened. The swept values
        are kept on ``trainer.lr_range_test`` as ``(lrs, losses)``.
        """
        import copy
        if self.backend.name != "torch":
            raise NotImplementedError("Trainer.find_lr is implemented for the torch backend only.")
        if not (0 < lr_min < lr_max) or n_steps < 4:
            raise ValueError("find_lr: need 0 < lr_min < lr_max and n_steps >= 4.")
        terms = self._composite.terms
        saved = (
            self._snapshot_state(),
            copy.deepcopy(self._optimizer.state_dict()),
            self._composite._step,
            [t.weight for t in terms],
            [len(t.history) for t in terms],
        )
        lrs = np.geomspace(lr_min, lr_max, int(n_steps))
        losses: List[float] = []
        best = math.inf
        try:
            for lr in lrs:
                self._apply_lr(float(lr))
                loss, _ = self._single_step()
                losses.append(loss)
                if not math.isfinite(loss) or loss > diverge_factor * best:
                    break
                best = min(best, loss)
        finally:
            state, opt_state, comp_step, weights, hist_len = saved
            self._restore_state(state)
            self._optimizer.load_state_dict(opt_state)
            self._composite._step = comp_step
            for t, w, n in zip(terms, weights, hist_len):
                t.weight = w
                del t.history[n:]
        used = lrs[:len(losses)]
        self.lr_range_test = (used, np.asarray(losses))
        return suggest_lr(used, losses, smooth)

    def predict(self, points: Tensor) -> Tensor:
        """Evaluate the trained model at ``points`` without gradient tracking."""
        b = self.backend
        with _no_grad_context(b):
            return self.model.model_fn(points)

    def predict_grid(self, grid_inputs: Tensor, trunk_points: Optional[Tensor] = None) -> Tensor:
        """Evaluate an FNO or DeepONet on input fields without gradient tracking.

        ``trunk_points`` (DeepONet only) defaults to the training query points.
        """
        if getattr(self.model, "arch", None) == "deeponet":
            y = self._trunk_pts if trunk_points is None else trunk_points
            with _no_grad_context(self.backend):
                return self.model.forward(grid_inputs, y)
        if trunk_points is not None:
            raise ValueError("predict_grid(): trunk_points is only used by DeepONet models.")
        if not hasattr(self.model, "forward") or not hasattr(self.model, "ndim"):
            raise TypeError("predict_grid() is available only for FNO models.")
        b = self.backend
        with _no_grad_context(b):
            return self.model.forward(grid_inputs)

    # ------------------------------------------------------------------
    # Cross-validation against classical solver output
    # ------------------------------------------------------------------

    def cross_validate(
        self,
        *,
        geometry: Optional[Geometry] = None,
        # -- box-domain path (geometry=None): real Dedalus --------------
        domain_type: Optional[Union[str, List[str]]] = None,
        bounds: Optional[Union[Tuple[float, float], List[Tuple[float, float]]]] = None,
        variables: Optional[List[str]] = None,
        equations: Optional[List[str]] = None,
        bcs: Optional[List[str]] = None,
        ics: Optional[Dict[str, Callable[..., np.ndarray]]] = None,
        is_complex: bool = False,
        timestepper: str = "RK443",
        stop_time: Optional[float] = None,
        pinn_output_index: Optional[Dict[str, int]] = None,
        # -- arbitrary-geometry path (geometry given): embedded-boundary FD
        pde: Optional[str] = None,
        bc_value: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        pde_params: Optional[Dict[str, float]] = None,
        source: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        ic: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        n_steps: int = 1000,
        array_module: str = "numpy",
        model_output_index: int = 0,
        eval_time: Optional[float] = None,
        # -- shared -------------------------------------------------------
        grid_points: Union[int, Sequence[int]] = 64,
        dt: float = 1e-3,
        # -- optional native solver adapter ------------------------------
        solver_method: Optional[str] = None,
        solver_equation: Optional[str] = None,
        solver_kwargs: Optional[Dict[str, Any]] = None,
        classical_result_adapter: Optional[Callable[[Any], Dict[str, Any]]] = None,
    ) -> Dict[str, float]:
        """
        Cross-validate this Trainer's model against a classical numerical
        solve of the same PDE, run by ``physresearch.solvers.solver.Solver`` —
        the real numerics, not an approximation of them. By default this
        comparison uses Dedalus for box domains and the embedded-boundary
        finite-difference solver for arbitrary geometries. Set
        ``solver_method`` to use FiPy, FEniCS/FEniCSx, Meep, or a registered
        solver adapter instead; pass its native arguments in
        ``solver_kwargs``.

        * ``geometry=None`` (default) -> a real Dedalus box solve
          (``Solver.solve_box``). Requires ``domain_type``, ``bounds``,
          variables, equations, bcs, and ics. Supports one or more
          spatial dimensions.
        * ``geometry=<a physresearch.geometry.Geometry>`` -> an embedded-
          boundary finite-difference solve on a masked N-D grid
          (``Solver.solve_geometry``), any dimension the geometry has.
          Requires ``pde`` (one of "poisson"/"helmholtz"/"heat") and
          ``bc_value``. See ``Solver.solve_geometry``'s docstring for why
          it's scoped to those PDE classes.
        * ``solver_method=<name>`` -> run another registered solver. Its
          result must contain ``coordinates`` and named ``values`` (FiPy
          already returns this format). Finite-element scalar functions are
          extracted from their dof coordinates and values. For Meep or a
          custom result layout, supply ``classical_result_adapter(result)``
          returning ``{"coordinates": [N,d], "values": {name: [N]}}``.

        For each path: the classical solve runs independently (its own
        timestepper/discretization/BC scheme), the model is evaluated at
        the classical solver's coordinates, and the return value is the L2
        error between them. Nothing about training is touched by calling
        this.

        Parameters
        ----------
        geometry     : selects the path, as above.
        domain_type, bounds, variables, equations, bcs, ics, is_complex,
        timestepper  : forwarded to ``Solver.solve_box`` (geometry=None only).
        stop_time    : evaluation time. Defaults to
            ``self.config.problem.domain.time_domain[1]`` if time-dependent,
            else 1.0 (box path) / ``n_steps * dt`` for a "heat" geometry
            solve / omitted entirely for a steady geometry solve.
        pinn_output_index : (box path) maps each Dedalus ``variables``
            name to the model's output column for that field. Defaults to
            positional order.
        pde, bc_value, pde_params, source, ic, n_steps, array_module :
            forwarded to ``Solver.solve_geometry`` (geometry given only).
        model_output_index : (geometry path) which model output column is
            being cross-validated. Default 0 (a single-output model).
        grid_points  : shared by both paths — resolution of the classical
            grid, scalar or per-axis.
        dt           : shared by both paths — timestep of the classical
            solve.
        solver_method : optional method name accepted by ``Solver.solve``.
        solver_equation : optional registered equation name, routed through
            ``register_equation_solver`` when ``solver_method`` is omitted.
        solver_kwargs : arguments forwarded to the selected native solver.
        classical_result_adapter : optional callable to normalize a native
            result into coordinates and named values; required for Meep's
            default simulation result and non-scalar FEM layouts.

        Returns
        -------
        Dict of L2 errors. The box and adapter paths return per-field keys
        (``"<var>_l2_abs"``, ``"<var>_l2_rel"``, and
        ``"<var>_n_compared"``). The legacy geometry path returns
        ``"l2_abs"``, ``"l2_rel"``, and ``"n_compared"``.
        """
        from physresearch.solvers.solver import Solver  # lazy: optional solver packages stay optional

        if solver_method is not None or solver_equation is not None:
            def _model_values(points):
                with _no_grad_context(self.backend):
                    return self.model.model_fn(points)

            return Solver.cross_validate(
                _model_values,
                self.backend,
                spatial_dims=self.config.problem.domain.spatial_dims,
                method=solver_method,
                equation=solver_equation,
                solver_kwargs=solver_kwargs,
                result_adapter=classical_result_adapter,
                variables=variables,
                output_index=pinn_output_index,
                eval_time=eval_time,
                time_domain=self.config.problem.domain.time_domain,
            )

        if geometry is not None:
            if pde is None or bc_value is None:
                raise ValueError(
                    "cross_validate(geometry=...) requires 'pde' and 'bc_value'."
                )
            points, mask, fd_values = Solver.solve_geometry(
                geometry,
                pde=pde,
                bc_value=bc_value,
                grid_points=grid_points,
                pde_params=pde_params,
                source=source,
                ic=ic,
                dt=dt,
                n_steps=n_steps,
                array_module=array_module,
            )

            query_points = points[mask]
            time_domain = self.config.problem.domain.time_domain
            if eval_time is None:
                if pde == "heat":
                    eval_time = n_steps * dt
                elif time_domain is not None:
                    eval_time = time_domain[1]

            if eval_time is not None:
                t_col = np.full((query_points.shape[0], 1), eval_time)
                query_np = np.concatenate([query_points, t_col], axis=1)
            else:
                query_np = query_points

            query = self.backend.tensor(query_np)
            pred_np = np.asarray(self.backend.to_numpy(self.model.model_fn(query)))
            if pred_np.ndim == 1:
                pred_np = pred_np.reshape(-1, 1)
            pred_vals = pred_np[:, model_output_index].reshape(-1)

            classical_vals = fd_values[mask].reshape(-1)
            abs_err = float(np.linalg.norm(pred_vals - classical_vals))
            rel_err = abs_err / (float(np.linalg.norm(classical_vals)) + 1e-12)
            return {"l2_abs": abs_err, "l2_rel": rel_err, "n_compared": int(mask.sum())}

        # -- box-domain / real-Dedalus path ---------------------------------
        missing = [
            name for name, val in [
                ("domain_type", domain_type), ("bounds", bounds),
                ("variables", variables), ("equations", equations),
                ("bcs", bcs), ("ics", ics),
            ] if val is None
        ]
        if missing:
            raise ValueError(
                f"cross_validate(geometry=None) requires {missing} "
                "(the box/Dedalus path) — or pass `geometry=` for the "
                "arbitrary-geometry path instead."
            )
        time_domain = self.config.problem.domain.time_domain
        if stop_time is None:
            stop_time = time_domain[1] if time_domain is not None else 1.0

        x_grid, classical_profiles = Solver.solve_box(
            domain_type=domain_type,
            bounds=bounds,
            grid_points=grid_points,
            variables=variables,
            equations=equations,
            bcs=bcs,
            ics=ics,
            is_complex=is_complex,
            timestepper=timestepper,
            dt=dt,
            stop_time=stop_time,
        )

        if isinstance(x_grid, (list, tuple)):
            # Dedalus returns one local coordinate grid per spatial axis.
            # Squeeze singleton broadcast axes before forming the tensor
            # product of model query points.
            axes = [np.asarray(axis).squeeze().reshape(-1) for axis in x_grid]
            coordinate_mesh = np.meshgrid(*axes, indexing="ij")
            coordinates = np.stack(
                [axis.reshape(-1) for axis in coordinate_mesh], axis=1
            )
        else:
            coordinates = np.asarray(x_grid).reshape(-1, 1)
        if time_domain is not None:
            t_col = np.full((len(coordinates), 1), stop_time)
            query_np = np.concatenate([coordinates, t_col], axis=1)
        else:
            query_np = coordinates

        query = self.backend.tensor(query_np)
        pred_np = np.asarray(self.backend.to_numpy(self.model.model_fn(query)))
        if pred_np.ndim == 1:
            pred_np = pred_np.reshape(-1, 1)

        errors: Dict[str, float] = {}
        for i, var in enumerate(variables):
            col = pinn_output_index[var] if pinn_output_index is not None else i
            classical_vals = np.asarray(classical_profiles[var]).reshape(-1)
            pred_vals = pred_np[:, col].reshape(-1)
            if pred_vals.shape != classical_vals.shape:
                raise ValueError(
                    f"cross_validate: model output column {col} for "
                    f"variable '{var}' has shape {pred_vals.shape}, but "
                    f"Dedalus's grid has shape {classical_vals.shape}. They "
                    "must match (same grid_points) to compare pointwise."
                )
            abs_err = float(np.linalg.norm(pred_vals - classical_vals))
            rel_err = abs_err / (float(np.linalg.norm(classical_vals)) + 1e-12)
            errors[f"{var}_l2_abs"] = abs_err
            errors[f"{var}_l2_rel"] = rel_err

        return errors

    def __repr__(self) -> str:
        tc = self.config.training
        return (
            f"Trainer(backend={self.backend.name}, "
            f"pde={self.config.problem.pde_name}, "
            f"step={self._step}/{self.config.problem.max_epochs}, "
            f"optimizer={tc.optimizer_name}, lr={tc.learning_rate:.2e})"
        )


# ---------------------------------------------------------------------------
# __all__
# ---------------------------------------------------------------------------

__all__ = [
    "Trainer",
    "TrainingHistory",
    "Callback",
    "EarlyStoppingCallback",
    "CheckpointCallback",
    "PrintCallback",
    "JSONLoggerCallback",
]