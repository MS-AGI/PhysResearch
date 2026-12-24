"""Registry-independent classical meshless PDE collocation.

``autosolve`` consumes the same ``residual(model_fn, points)`` contract as
``PDEResidual`` but never builds or trains a neural network. The field is a
Gaussian radial-basis expansion on a well-spread (farthest-point) set of
space-time centers, written in a *whitened reduced basis* so the unknowns are
well conditioned however wide the kernel is.

Pipeline
--------
1. ``AutoSolverOptimizer`` sizes centers, oversampled residual points,
   boundary points and the RBF width from PDE metadata (order, stiffness,
   nonlinearity, spectral bias) and the geometry dimension.
2. Centers come from farthest-point sampling over interior, boundary and
   initial/final-time candidates (space-time problems are solved globally in
   (x, t); there is no time stepping, so hyperbolic problems are handled the
   same way as elliptic ones).
3. Constraints (Dirichlet / Neumann / Robin / periodic / initial / data) are
   assembled analytically in float64 NumPy, independent of the tensor backend.
4. The PDE residual is probed through the supplied backend autodiff. If it is
   affine in the unknowns (every linear PDE) the exact Jacobian is obtained
   once and the problem is a single weighted linear least-squares solve.
   Otherwise a Levenberg-Marquardt/TRF iteration uses analytic constraint rows
   and well-scaled backend-probed PDE columns (never raw noisy finite
   differences of a float32 residual).
5. The solution is validated on *independent* residual points and the center
   count is refined automatically until the residual is small or the dense
   budget is exhausted.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import OptimizeResult, least_squares
from scipy.spatial import cKDTree

from physresearch.backends import get_backend
from physresearch.core.auto_optimizer import get_pde_meta
from physresearch.geometry import BoundaryConditionSet, Geometry

_HARD_UNKNOWN_CAP = 1536  # dense reduced-basis ceiling on total unknowns (centers * n_output)
_CONSTRAINT_WEIGHT = 100.0  # soft-constraint weight relative to the PDE block


@dataclass(frozen=True)
class AutoSolverConfig:
    """Inspectable numerical settings selected for one residual/geometry pair.

    ``n_collocation`` / ``n_boundary`` are the (oversampled) residual and
    boundary-condition sample counts; ``n_centers`` is the RBF center count.
    """

    n_collocation: int
    n_boundary: int
    rbf_epsilon: float
    rbf_ridge: float
    max_nfev: int
    tolerance: float
    max_unknowns: int
    coordinate_scales: Tuple[float, ...]
    residual_balance: bool
    adaptive_ridge: bool
    selection_reason: str
    n_centers: int = 0
    max_refinements: int = 3
    constraint_weight: float = _CONSTRAINT_WEIGHT
    adaptive_epsilon: bool = True
    user_collocation: bool = False


def _check_int(value, name: str, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or int(value) != value or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}.")
    return int(value)


class AutoSolverOptimizer:
    """Select stable, budgeted RBF settings from problem and optional metadata.

    When PDE metadata exists (registered, or provided by the residual object)
    it uses order, stiffness, nonlinearity and spectral bias; otherwise it
    falls back to geometry dimension and the requested output count.
    """

    def analyse(
        self,
        geometry: Geometry,
        *,
        n_output: int,
        pde: Optional[str] = None,
        residual: Any = None,
        time_domain: Optional[Tuple[float, float]] = None,
        has_boundary_conditions: bool = False,
        n_collocation: Optional[int] = None,
        n_boundary: Optional[int] = None,
        n_centers: Optional[int] = None,
        rbf_epsilon: Optional[float] = None,
        rbf_ridge: Optional[float] = None,
        max_nfev: int = 200,
        tolerance: float = 1e-7,
        max_unknowns: int = 768,
        residual_balance: bool = True,
        n_extra_centers: int = 0,
        max_refinements: int = 3,
    ) -> AutoSolverConfig:
        if isinstance(n_output, (bool, np.bool_)) or int(n_output) != n_output or n_output < 1:
            raise ValueError("n_output must be at least 1.")
        if (isinstance(max_nfev, (bool, np.bool_)) or int(max_nfev) != max_nfev or max_nfev < 1
                or not np.isfinite(tolerance) or tolerance <= 0
                or (rbf_ridge is not None and (not np.isfinite(rbf_ridge) or rbf_ridge < 0))):
            raise ValueError("max_nfev/tolerance must be positive and rbf_ridge non-negative.")
        if int(max_unknowns) != max_unknowns or max_unknowns < 2:
            raise ValueError("max_unknowns must be an integer of at least 2.")
        _check_int(max_refinements, "max_refinements", 0)
        _check_int(n_extra_centers, "n_extra_centers", 0)
        if time_domain is not None:
            try:
                interval = np.asarray(time_domain, dtype=np.float64)
            except (TypeError, ValueError):
                interval = np.asarray([], dtype=np.float64)
            if (interval.shape != (2,) or not np.all(np.isfinite(interval))
                    or interval[1] <= interval[0]):
                raise ValueError("time_domain must be a finite, increasing (start, stop) pair.")
            time_domain = (float(interval[0]), float(interval[1]))

        spatial_dims = geometry.dim
        dims = spatial_dims + int(time_domain is not None)
        registered_meta = get_pde_meta(pde) if pde else None
        meta = {}
        for key, default in (
            ("order", 2), ("stiff", False), ("nonlinear", False), ("spectral_bias", "mixed"),
        ):
            value = getattr(residual, key, None)
            if value is None and registered_meta is not None:
                value = getattr(registered_meta, key, default)
            meta[key] = default if value is None else value

        variable_budget = min(int(max_unknowns), _HARD_UNKNOWN_CAP)
        max_centers = variable_budget // int(n_output)
        if max_centers < 2:
            raise ValueError(
                f"n_output={n_output} exceeds the dense autosolver budget; at least two RBF "
                "centers are required. Increase max_unknowns or use a sparse discretization."
            )

        # Centers per axis (before PDE-driven adjustments); the product is the target count.
        axis_base = {1: 48, 2: 16, 3: 9, 4: 6}.get(dims, max(3, int(round(1024 ** (1.0 / dims)))))
        reasons = [f"{dims}D space-time problem"]
        spectral = str(meta["spectral_bias"]).lower()
        factor = {"low": 0.90, "mixed": 1.05, "high": 1.25}.get(spectral, 1.0)
        if meta["nonlinear"]:
            factor *= 1.10
            reasons.append("nonlinear PDE allowance")
        if meta["stiff"]:
            factor *= 0.90
            reasons.append("stiff-PDE conditioning allowance")
        order = int(meta["order"])
        if order >= 4:
            factor *= 0.75
            reasons.append(f"order-{order} derivative conditioning allowance")
        if registered_meta is not None or any(
                hasattr(residual, key) for key in ("order", "stiff", "nonlinear", "spectral_bias")):
            source = "registered" if registered_meta is not None else "residual-provided"
            reasons.append(f"{source} {spectral}-spectrum PDE metadata")
        target_centers = int(np.ceil((axis_base * factor) ** dims))

        user_centers = n_centers is not None
        if user_centers:
            n_centers = _check_int(n_centers, "n_centers", 2)
            if n_centers > max_centers:
                raise ValueError(
                    f"n_centers={n_centers} exceeds the budget of {max_centers} centers "
                    f"({variable_budget} unknowns for n_output={int(n_output)})."
                )
            reasons.append("user-specified center count")
        else:
            # start well below the target: the held-out residual drives refinement upward
            n_centers = max(2, min(int(np.ceil(0.4 * target_centers)), max_centers))

        if n_collocation is not None:
            n_interior = _check_int(n_collocation, "n_collocation", 1)
            reasons.append("user-specified interior point count")
        else:
            n_interior = int(min(max(3 * n_centers, 32), 4096))
            reasons.append("residual points oversampled 3x relative to centers")
        if n_boundary is not None:
            n_bnd = _check_int(n_boundary, "n_boundary", 0)
            reasons.append("user-specified boundary point count")
        elif has_boundary_conditions:
            surface = n_interior ** ((dims - 1) / dims) if dims > 1 else 1.0
            n_bnd = int(min(max(24, np.ceil(3.0 * surface)), 4096))
        else:
            n_bnd = 0
        if n_bnd and not has_boundary_conditions:
            raise ValueError("n_boundary requires at least one boundary condition.")

        lengths = [float(hi - lo) for lo, hi in geometry.bounds]
        if any(not np.isfinite(length) or length <= 0 for length in lengths):
            raise ValueError("Geometry bounds must have finite, positive lengths.")
        if time_domain is not None:
            lengths.append(float(time_domain[1] - time_domain[0]))

        # Nominal Gaussian width in domain-normalized coordinates (re-derived from the
        # actual center spacing at solve time unless the user fixed it).
        epsilon = float(rbf_epsilon) if rbf_epsilon is not None else 3.0 * n_centers ** (-1.0 / dims)
        if not np.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("rbf_epsilon must be positive.")
        if rbf_epsilon is not None:
            reasons.append("user-specified RBF width")
        refinements = 0 if user_centers else int(max_refinements)
        return AutoSolverConfig(
            n_collocation=n_interior,
            n_boundary=n_bnd,
            rbf_epsilon=epsilon,
            rbf_ridge=float(rbf_ridge) if rbf_ridge is not None else 0.0,
            max_nfev=int(max_nfev),
            tolerance=float(tolerance),
            max_unknowns=variable_budget,
            coordinate_scales=tuple(lengths),
            residual_balance=bool(residual_balance),
            adaptive_ridge=rbf_ridge is None,
            selection_reason="; ".join(reasons),
            n_centers=int(n_centers),
            max_refinements=refinements,
            adaptive_epsilon=rbf_epsilon is None,
            user_collocation=n_collocation is not None,
        )


# ---------------------------------------------------------------------------
# Point helpers (unchanged public behaviour)
# ---------------------------------------------------------------------------

def _as_points(value: Any, spatial_dims: int, time_domain, *, rng, append_time: bool = True):
    points = np.asarray(value, dtype=np.float64)
    if points.ndim == 1:
        points = points.reshape(1, -1)
    valid_widths = {spatial_dims, spatial_dims + 1} if time_domain is not None else {spatial_dims}
    if points.ndim != 2 or points.shape[1] not in valid_widths:
        raise ValueError(f"Points must have {sorted(valid_widths)} columns, got {points.shape}.")
    if points.shape[0] == 0 or not np.all(np.isfinite(points)):
        raise ValueError("Points must be non-empty and contain only finite coordinates.")
    if time_domain is not None and points.shape[1] == spatial_dims + 1:
        if np.any(points[:, -1] < time_domain[0]) or np.any(points[:, -1] > time_domain[1]):
            raise ValueError("Space-time points must lie within time_domain.")
    if time_domain is not None and append_time and points.shape[1] == spatial_dims:
        t0, t1 = time_domain
        points = np.concatenate([points, rng.uniform(t0, t1, (len(points), 1))], axis=1)
    return points


def _initial_points(value: Any, spatial_dims: int, time_domain):
    """Put initial-condition samples on the initial time slice when omitted."""
    points = np.asarray(value, dtype=np.float64)
    if points.ndim == 1:
        points = points.reshape(1, -1)
    valid_widths = {spatial_dims, spatial_dims + 1} if time_domain is not None else {spatial_dims}
    if points.ndim != 2 or points.shape[1] not in valid_widths:
        raise ValueError(f"Initial-condition points must have {sorted(valid_widths)} columns, got {points.shape}.")
    if points.shape[0] == 0 or not np.all(np.isfinite(points)):
        raise ValueError("Initial-condition points must be non-empty and finite.")
    if time_domain is not None and points.shape[1] == spatial_dims + 1:
        if np.any(points[:, -1] < time_domain[0]) or np.any(points[:, -1] > time_domain[1]):
            raise ValueError("Initial-condition points must lie within time_domain.")
        if not np.allclose(points[:, -1], time_domain[0]):
            raise ValueError("Initial-condition points with an explicit time column must lie at time_domain[0].")
    if time_domain is not None and points.shape[1] == spatial_dims:
        t0 = float(time_domain[0])
        points = np.concatenate([points, np.full((len(points), 1), t0)], axis=1)
    return points


def _target_array(value: Any, n: int, n_output: int, backend) -> np.ndarray:
    target = np.asarray(backend.to_numpy(value) if not isinstance(value, np.ndarray) else value)
    if target.ndim == 0:
        target = np.full((n, n_output), target.item())
    elif target.ndim == 1:
        if target.size == n:
            target = target[:, None]
        elif target.size == n_output:
            target = np.broadcast_to(target[None, :], (n, n_output))
    if target.shape[0] != n or target.shape[1] not in (1, n_output):
        raise ValueError(f"Constraint target must broadcast to ({n}, {n_output}), got {target.shape}.")
    if not np.all(np.isfinite(target)):
        raise ValueError("Constraint targets must contain only finite values.")
    return np.broadcast_to(target, (n, n_output)).astype(np.float64, copy=False)


def _deduplicate(points: np.ndarray) -> np.ndarray:
    if not len(points):
        return points
    scale = max(float(np.max(np.abs(points))), 1.0)
    return np.unique(np.round(points / scale, decimals=12), axis=0) * scale


# ---------------------------------------------------------------------------
# Numerical building blocks
# ---------------------------------------------------------------------------

def _farthest_point(points: np.ndarray, n: int, rng) -> np.ndarray:
    """Greedy maximin subset of ``points`` (rows), returned as indices."""
    n = min(int(n), len(points))
    first = int(rng.integers(len(points)))
    chosen = [first]
    dmin = np.sum((points - points[first]) ** 2, axis=1)
    for _ in range(n - 1):
        j = int(np.argmax(dmin))
        if dmin[j] <= 0:
            break
        chosen.append(j)
        dmin = np.minimum(dmin, np.sum((points - points[j]) ** 2, axis=1))
    return np.asarray(chosen, dtype=np.int64)


def _kernel_np(q: np.ndarray, c: np.ndarray, eps: float) -> np.ndarray:
    d2 = np.sum((q[:, None, :] - c[None, :, :]) ** 2, axis=-1)
    return np.exp(-d2 / (eps * eps))


def _kernel_grad_np(q: np.ndarray, c: np.ndarray, eps: float, scales: np.ndarray, dims: int) -> np.ndarray:
    """d kernel / d (physical q_k) for the first ``dims`` coordinates -> (Q, N, dims)."""
    diff = q[:, None, :] - c[None, :, :]
    k = np.exp(-np.sum(diff ** 2, axis=-1) / (eps * eps))
    return k[:, :, None] * (-2.0 * diff[:, :, :dims] / (eps * eps)) / scales[None, None, :dims]


def _backend_precision(backend) -> float:
    try:
        dtype = str(getattr(backend.tensor(np.ones(1)), "dtype", ""))
    except Exception:  # pragma: no cover - exotic backends
        return 1.2e-7
    return 2.3e-16 if "64" in dtype else 1.2e-7


@contextmanager
def _double_precision(backend):
    """Enable JAX float64 for one solve, then restore the caller's setting.

    JAX defaults to float32, which loses most of the accuracy of the dense RBF system.
    Other backends already give float64 tensors on request, so nothing changes for them.
    """
    if str(getattr(backend, "name", "")).lower() != "jax":
        yield
        return
    import jax

    previous = bool(jax.config.jax_enable_x64)
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", previous)


def _float64_dtype(backend):
    name = str(getattr(backend, "name", "")).lower()
    try:
        if name in ("torch", "pytorch"):
            import torch
            return torch.float64
        if name in ("tensorflow", "tf"):
            import tensorflow as tf
            return tf.float64
        if name == "jax":
            import jax
            if jax.config.jax_enable_x64:
                import jax.numpy as jnp
                return jnp.float64
        if name.startswith("paddle"):
            return "float64"
    except Exception:  # pragma: no cover - framework missing/misconfigured
        return None
    return None


def _tensor_factory(backend):
    """Return ``(make_tensor, is_float64)``; float64 only when the backend truly delivers it."""
    dtype = _float64_dtype(backend)
    if dtype is not None:
        def wide(x):
            return backend.tensor(np.asarray(x, dtype=np.float64), dtype=dtype)
        try:
            if "64" in str(getattr(wide(np.ones(1)), "dtype", "")):
                return wide, True
        except Exception:
            pass

    def native(x):
        return backend.tensor(np.asarray(x, dtype=np.float64))

    return native, "64" in str(getattr(native(np.ones(1)), "dtype", ""))


def _levenberg_marquardt(fun, jac, z0, *, max_nfev: int, tol: float, rcond: float):
    """Damped Gauss-Newton (Levenberg-Marquardt) with SVD solves and cost back-tracking.

    The Jacobian columns come from whitened basis functions, so the problem is
    ill-conditioned only through genuine near-null directions; those are cut by ``rcond``.
    Returns an ``OptimizeResult`` shaped like SciPy's (x, status, message, success, nfev).
    """
    z = np.asarray(z0, dtype=np.float64).copy()
    f = fun(z)
    cost = 0.5 * float(f @ f)
    nfev, mu, status, message = 1, None, 0, "maximum number of evaluations reached"
    while nfev < max_nfev:
        if cost <= 1e-30:
            status, message = 1, "residual vanished"
            break
        J = jac(z)
        U, sv, Vt = np.linalg.svd(J, full_matrices=False)
        s_max = float(sv[0]) if sv.size else 0.0
        if s_max == 0.0:
            status, message = 2, "zero Jacobian"
            break
        utf = U.T @ f
        if np.max(np.abs(J.T @ f)) <= tol * max(1.0, s_max) * max(1.0, float(np.linalg.norm(f))) * 1e-3:
            status, message = 1, "gradient tolerance satisfied"
            break
        if mu is None:
            mu = 1e-4 * s_max * s_max
        keep = sv > rcond * s_max
        accepted = False
        for _ in range(16):
            filt = np.where(keep, sv / (sv * sv + mu), 0.0)
            dz = -(Vt.T @ (filt * utf))
            try:
                f_new = fun(z + dz)
            except FloatingPointError:
                f_new = None
            nfev += 1
            if f_new is not None:
                cost_new = 0.5 * float(f_new @ f_new)
                if cost_new < cost:
                    accepted = True
                    break
            mu *= 4.0
            if nfev >= max_nfev:
                break
        if not accepted:
            status, message = 3, "no further decrease (stationary or stalled)"
            break
        small_step = float(np.linalg.norm(dz)) <= tol * (float(np.linalg.norm(z)) + tol)
        small_gain = (cost - cost_new) <= tol * cost
        z, f = z + dz, f_new
        cost = cost_new
        mu = max(mu / 5.0, 1e-14 * s_max * s_max)
        if small_step or small_gain:
            status, message = 2, "step/cost tolerance satisfied"
            break
    success = status in (1, 2, 3)
    return OptimizeResult(x=z, cost=cost, status=status, message=message, success=success, nfev=nfev)


class AutoSolver:
    """Automatically solve a supplied PDE residual by RBF collocation.

    Unknowns are coefficients of a whitened Gaussian-RBF basis. The strong-form
    residual (probed through the backend's autodiff) and all supplied
    constraints form one weighted least-squares problem: a single linear solve
    for linear PDEs, a Gauss-Newton/TRF iteration otherwise.
    """

    def __init__(
        self,
        residual: Any = None,
        geometry: Optional[Geometry] = None,
        *,
        backend: Any = "torch",
        pde: Optional[str] = None,
        residual_kwargs: Optional[Dict[str, Any]] = None,
        n_output: Optional[int] = None,
        time_domain: Optional[Tuple[float, float]] = None,
        boundary_conditions: Optional[BoundaryConditionSet] = None,
        ic_points: Any = None,
        ic_values: Any = None,
        data_points: Any = None,
        data_values: Any = None,
        n_collocation: Optional[int] = None,
        n_boundary: Optional[int] = None,
        n_centers: Optional[int] = None,
        rbf_epsilon: Optional[float] = None,
        rbf_ridge: Optional[float] = None,
        max_nfev: int = 200,
        tolerance: float = 1e-7,
        max_unknowns: int = 768,
        residual_balance: bool = True,
        initial_values: Any = 0.0,
        evaluation_points: Optional[np.ndarray] = None,
        n_evaluation: int = 1024,
        eval_time: Optional[float] = None,
        diff_mode: str = "reverse",
        seed: Optional[int] = 0,
        require_convergence: bool = True,
        optimizer: Optional[AutoSolverOptimizer] = None,
        max_refinements: int = 3,
        jacobian: str = "auto",
        continuation: Any = "auto",
    ) -> None:
        if not isinstance(geometry, Geometry):
            raise TypeError("geometry must be a physresearch.geometry.Geometry.")
        if time_domain is not None:
            try:
                interval = np.asarray(time_domain, dtype=np.float64)
            except (TypeError, ValueError):
                interval = np.asarray([], dtype=np.float64)
            if (interval.shape != (2,) or not np.all(np.isfinite(interval))
                    or interval[1] <= interval[0]):
                raise ValueError("time_domain must be a finite, increasing (start, stop) pair.")
            time_domain = (float(interval[0]), float(interval[1]))
        if (ic_points is None) != (ic_values is None):
            raise ValueError("ic_points and ic_values must be supplied together.")
        if (data_points is None) != (data_values is None):
            raise ValueError("data_points and data_values must be supplied together.")
        if boundary_conditions is not None and boundary_conditions.geometry.dim != geometry.dim:
            raise ValueError("boundary_conditions geometry dimension must match geometry.")

        if isinstance(backend, str):
            backend = get_backend(backend)
        if isinstance(residual, str):
            pde = residual
            residual = None
        if residual is None:
            if not pde:
                raise ValueError("Supply a residual callable or a registered `pde` name.")
            from physresearch.core.pde_residual import build_residual
            residual = build_residual(pde, backend, **(residual_kwargs or {}))
        elif isinstance(residual, type):
            residual = residual(backend, **(residual_kwargs or {}))
        if not callable(residual):
            raise TypeError("residual must implement residual(model_fn, points).")

        if n_output is None:
            metadata = get_pde_meta(pde) if pde else None
            n_output = metadata.n_components if metadata is not None else int(
                getattr(residual, "n_components", getattr(residual, "n_output", 1))
            )
        if isinstance(n_output, (bool, np.bool_)) or int(n_output) != n_output or n_output < 1:
            raise ValueError("n_output must be a positive integer.")
        if isinstance(n_evaluation, (bool, np.bool_)) or int(n_evaluation) != n_evaluation or n_evaluation < 1:
            raise ValueError("n_evaluation must be a positive integer.")
        if eval_time is not None:
            if not np.isfinite(eval_time):
                raise ValueError("eval_time must be finite.")
            if time_domain is None:
                raise ValueError("eval_time requires time_domain.")
            if not (time_domain[0] <= eval_time <= time_domain[1]):
                raise ValueError("eval_time must lie within time_domain.")
        self.residual = residual
        self.geometry = geometry
        self.backend = backend
        self.pde = pde
        self.n_output = int(n_output)
        self.time_domain = time_domain
        self.boundary_conditions = boundary_conditions
        self.ic_points = ic_points
        self.ic_values = ic_values
        self.data_points = data_points
        self.data_values = data_values
        self.initial_values = initial_values
        self.evaluation_points = evaluation_points
        self.n_evaluation = int(n_evaluation)
        self.eval_time = eval_time
        self.diff_mode = diff_mode
        self.seed = seed
        self.require_convergence = require_convergence
        if jacobian not in ("auto", "autodiff", "batched", "probe"):
            raise ValueError("jacobian must be 'auto', 'autodiff', 'batched' or 'probe'.")
        self.jacobian = jacobian
        if isinstance(continuation, str):
            if continuation not in ("auto", "none"):
                raise ValueError("continuation must be 'auto', 'none' or a {attribute: [easier values]} mapping.")
            self.continuation = continuation
            self._cont_stages: List[Dict[str, float]] = []
        else:
            try:
                items = {str(k): [float(x) for x in v] for k, v in dict(continuation).items()}
            except (TypeError, ValueError):
                raise ValueError("continuation mapping must be {attribute: sequence of numbers}.") from None
            if not items or len({len(v) for v in items.values()}) != 1 or not len(next(iter(items.values()))):
                raise ValueError("continuation sequences must be non-empty and of equal length.")
            missing = [k for k in items if not hasattr(residual, k)]
            if missing:
                raise ValueError(f"The residual has no attribute(s) {missing} to continue in.")
            self.continuation = "auto"
            n_st = len(next(iter(items.values())))
            self._cont_stages = [{k: v[i] for k, v in items.items()} for i in range(n_st)]
        if optimizer is not None and not isinstance(optimizer, AutoSolverOptimizer):
            raise TypeError("optimizer must be an AutoSolverOptimizer instance or None.")
        self.optimizer = optimizer or AutoSolverOptimizer()
        self.config = self.optimizer.analyse(
            geometry,
            n_output=self.n_output,
            pde=pde,
            residual=residual,
            time_domain=time_domain,
            has_boundary_conditions=bool(
                boundary_conditions is not None and boundary_conditions.conditions
            ),
            n_collocation=n_collocation,
            n_boundary=n_boundary,
            n_centers=n_centers,
            rbf_epsilon=rbf_epsilon,
            rbf_ridge=rbf_ridge,
            max_nfev=max_nfev,
            tolerance=tolerance,
            max_unknowns=max_unknowns,
            residual_balance=residual_balance,
            n_extra_centers=sum(
                len(np.asarray(points))
                for points in (ic_points, data_points) if points is not None
            ),
            max_refinements=max_refinements,
        )

    # ------------------------------------------------------------------
    # sampling
    # ------------------------------------------------------------------
    def _interior_points(self, n: int, rng) -> np.ndarray:
        """Low-discrepancy (Halton) points inside the geometry (x) times the time interval."""
        from scipy.stats import qmc

        dims = self.geometry.dim
        bounds = list(self.geometry.bounds)
        if self.time_domain is not None:
            bounds.append(self.time_domain)
        lo = np.array([b[0] for b in bounds], dtype=np.float64)
        hi = np.array([b[1] for b in bounds], dtype=np.float64)
        sampler = qmc.Halton(d=len(bounds), scramble=True, seed=int(rng.integers(2 ** 31 - 1)))
        collected: List[np.ndarray] = []
        got, draw = 0, max(2 * n, 64)
        for _ in range(60):
            pts = lo + sampler.random(draw) * (hi - lo)
            keep = pts[np.asarray(self.geometry.distance(pts[:, :dims])) < 0.0]
            if len(keep):
                collected.append(keep)
                got += len(keep)
            if got >= n:
                break
            draw = int(draw * 1.5)
        if got < n:
            raise RuntimeError("Geometry could not supply enough interior collocation points.")
        return np.concatenate(collected, axis=0)[:n]

    def _stratified_times(self, n: int, rng) -> np.ndarray:
        t0, t1 = self.time_domain
        t = (rng.permutation(n) + rng.uniform(size=n)) / n
        return (t0 + t * (t1 - t0)).reshape(-1, 1)

    # ------------------------------------------------------------------
    def solve(self) -> Dict[str, Any]:
        with _double_precision(self.backend):
            return self._solve()

    def _compiled(self, cache: Dict[Any, Any], key: str, func, *args):
        """Run ``func(*args)``, JIT-compiled on JAX (eager JAX is ~100x slower per call).

        The cache key includes the residual attributes that continuation rewrites, so a
        compiled function never holds a stale coefficient. Residuals that cannot be
        traced fall back to eager evaluation.
        """
        if str(getattr(self.backend, "name", "")).lower() != "jax" or cache.get("eager"):
            return func(*args)
        names = sorted({k for stage in (getattr(self, "_cont_stages", None) or []) for k in stage})
        full_key = (key,) + tuple(repr(getattr(self.residual, k, None)) for k in names)
        try:
            if full_key not in cache:
                cache[full_key] = self.backend.jit(func)
            return cache[full_key](*args)
        except Exception:
            out = func(*args)  # a genuine residual error is raised from here
            cache["eager"] = True
            return out

    def _solve(self) -> Dict[str, Any]:
        backend = self.backend
        cfg = self.config
        rng = np.random.default_rng(self.seed)
        dims = self.geometry.dim
        td = self.time_domain
        total_dims = dims + int(td is not None)
        n_out = self.n_output
        scales = np.asarray(cfg.coordinate_scales, dtype=np.float64)
        precision = _backend_precision(backend)
        make_tensor, wide = _tensor_factory(backend)
        state = {"make_tensor": make_tensor, "wide": wide}
        if wide:
            precision = 2.3e-16
        scales_t = None  # set per-dtype below

        # ---- sample constraint and residual points (float64 NumPy) --------
        fit_points = self._interior_points(cfg.n_collocation, rng)
        val_points = self._interior_points(max(64, cfg.n_collocation // 2), rng)

        constraint_blocks: List[Tuple[str, np.ndarray, Any, Any]] = []
        extra_pool: List[np.ndarray] = []
        if self.ic_points is not None:
            ic_pts = _initial_points(self.ic_points, dims, td)
            extra_pool.append(ic_pts)
            constraint_blocks.append(("dirichlet", ic_pts, self.ic_values, None))
        if self.data_points is not None:
            data_pts = _as_points(self.data_points, dims, td, rng=rng)
            extra_pool.append(data_pts)
            constraint_blocks.append(("dirichlet", data_pts, self.data_values, None))

        boundary_pool: List[np.ndarray] = []
        if self.boundary_conditions is not None and cfg.n_boundary:
            boundary_spatial = self.geometry.sample_boundary(cfg.n_boundary, rng=rng).astype(np.float64)
            if len(boundary_spatial) != cfg.n_boundary:
                raise RuntimeError(
                    f"Geometry supplied {len(boundary_spatial)} of {cfg.n_boundary} requested boundary points; "
                    "autosolve cannot enforce its boundary conditions reliably."
                )
            assigned = self.boundary_conditions.assign(boundary_spatial)
            conditions = {bc.name: bc for bc in self.boundary_conditions.conditions}
            unassigned = [n for n, p in assigned.items() if n in conditions and not len(p)]
            if unassigned:
                raise RuntimeError(
                    "Boundary sampling did not hit condition region(s) "
                    f"{unassigned}; increase n_boundary or broaden the regions."
                )
            for name, spatial_pts in assigned.items():
                bc = conditions.get(name)
                if bc is None or not len(spatial_pts):
                    continue
                times = None if td is None else self._stratified_times(len(spatial_pts), rng)
                pts = spatial_pts if times is None else np.concatenate([spatial_pts, times], axis=1)
                target = None if bc.kind == "periodic" else bc.value(spatial_pts)
                pair = None
                if bc.kind == "periodic":
                    pair_spatial = np.asarray(bc.pair_map(spatial_pts), dtype=np.float64)
                    if pair_spatial.shape != spatial_pts.shape or not np.all(np.isfinite(pair_spatial)):
                        raise ValueError(
                            f"Periodic pair_map for {bc.name!r} must return finite points with shape {spatial_pts.shape}."
                        )
                    pair = pair_spatial if times is None else np.concatenate([pair_spatial, times], axis=1)
                boundary_pool.extend([pts] + ([pair] if pair is not None else []))
                constraint_blocks.append((bc.kind, pts, target, (bc, pair)))

        # ---- residual-scale reference used for convergence judgement ------
        scale_ref = 1.0
        for kind, _pts, target, _extra in constraint_blocks:
            if target is not None:
                scale_ref = max(scale_ref, float(np.max(np.abs(_target_array(
                    target, len(_pts), n_out, backend)))))

        # ---- center selection ---------------------------------------------
        def make_centers(n_c: int) -> np.ndarray:
            pool_n = max(10 * n_c, 200)
            pool = [self._interior_points(int(pool_n * 0.6), rng)]
            if td is not None:
                for t_face in td:
                    face = self._interior_points(max(8, int(pool_n * 0.1)), rng)
                    face[:, -1] = t_face
                    pool.append(face)
            if cfg.n_boundary and self.boundary_conditions is not None:
                bs = self.geometry.sample_boundary(max(8, int(pool_n * 0.15)), rng=rng).astype(np.float64)
                if td is not None:
                    bs = np.concatenate([bs, self._stratified_times(len(bs), rng)], axis=1)
                pool.append(bs)
            pool.extend(extra_pool)
            pool = _deduplicate(np.concatenate(pool, axis=0))
            idx = _farthest_point(pool / scales[None, :], n_c, rng)
            return pool[idx]

        def make_basis(centers: np.ndarray, n_c: int, eps_fixed: Optional[float] = None):
            cs = centers / scales[None, :]
            if eps_fixed is not None:
                eps = float(eps_fixed)
            elif cfg.adaptive_epsilon:
                dist, _ = cKDTree(cs).query(cs, k=2)
                pos = dist[:, 1][dist[:, 1] > 0]
                h = float(np.median(pos)) if len(pos) else n_c ** (-1.0 / total_dims)
                eps = max(3.0 * h, 1e-6)
            else:
                eps = cfg.rbf_epsilon
            kernel = _kernel_np(cs, cs, eps)
            w, U = np.linalg.eigh(kernel)
            w_max = float(w[-1])
            if cfg.adaptive_ridge:
                rel = max(1e-14, (1e3 * precision) ** 2)
            else:
                rel = max(cfg.rbf_ridge, 1e-14)
            keep = w > rel * w_max
            if keep.sum() < 1:
                raise RuntimeError("RBF kernel matrix is numerically rank deficient; widen rbf_epsilon.")
            w, U = w[keep], U[:, keep]
            return cs, eps, U / np.sqrt(w), U, w, rel * w_max

        # ---- model construction through the tensor backend -------------------
        def run_level(n_c: int, eps_fixed: Optional[float] = None, warm=None) -> Dict[str, Any]:
            centers = make_centers(n_c)
            cs, eps, B, U, w, cutoff = make_basis(centers, n_c, eps_fixed)
            # keep the collocation system over-determined as the center count grows
            fp = fit_points if cfg.user_collocation or len(fit_points) >= 3 * n_c else self._interior_points(3 * n_c, rng)
            vp = val_points if len(val_points) >= max(64, (3 * n_c) // 2) else self._interior_points(max(64, (3 * n_c) // 2), rng)
            n_cent, rank = B.shape
            nz = rank * n_out

            def tensors():
                mt = state["make_tensor"]
                return mt(cs), mt(scales), mt(cs.reshape(1, n_cent, total_dims))

            ctx = {"centers_t": None}
            compiled: Dict[Any, Any] = {}

            def bind():
                compiled.clear()  # compiled closures capture the tensors below
                ctx["centers_t"], ctx["scales_t"], ctx["centers3"] = tensors()
                ctx["fit_t"] = state["make_tensor"](fp)
                ctx["val_t"] = state["make_tensor"](vp)
                ctx["both_t"] = state["make_tensor"](np.vstack([fp, vp]))
                ctx["B_t"] = state["make_tensor"](B)

            def make_model(coef: np.ndarray):
                return make_model_t(state["make_tensor"](coef))

            def make_model_t(coef_t):
                def model_fn(query):
                    nq = query / ctx["scales_t"]
                    delta = backend.reshape(nq, (-1, 1, total_dims)) - ctx["centers3"]
                    r2 = backend.sum(backend.square(delta), axis=-1)
                    return backend.matmul(backend.exp(-r2 / (eps * eps)), coef_t)

                return model_fn

            def pde_res(coef: np.ndarray, which: str = "fit") -> np.ndarray:
                points_t = ctx[{"fit": "fit_t", "val": "val_t", "both": "both_t"}[which]]
                value = self._compiled(compiled, "residual-" + which,
                                       lambda c, p: self.residual(make_model_t(c), p),
                                       state["make_tensor"](coef), points_t)
                out = np.asarray(backend.to_numpy(value), dtype=np.float64)
                if not np.all(np.isfinite(out)):
                    raise FloatingPointError("PDE residual produced NaN or infinite values.")
                return out.reshape(-1)

            bind()
            try:
                r0 = pde_res(np.zeros((n_cent, n_out)))
            except Exception:
                if not state["wide"]:
                    raise
                # float64 tensors rejected by this residual: fall back to the native dtype.
                native = lambda x: backend.tensor(np.asarray(x, dtype=np.float64))
                state.update(make_tensor=native, wide=False)
                bind()
                r0 = pde_res(np.zeros((n_cent, n_out)))
            prec = 2.3e-16 if state["wide"] or _backend_precision(backend) < 1e-10 else 1.2e-7

            def coef_of(zv: np.ndarray) -> np.ndarray:
                return B @ zv.reshape(rank, n_out)

            # constraint rows (float64, analytic) -------------------------------
            eye_out = np.eye(n_out)
            c_mats, c_rhs, c_w = [], [], []
            for kind, pts, target, extra in constraint_blocks:
                q = pts / scales[None, :]
                phi = _kernel_np(q, cs, eps)
                if kind == "periodic":
                    _bc, pair = extra
                    rows = (phi - _kernel_np(pair / scales[None, :], cs, eps)) @ B
                    rhs = np.zeros(len(pts) * n_out)
                elif kind == "dirichlet":
                    rows = phi @ B
                    rhs = _target_array(target, len(pts), n_out, backend).reshape(-1)
                else:  # neumann / robin
                    bc, _pair = extra
                    normal = np.asarray(self.geometry.normal(pts[:, :dims]), dtype=np.float64)
                    grad = _kernel_grad_np(q, cs, eps, scales, dims)
                    dn = np.einsum("qnk,qk->qn", grad, normal) @ B
                    rows = bc.coeff_a * (phi @ B) + bc.coeff_b * dn if kind == "robin" else dn
                    rhs = _target_array(target, len(pts), n_out, backend).reshape(-1)
                mat = np.kron(rows, eye_out)
                c_mats.append(mat)
                c_rhs.append(rhs)
                weight = cfg.constraint_weight
                c_w.append(weight / np.sqrt(len(rhs)) if cfg.residual_balance else weight)

            def block_w_pde(size: int) -> float:
                return 1.0 / np.sqrt(max(size, 1)) if cfg.residual_balance else 1.0

            rng_l = np.random.default_rng(rng.integers(2 ** 31 - 1))
            nfev = 1
            # ---- linearity test -----------------------------------------------------
            za, zb = rng_l.normal(size=nz), rng_l.normal(size=nz)
            ra, rb, rab = pde_res(coef_of(za)), pde_res(coef_of(zb)), pde_res(coef_of(za + zb))
            nfev += 3
            lin_err = float(np.max(np.abs(rab - ra - rb + r0))) if r0.size else 0.0
            lin_scale = float(np.max(np.abs(ra)) + np.max(np.abs(rb)) + np.max(np.abs(r0))) if r0.size else 0.0
            is_linear = lin_err <= max(1e-9, 300.0 * prec) * max(lin_scale, 1e-300)

            def probe_loop(zv: np.ndarray, base: np.ndarray, step_rel: float, which: str = "fit") -> np.ndarray:
                cols = np.empty((base.size, nz))
                for k in range(nz):
                    step = 1.0 if step_rel is None else step_rel * max(1.0, abs(zv[k]))
                    e = zv.copy()
                    e[k] += step
                    cols[:, k] = (pde_res(coef_of(e), which) - base) / step
                return cols

            # ---- Jacobian of the PDE block: backend autodiff / batched vmap / probing ----------
            jac_log: Dict[str, Any] = {"requested": self.jacobian, "used": None, "fallbacks": []}
            disabled = set()
            checked = set()
            pts_key = {"fit": "fit_t", "val": "val_t", "both": "both_t"}

            def res_flat_t(z_t, which):
                coef_t = backend.matmul(ctx["B_t"], backend.reshape(z_t, (rank, n_out)))
                return backend.reshape(self.residual(make_model_t(coef_t), ctx[pts_key[which]]), (-1,))

            def autodiff_columns(zv, base, step_rel, which):
                z_t = state["make_tensor"](zv)
                J = self._compiled(compiled, "jacobian-" + which,
                                   lambda zz: backend.jacobian(lambda z: res_flat_t(z, which), zz), z_t)
                return np.asarray(backend.to_numpy(J), dtype=np.float64).reshape(base.size, nz)

            def batched_columns(zv, base, step_rel, which):
                rows = base.size
                steps = np.ones(nz) if step_rel is None else step_rel * np.maximum(1.0, np.abs(zv))
                # each vmapped column holds ~12 (points x centers) intermediates (kernel and its derivatives)
                n_pts = int(ctx[pts_key[which]].shape[0])
                chunk = int(max(1, min(nz, 1.5e7 // max(12 * n_pts * n_cent, rows, 1))))
                one = backend.vmap(lambda z: res_flat_t(z, which))
                cols = np.empty((rows, nz))
                for start in range(0, nz, chunk):
                    idx = np.arange(start, min(nz, start + chunk))
                    Z = np.tile(zv, (len(idx), 1))
                    Z[np.arange(len(idx)), idx] += steps[idx]
                    value = self._compiled(compiled, "batched-" + which, one, state["make_tensor"](Z))
                    out = np.asarray(backend.to_numpy(value), dtype=np.float64)
                    cols[:, idx] = ((out.reshape(len(idx), rows) - base[None, :]) / steps[idx][:, None]).T
                return cols

            def derivative_ok(Jc, zv, which) -> bool:
                """Directional central-difference check of a backend-derived Jacobian."""
                if not np.all(np.isfinite(Jc)):
                    return False
                d = rng_l.normal(size=nz)
                d /= np.linalg.norm(d)
                h = 1e-6 if state["wide"] else 1e-3
                fd = (pde_res(coef_of(zv + h * d), which) - pde_res(coef_of(zv - h * d), which)) / (2.0 * h)
                tol_ = 1e-5 if state["wide"] else 3e-2
                return bool(np.linalg.norm(Jc @ d - fd) <= tol_ * np.linalg.norm(fd) + 1e-12)

            def probe_columns(zv: np.ndarray, base: np.ndarray, step_rel: float, which: str = "fit") -> np.ndarray:
                mode = self.jacobian
                if mode == "auto":
                    # reverse-mode autodiff costs ~ one sweep per residual row, probing/vmap one per unknown
                    order = ["autodiff", "batched", "probe"] if base.size <= nz else ["batched", "probe"]
                elif mode == "autodiff":
                    order = ["autodiff", "probe"]
                elif mode == "batched":
                    order = ["batched", "probe"]
                else:
                    order = ["probe"]
                for method in order:
                    if method in disabled:
                        continue
                    if method == "probe":
                        jac_log["used"] = "probe"
                        return probe_loop(zv, base, step_rel, which)
                    try:
                        Jc = (autodiff_columns if method == "autodiff" else batched_columns)(zv, base, step_rel, which)
                        if (method, which) not in checked:
                            if not derivative_ok(Jc, zv, which):
                                raise ArithmeticError("failed the directional finite-difference check")
                            checked.add((method, which))
                    except Exception as exc:  # backend lacks the transform, or it is inexact here
                        disabled.add(method)
                        jac_log["fallbacks"].append(f"{method}: {type(exc).__name__}: {str(exc)[:80]}")
                        continue
                    jac_log["used"] = method
                    return Jc
                jac_log["used"] = "probe"
                return probe_loop(zv, base, step_rel, which)

            rc = max(1e-12, 30.0 * prec)
            wp = block_w_pde(r0.size)

            def weighted_system(A_pde, rhs_pde):
                mats = [wp * A_pde] + [w_ * m for w_, m in zip(c_w, c_mats)]
                rhss = [wp * rhs_pde] + [w_ * r for w_, r in zip(c_w, c_rhs)]
                return np.vstack(mats), np.concatenate(rhss)

            reg_info = {"lambda": 0.0, "score": None}
            if is_linear:
                # One probing sweep gives the exact operator on fit AND held-out points; the
                # Tikhonov (RKHS-norm) weight is then chosen on the held-out residual only.
                r0_all = pde_res(np.zeros((n_cent, n_out)), "both")
                n_fit_rows = r0.size
                A_all = probe_columns(np.zeros(nz), r0_all, None, "both")
                nfev += nz
                A_pde, A_val = A_all[:n_fit_rows], A_all[n_fit_rows:]
                r0_val = r0_all[n_fit_rows:]
                Aw, bw = weighted_system(A_pde, -r0)
                U_, s_, Vt_ = np.linalg.svd(Aw, full_matrices=False)
                utb = U_.T @ bw
                s_max = float(s_[0]) if s_.size else 1.0
                lams = [0.0] + list(s_max ** 2 * np.logspace(-16, -2, 15))
                trials = []
                for lam in lams:
                    keep_s = s_ > rc * s_max
                    denom = s_ * s_ + lam
                    filt = np.zeros_like(s_)
                    ok = keep_s & (denom > 0)
                    filt[ok] = s_[ok] / denom[ok]
                    z_try = Vt_.T @ (filt * utb)
                    val_rms = float(np.sqrt(np.mean((A_val @ z_try + r0_val) ** 2))) if r0_val.size else 0.0
                    fit_rms = float(np.sqrt(np.mean((A_pde @ z_try + r0) ** 2)))
                    con = max((float(np.max(np.abs(m @ z_try - r))) for m, r in zip(c_mats, c_rhs) if r.size), default=0.0)
                    trials.append((lam, val_rms, fit_rms, con, z_try))
                best_val = min(t[1] for t in trials)
                # prefer the strongest regularisation that is within 10% of the best held-out score
                pick = max((t for t in trials if t[1] <= 1.1 * best_val + 1e-300), key=lambda t: t[0])
                z = pick[4]
                reg_info = {"lambda": float(pick[0] / (s_max ** 2)) if s_max > 0 else 0.0, "score": pick[1]}
                pde_fit = A_pde @ z + r0
                status, message = 1, "Linear least-squares solve with held-out Tikhonov selection."
                success = True
            else:
                # start: constraints-only fit (or user-provided nodal values)
                init = np.asarray(self.initial_values, dtype=np.float64)
                if init.ndim == 0 and init.item() == 0.0 and c_mats:
                    Cm = np.vstack([w_ * m for w_, m in zip(c_w, c_mats)])
                    cb = np.concatenate([w_ * r for w_, r in zip(c_w, c_rhs)])
                    # minimum-norm fit in the whitened (RKHS-orthonormal) basis = smoothest interpolant;
                    # column scaling would favour the high-frequency directions and start far off
                    z0 = np.linalg.lstsq(Cm, cb, rcond=rc)[0]
                elif init.ndim == 0:
                    z0 = np.full(nz, 0.0) if init.item() == 0.0 else (B.T @ np.full((n_cent, n_out), init.item())).reshape(-1)
                elif init.shape == (n_cent, n_out):
                    z0 = (B.T @ init).reshape(-1)
                else:
                    raise ValueError(
                        f"initial_values must be scalar or shape ({n_cent}, {n_out}) for this center count."
                    )
                # better initial guess: carry the previous level's field onto the new centers
                warm_used = False
                if warm is not None and init.ndim == 0 and init.item() == 0.0:
                    cs_old, coef_old, eps_old = warm
                    vals = _kernel_np(cs, cs_old, eps_old) @ coef_old
                    M = _kernel_np(cs, cs, eps) @ B
                    z_w = np.linalg.lstsq(M, vals, rcond=1e-10)[0].reshape(-1)
                    warm_ok = bool(np.all(np.isfinite(z_w)))
                else:
                    warm_ok = False
                evals = {"n": 0}
                homotopy = {"ref": None, "lam": 1.0}

                def fun(zv):
                    evals["n"] += 1
                    pr = pde_res(coef_of(zv))
                    if homotopy["ref"] is not None:  # Newton homotopy: R(z) - (1 - lam) R(z_ref)
                        pr = pr - (1.0 - homotopy["lam"]) * homotopy["ref"]
                    parts = [wp * pr]
                    parts += [w_ * (m @ zv - r) for w_, m, r in zip(c_w, c_mats, c_rhs)]
                    return np.concatenate(parts)

                def jac(zv):
                    base = pde_res(coef_of(zv))
                    evals["n"] += 1
                    J = probe_columns(zv, base, float(np.sqrt(prec)))
                    evals["n"] += nz
                    return np.vstack([wp * J] + [w_ * m for w_, m in zip(c_w, c_mats)])

                def run_lm(zs, budget):
                    return _levenberg_marquardt(fun, jac, zs, max_nfev=budget, tol=cfg.tolerance, rcond=rc)

                def worst(zv, lam=1.0):
                    """Largest unweighted PDE/constraint residual at ``zv`` (homotopy-shifted when lam < 1)."""
                    pr = pde_res(coef_of(zv))
                    if homotopy["ref"] is not None:
                        pr = pr - (1.0 - lam) * homotopy["ref"]
                    cr = [float(np.max(np.abs(m @ zv - r))) for m, r in zip(c_mats, c_rhs) if r.size]
                    return max([float(np.max(np.abs(pr))) if pr.size else 0.0] + cr)

                thr = max(cfg.tolerance * 10.0, 1e-6, 1e-3 * max(scale_ref, float(np.max(np.abs(r0))) if r0.size else 0.0))
                cont_log: Dict[str, Any] = {"nonlinear": True, "warm_start": False, "parameter_stages": 0,
                                            "homotopy": {"used": False}}
                z_start = z0
                if warm_ok and 0.5 * float(np.sum(fun(z_w) ** 2)) < 0.5 * float(np.sum(fun(z0) ** 2)):
                    z_start, warm_used = z_w, True
                    cont_log["warm_start"] = True

                # (1) user-requested parameter continuation: easier problems first, warm-started
                z_cur = z_start
                if self._cont_stages:
                    originals = {k: getattr(self.residual, k) for k in self._cont_stages[0]}
                    try:
                        for stage in self._cont_stages:
                            for k, v in stage.items():
                                setattr(self.residual, k, v)
                            z_cur = run_lm(z_cur, cfg.max_nfev).x
                            cont_log["parameter_stages"] += 1
                    finally:
                        for k, v in originals.items():
                            setattr(self.residual, k, v)
                # (2) the target problem
                fit = run_lm(z_cur, cfg.max_nfev)
                z = fit.x
                status, message, success = int(fit.status), str(fit.message), bool(fit.success)
                # (3) automatic Newton-homotopy fallback when the direct solve did not converge
                if self.continuation == "auto" and worst(z) > thr:
                    homotopy["ref"] = pde_res(coef_of(z_start))
                    lam, dl, steps, zc, last = 0.0, 0.25, 0, z_start, None
                    while lam < 1.0 and steps < 60 and dl >= 1e-3:
                        steps += 1
                        trial = min(1.0, lam + dl)
                        homotopy["lam"] = trial
                        ft = run_lm(zc, max(20, cfg.max_nfev // 4))
                        if worst(ft.x, trial) <= (thr if trial >= 1.0 else 10.0 * thr):
                            lam, zc, last = trial, ft.x, ft
                            dl = min(dl * 1.5, 0.5)
                        else:
                            dl *= 0.5
                    homotopy["lam"] = 1.0
                    cand_err = worst(zc, 1.0) if lam >= 1.0 else np.inf
                    homotopy["ref"] = None
                    cont_log["homotopy"] = {"used": True, "lambda_reached": float(lam), "steps": steps}
                    if lam >= 1.0 and cand_err < worst(z):
                        z = zc
                        status, message, success = 1, "Newton-homotopy continuation converged", True
                        cont_log["homotopy"]["accepted"] = True
                nfev += evals["n"]
                pde_fit = pde_res(coef_of(z))

            coef = coef_of(z)
            c_res = [m @ z - r for m, r in zip(c_mats, c_rhs)]
            constraint_inf = max((float(np.max(np.abs(c))) for c in c_res if c.size), default=0.0)
            pde_inf = float(np.max(np.abs(pde_fit))) if pde_fit.size else 0.0
            val_res = pde_res(coef, "val")
            val_inf = float(np.max(np.abs(val_res))) if val_res.size else 0.0
            residual_norm = max(pde_inf, constraint_inf, val_inf)
            scale = max(scale_ref, float(np.max(np.abs(r0))) if r0.size else 0.0)
            return {
                "n_centers": n_cent, "rank": rank, "eps": eps, "cutoff": cutoff,
                "centers": centers, "coef": coef, "z": z, "B": B, "U": U, "w": w,
                "linear": is_linear, "success": success, "status": status, "message": message,
                "nfev": nfev, "residual_norm": residual_norm, "pde_inf": pde_inf,
                "constraint_inf": constraint_inf, "validation_inf": val_inf, "scale": scale,
                "cs": cs, "make_model": make_model, "reg": reg_info, "jac": jac_log, "cont": (cont_log if not is_linear else {"nonlinear": False}), "score": (reg_info["score"] if reg_info["score"] is not None else val_inf),
            }

        # ---- kernel-width selection on a small pilot level -----------------------
        sweep: List[Dict[str, float]] = []
        eps_star: Optional[float] = None
        if cfg.adaptive_epsilon:
            n_pilot = int(max(8, min(64, max(cfg.n_centers, 32), max(2, cfg.max_unknowns // n_out))))
            grid = [0.7, 0.5, 1.0, 0.35, 1.4]
            k = 0
            while k < len(grid):
                e = grid[k]
                k += 1
                try:
                    pilot = run_level(n_pilot, eps_fixed=e)
                except Exception:  # an ill-conditioned width is simply skipped
                    continue
                sweep.append({"eps": e, "score": float(pilot["score"]), "val_inf": float(pilot["validation_inf"])})
                if k == 1 and not pilot["linear"]:
                    grid = [0.7, 0.5, 1.0]  # nonlinear pilots are expensive: probe fewer widths
            # sharp features need narrower kernels than the default grid: keep shrinking the width
            # while the held-out score is still best at the smallest width tried
            for _ in range(5):
                if not sweep:
                    break
                lowest = min(r["eps"] for r in sweep)
                if lowest <= 0.08 or min(sweep, key=lambda r: r["score"])["eps"] > lowest + 1e-12:
                    break
                e = round(lowest * 0.7, 4)
                try:
                    pilot = run_level(n_pilot, eps_fixed=e)
                except Exception:
                    break
                sweep.append({"eps": e, "score": float(pilot["score"]), "val_inf": float(pilot["validation_inf"])})
            if sweep:
                eps_star = min(sweep, key=lambda r: r["score"])["eps"]

        # ---- refinement loop over center counts -----------------------------------
        n_levels = [cfg.n_centers]
        max_centers = max(2, cfg.max_unknowns // n_out)
        grow = cfg.n_centers
        for _ in range(cfg.max_refinements):
            grow = min(max_centers, int(np.ceil(grow * 1.6)))
            if grow > n_levels[-1]:
                n_levels.append(grow)
        tried: List[Dict[str, Any]] = []
        best = None
        warm_prev = None
        for n_c in n_levels:
            level = run_level(n_c, eps_fixed=eps_star, warm=warm_prev)
            warm_prev = None if level["linear"] else (level["cs"], level["coef"], level["eps"])
            threshold = max(cfg.tolerance * 10.0, 1e-6, 1e-3 * level["scale"])
            level["converged"] = bool(level["success"] and level["residual_norm"] <= threshold)
            tried.append({k: level[k] for k in (
                "n_centers", "rank", "eps", "linear", "residual_norm", "pde_inf",
                "constraint_inf", "validation_inf", "converged")})
            if best is None or level["residual_norm"] < best["residual_norm"]:
                best = level
            if level["converged"]:
                best = level
                break
        assert best is not None
        if self.require_convergence and not best["converged"]:
            raise RuntimeError(
                f"AutoSolver did not converge: {best['message']}; max residual={best['residual_norm']:.3e} "
                f"(PDE {best['pde_inf']:.2e}, constraints {best['constraint_inf']:.2e}, "
                f"validation {best['validation_inf']:.2e}) after centers {[t['n_centers'] for t in tried]}. "
                "Raise max_unknowns, relax tolerance, or adjust constraints."
            )

        # ---- evaluation ------------------------------------------------------------
        if self.evaluation_points is None:
            eval_spatial = self.geometry.sample_interior(self.n_evaluation, rng=rng).astype(np.float64)
            if len(eval_spatial) < 1:
                raise RuntimeError("Geometry could not supply evaluation points.")
            eval_points = _as_points(eval_spatial, dims, td, rng=rng)
            if td is not None and self.eval_time is not None:
                eval_points[:, -1] = self.eval_time
        else:
            eval_points = _as_points(self.evaluation_points, dims, td, rng=rng)
        cs_best = best["cs"]
        eps_best = best["eps"]
        # float64 evaluation independent of the tensor backend's dtype
        pred = _kernel_np(eval_points / scales[None, :], cs_best, eps_best) @ best["coef"]
        pred = np.asarray(pred)
        if pred.ndim == 1:
            pred = pred[:, None]
        centers_np = best["centers"]
        nodal = _kernel_np(cs_best, cs_best, eps_best) @ best["coef"]

        # model_fn evaluated through the backend (differentiable), for downstream use
        make_tensor_final = state["make_tensor"]
        centers3_t = make_tensor_final(cs_best.reshape(1, len(cs_best), total_dims))
        scales_final = make_tensor_final(scales)
        coef_final = make_tensor_final(best["coef"])

        jax_backend = str(getattr(backend, "name", "")).lower() == "jax"
        constants_np = (np.asarray(scales, dtype=np.float64),
                        np.asarray(cs_best, dtype=np.float64).reshape(1, len(cs_best), total_dims),
                        np.asarray(best["coef"], dtype=np.float64))

        def model_fn(query):
            if jax_backend:  # x64 is restored after the solve: follow the query's dtype
                s_t, c_t, w_t = (backend.tensor(a, dtype=query.dtype) for a in constants_np)
            else:
                s_t, c_t, w_t = scales_final, centers3_t, coef_final
            delta = backend.reshape(query / s_t, (-1, 1, total_dims)) - c_t
            r2 = backend.sum(backend.square(delta), axis=-1)
            return backend.matmul(backend.exp(-r2 / (eps_best * eps_best)), w_t)

        declared_names = getattr(self.residual, "fields", None)
        if declared_names is not None and len(declared_names) == self.n_output:
            output_names = list(declared_names)
        else:
            output_names = ["u"] if self.n_output == 1 else [f"u{i}" for i in range(self.n_output)]
        optimizer_result = OptimizeResult(
            x=best["z"], success=bool(best["success"]), status=best["status"], message=best["message"],
            nfev=best["nfev"], linear=best["linear"], rank=best["rank"],
        )
        return {
            "coordinates": eval_points,
            "values": {name: pred[:, i] for i, name in enumerate(output_names)},
            "model_fn": model_fn,
            "centers": centers_np,
            "nodal_values": nodal,
            "optimizer_result": optimizer_result,
            "config": cfg,
            "optimizer": self.optimizer,
            "residual_norm": best["residual_norm"],
            "validation_residual_norm": best["validation_inf"],
            "effective_rbf_epsilon": eps_best,
            "effective_rbf_ridge": best["cutoff"],
            "diagnostics": {"continuation": best["cont"], "jacobian": best["jac"], "epsilon_sweep": sweep, "levels": tried, "linear": best["linear"], "rank": best["rank"], "regularization": best["reg"],
                            "float64_tensors": bool(state["wide"])},
        }


def autosolve(
    residual: Any = None,
    geometry: Optional[Geometry] = None,
    **kwargs,
) -> Dict[str, Any]:
    """Convenience pipeline for registered or caller-supplied PDE residuals."""
    return AutoSolver(residual, geometry, **kwargs).solve()