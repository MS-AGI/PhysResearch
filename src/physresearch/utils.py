"""
physresearch/utils.py

Cross-cutting utility functions for PhysResearch.

Sections
--------
1.  Sampling strategies       — Latin Hypercube, Sobol, uniform, adaptive
2.  Normalisation helpers     — input/output min-max & z-score scalers
3.  Metrics                   — L2 relative error, L∞, RMSE, R²
4.  Domain utilities          — boundary extraction, distance functions
5.  Reproducibility           — global seed setting across all backends
6.  Logging                   — structured JSON logger + TensorBoard shim
7.  Dtype / device helpers    — safe casting, device introspection
8.  Miscellaneous             — timer, progress bar, flatten/unflatten dicts
9.  Arbitrary geometry        — re-exported from ``geometry.py``: SDF
                                 primitives, CSG (union/intersection/
                                 difference), user-defined shapes written
                                 directly in code, mesh files uploaded by
                                 the user (.stl/.obj/.ply/.off), and a
                                 boundary-condition system (Dirichlet /
                                 Neumann / Robin / periodic) that works on
                                 any of the above. See geometry.py for the
                                 full implementation and docstrings — kept
                                 in its own module since it's a large,
                                 self-contained subsystem, and re-exported
                                 here so `from physresearch.utils import *`
                                 keeps working the way it always has.
10. Training tools            — gradient combination (ConFIG/PCGrad), causal weights,
                                 operator losses, RAD/RAR-D sampling, LR range test
"""
from __future__ import annotations

import json
import logging
import math
import random
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Generator, List, Optional, Sequence, Tuple, Union

import numpy as np

from ._rng import RNGLike, resolve_rng as _resolve_rng
from .geometry import (
    Geometry,
    box, ball, ellipsoid, cylinder, torus, capsule, half_space, polygon,
    translate, scale, rotate2d, rotate3d,
    union, intersection, difference, invert, smooth_union, smooth_difference,
    custom_geometry, geometry_from_file,
    BoundaryCondition, BoundaryConditionSet, face_region, everywhere,
)

# ---------------------------------------------------------------------------
# Module logger
# ---------------------------------------------------------------------------

_logger = logging.getLogger("physresearch")
_logger.setLevel(logging.INFO)
if not _logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("[PhysResearch %(levelname)s] %(message)s"))
    _logger.addHandler(_h)


# ============================================================================
# 1. Sampling
# ============================================================================

def sample_uniform(
    bounds: List[Tuple[float, float]],
    n: int,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Draw ``n`` points uniformly from the hyper-rectangle defined by ``bounds``.

    Parameters
    ----------
    bounds : list of (lo, hi) per dimension
    n      : number of points
    rng    : numpy Generator or int seed.  ``None`` derives a fresh Generator from
             NumPy's global stream, so results follow ``set_global_seed``.

    Returns
    -------
    np.ndarray of shape (n, d)
    """
    rng = _resolve_rng(rng)
    d   = len(bounds)
    pts = np.empty((n, d), dtype=np.float32)
    for i, (lo, hi) in enumerate(bounds):
        pts[:, i] = rng.uniform(lo, hi, n)
    return pts


def sample_lhs(
    bounds: List[Tuple[float, float]],
    n: int,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Latin Hypercube Sampling — better space-filling than pure random.

    Each dimension is divided into ``n`` equal intervals; exactly one
    sample falls in each interval per dimension, chosen uniformly within it.
    """
    rng = _resolve_rng(rng)
    d   = len(bounds)
    pts = np.empty((n, d), dtype=np.float32)
    for i, (lo, hi) in enumerate(bounds):
        cuts   = np.linspace(lo, hi, n + 1)
        lo_v   = cuts[:-1]
        hi_v   = cuts[1:]
        sample = rng.uniform(lo_v, hi_v)
        pts[:, i] = rng.permutation(sample)
    return pts


def sample_sobol(
    bounds: List[Tuple[float, float]],
    n: int,
    skip: int = 1,
    rng: RNGLike = None,
) -> np.ndarray:
    """
    Quasi-random Sobol sequence sampling.
    Requires ``scipy >= 1.7``.

    Parameters
    ----------
    bounds : list of (lo, hi)
    n      : number of points  (will be rounded up to next power of 2)
    skip   : number of initial Sobol points to skip (reduces correlation artefacts)
    rng    : Generator or int seed for the scrambling (``None``: follows the global seed)
    """
    rng = _resolve_rng(rng)
    try:
        from scipy.stats.qmc import Sobol
    except ImportError:
        _logger.warning(
            "scipy.stats.qmc not available; falling back to LHS sampling."
        )
        return sample_lhs(bounds, n, rng=rng)

    d       = len(bounds)
    n_pow2  = int(2 ** math.ceil(math.log2(max(n + skip, 2))))
    sampler = Sobol(d=d, scramble=True, seed=rng)
    raw     = sampler.random_base2(m=int(math.log2(n_pow2)))[skip : skip + n]

    pts = np.empty((len(raw), d), dtype=np.float32)
    for i, (lo, hi) in enumerate(bounds):
        pts[:, i] = lo + (hi - lo) * raw[:, i]
    return pts


def sample_boundary(
    bounds: List[Tuple[float, float]],
    n: int,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Sample ``n`` points on the boundary of a hyper-rectangle.
    Each point is placed on a randomly selected face; coordinates on
    non-selected dimensions are drawn uniformly from their range.
    """
    rng = _resolve_rng(rng)
    d   = len(bounds)
    pts: List[np.ndarray] = []

    for _ in range(n):
        pt  = np.array([rng.uniform(lo, hi) for lo, hi in bounds], dtype=np.float32)
        dim = int(rng.integers(0, d))
        lo, hi = bounds[dim]
        pt[dim] = lo if rng.random() < 0.5 else hi
        pts.append(pt)

    return np.stack(pts, axis=0)


def sample_initial_condition(
    spatial_bounds: List[Tuple[float, float]],
    t0: float,
    n: int,
    method: str = "lhs",
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Sample ``n`` points on the initial-time hyperplane t = t0.
    The returned array has shape (n, d+1) with the last column = t0.
    """
    rng = _resolve_rng(rng)
    fn  = {"lhs": sample_lhs, "uniform": sample_uniform, "sobol": sample_sobol}
    if method not in fn:
        raise ValueError(f"Unknown method '{method}'. Choose from {list(fn)}.")

    spatial = fn[method](spatial_bounds, n, rng=rng)

    t_col = np.full((len(spatial), 1), t0, dtype=np.float32)
    return np.concatenate([spatial, t_col], axis=1)


def sample_adaptive(
    model_fn: Callable[[np.ndarray], np.ndarray],
    residual_fn: Callable[[np.ndarray], np.ndarray],
    bounds: List[Tuple[float, float]],
    n_add: int,
    n_candidates: int = 10_000,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Residual-driven adaptive sampling (numpy-only version, no backend needed).

    Evaluates the residual at ``n_candidates`` random points and returns
    the ``n_add`` points with the highest residual magnitude.

    Useful for pre-training seeding or pure-numpy workflows.
    """
    rng  = _resolve_rng(rng)
    cand = sample_uniform(bounds, n_candidates, rng=rng)
    res  = residual_fn(cand)
    if res.ndim > 1:
        mag = np.mean(res ** 2, axis=-1)
    else:
        mag = res ** 2
    idx = np.argsort(mag)[::-1][:n_add]
    return cand[idx]


# ============================================================================
# 2. Normalisation
# ============================================================================

@dataclass
class MinMaxScaler:
    """
    Per-feature min-max normalisation to [out_min, out_max].
    Fit on numpy arrays; transform returns numpy arrays.
    """
    out_min: float = 0.0
    out_max: float = 1.0
    _data_min: Optional[np.ndarray] = field(default=None, repr=False)
    _data_max: Optional[np.ndarray] = field(default=None, repr=False)

    def fit(self, X: np.ndarray) -> "MinMaxScaler":
        self._data_min = X.min(axis=0)
        self._data_max = X.max(axis=0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self._data_min is None:
            raise RuntimeError("Call fit() before transform().")
        scale = (self.out_max - self.out_min) / (
            self._data_max - self._data_min + 1e-12
        )
        return self.out_min + (X - self._data_min) * scale

    def inverse_transform(self, X_scaled: np.ndarray) -> np.ndarray:
        if self._data_min is None:
            raise RuntimeError("Call fit() before inverse_transform().")
        scale = (self._data_max - self._data_min) / (
            self.out_max - self.out_min + 1e-12
        )
        return self._data_min + (X_scaled - self.out_min) * scale

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


@dataclass
class ZScoreScaler:
    """
    Per-feature z-score standardisation: (X - μ) / σ.
    """
    _mean: Optional[np.ndarray] = field(default=None, repr=False)
    _std:  Optional[np.ndarray] = field(default=None, repr=False)

    def fit(self, X: np.ndarray) -> "ZScoreScaler":
        self._mean = X.mean(axis=0)
        self._std  = X.std(axis=0) + 1e-12
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self._mean is None:
            raise RuntimeError("Call fit() before transform().")
        return (X - self._mean) / self._std

    def inverse_transform(self, X_scaled: np.ndarray) -> np.ndarray:
        if self._mean is None:
            raise RuntimeError("Call fit() before inverse_transform().")
        return X_scaled * self._std + self._mean

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


# ============================================================================
# 3. Metrics
# ============================================================================

def relative_l2_error(
    prediction: np.ndarray,
    reference: np.ndarray,
    epsilon: float = 1e-12,
) -> float:
    """
    Relative L² error: ||u_pred - u_ref||₂ / (||u_ref||₂ + ε).
    """
    num = float(np.sqrt(np.sum((prediction - reference) ** 2)))
    den = float(np.sqrt(np.sum(reference ** 2))) + epsilon
    return num / den


def relative_linf_error(
    prediction: np.ndarray,
    reference: np.ndarray,
    epsilon: float = 1e-12,
) -> float:
    """Relative L∞ error."""
    return float(np.max(np.abs(prediction - reference))) / (
        float(np.max(np.abs(reference))) + epsilon
    )


def rmse(prediction: np.ndarray, reference: np.ndarray) -> float:
    """Root mean squared error."""
    return float(np.sqrt(np.mean((prediction - reference) ** 2)))


def r_squared(prediction: np.ndarray, reference: np.ndarray) -> float:
    """
    Coefficient of determination R² = 1 - SS_res / SS_tot.
    R² = 1 → perfect fit; R² < 0 → worse than the mean predictor.
    """
    ss_res = float(np.sum((reference - prediction) ** 2))
    ss_tot = float(np.sum((reference - reference.mean()) ** 2)) + 1e-12
    return 1.0 - ss_res / ss_tot


def compute_metrics(
    prediction: np.ndarray,
    reference: np.ndarray,
) -> Dict[str, float]:
    """Return all standard metrics as a dict."""
    return {
        "rel_l2":   relative_l2_error(prediction, reference),
        "rel_linf": relative_linf_error(prediction, reference),
        "rmse":     rmse(prediction, reference),
        "r2":       r_squared(prediction, reference),
    }


# ============================================================================
# 4. Domain utilities
# ============================================================================

def rectangular_distance_fn(
    bounds: List[Tuple[float, float]],
) -> Callable[[np.ndarray], np.ndarray]:
    """
    Build a smooth distance-to-boundary function for a hyper-rectangle.

    D(x) = ∏_i (x_i - lo_i)(hi_i - x_i)   (product of linear factors)

    D = 0 on ∂Ω, D > 0 in Ω interior.  Used for hard Dirichlet constraints.
    """
    def _dist(x: np.ndarray) -> np.ndarray:
        d = np.ones(x.shape[0], dtype=np.float32)
        for i, (lo, hi) in enumerate(bounds):
            d *= (x[:, i] - lo) * (hi - x[:, i])
        return d
    return _dist


def spherical_distance_fn(
    center: Sequence[float],
    radius: float,
) -> Callable[[np.ndarray], np.ndarray]:
    """
    Smooth distance function for a d-dimensional ball:
    D(x) = R² - ||x - c||²   (zero on sphere, positive inside).
    """
    c = np.array(center, dtype=np.float32)
    def _dist(x: np.ndarray) -> np.ndarray:
        return radius ** 2 - np.sum((x - c) ** 2, axis=-1)
    return _dist


def extract_boundary_points(
    interior: np.ndarray,
    bounds: List[Tuple[float, float]],
    tol: float = 1e-4,
) -> np.ndarray:
    """
    Extract points from ``interior`` that lie within ``tol`` of any face.
    """
    mask = np.zeros(len(interior), dtype=bool)
    for i, (lo, hi) in enumerate(bounds):
        mask |= (np.abs(interior[:, i] - lo) < tol)
        mask |= (np.abs(interior[:, i] - hi) < tol)
    return interior[mask]


# ============================================================================
# 5. Reproducibility
# ============================================================================

_SEED_ALIASES = {
    "torch": "torch", "pytorch": "torch",
    "jax": "jax",
    "tensorflow": "tensorflow", "tf": "tensorflow",
    "paddle": "paddle", "paddlepaddle": "paddle",
}
_DEFAULT_SEED_TARGETS = ("torch", "jax", "tensorflow", "paddle")


def _seed_framework(name: str, seed: int) -> None:
    """Seed one framework by name; silently skip it when it is not installed."""
    try:
        if name == "torch":
            import torch
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
        elif name == "jax":
            import jax
            # JAX has no global RNG: randomness comes from explicit PRNG keys
            # (a JAXBackend resets its own key in ``backend.seed``).  Just pin
            # the key implementation so keys are portable across runs.
            jax.config.update("jax_default_prng_impl", "threefry2x32")
        elif name == "tensorflow":
            import tensorflow as tf
            tf.random.set_seed(seed)
        elif name == "paddle":
            import paddle
            paddle.seed(seed)
    except ImportError:
        pass


def set_global_seed(
    seed: int,
    backends: Union[None, str, Any, Sequence[Union[str, Any]]] = None,
    *,
    deterministic: bool = True,
) -> None:
    """
    Seed Python, NumPy and the deep-learning frameworks for reproducibility.

    This is the single seeding entry point used by the library
    (``physresearch.set_global_seed`` and ``Trainer(seed=...)``).

    Parameters
    ----------
    seed          : integer seed value
    backends      : what to seed besides Python's ``random`` and NumPy.

                    * ``None`` (default): every installed framework
                      (torch, jax, tensorflow, paddle).
                    * a backend name (``"torch"``, ``"jax"``, ``"tensorflow"``
                      / ``"tf"``, ``"paddle"``), a PhysResearch backend instance, or
                      a list mixing both.  An instance is seeded through its
                      own ``backend.seed`` so framework-specific state (e.g.
                      the JAX PRNG key) is reset too.
                    * ``[]``: seed Python and NumPy only.
    deterministic : with PyTorch, also force deterministic cuDNN kernels
                    (``cudnn.deterministic=True``, ``benchmark=False``).
                    Trades some speed for run-to-run reproducibility on GPU.
    """
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)

    if backends is None:
        targets: List[Any] = list(_DEFAULT_SEED_TARGETS)
    elif isinstance(backends, str) or hasattr(backends, "seed"):
        targets = [backends]
    else:
        targets = list(backends)

    for target in targets:
        if hasattr(target, "seed") and hasattr(target, "name"):
            target.seed(seed)
            name = _SEED_ALIASES.get(str(target.name).lower())
        else:
            name = _SEED_ALIASES.get(str(target).lower())
            if name is not None:
                _seed_framework(name, seed)
        if name == "torch" and deterministic:
            try:
                import torch
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
            except ImportError:
                pass

    _logger.info(f"Global seed set to {seed}.")


# ============================================================================
# 6. Logging
# ============================================================================

class JSONLogger:
    """
    Append-mode JSON-Lines logger. Each log call appends a JSON record
    to ``path``. Safe for long runs — does not accumulate in memory.

    Example
    -------
    >>> logger = JSONLogger("run/metrics.jsonl")
    >>> logger.log(step=100, loss=1.2e-3, lr=5e-4)
    """

    def __init__(self, path: str, overwrite: bool = False) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        mode = "w" if overwrite else "a"
        self._fh = self._path.open(mode, buffering=1, encoding="utf-8")   # line-buffered

    def log(self, **kwargs: Any) -> None:
        kwargs["_ts"] = time.time()
        self._fh.write(json.dumps(kwargs) + "\n")

    def close(self) -> None:
        self._fh.close()

    def __enter__(self) -> "JSONLogger":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def read_all(self) -> List[Dict[str, Any]]:
        """Read all records from the file."""
        records = []
        with self._path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records


class TensorBoardLogger:
    """
    Thin TensorBoard (SummaryWriter) shim.
    Falls back to a no-op if tensorboard is not installed.
    """

    def __init__(self, log_dir: str) -> None:
        try:
            from torch.utils.tensorboard import SummaryWriter
            self._writer = SummaryWriter(log_dir=log_dir)
            self._available = True
        except ImportError:
            self._writer   = None
            self._available = False
            _logger.warning(
                "tensorboard not available; TensorBoardLogger is a no-op."
            )

    def scalar(self, tag: str, value: float, step: int) -> None:
        if self._available:
            self._writer.add_scalar(tag, value, step)

    def scalars(self, tag: str, values: Dict[str, float], step: int) -> None:
        if self._available:
            self._writer.add_scalars(tag, values, step)

    def close(self) -> None:
        if self._available:
            self._writer.close()

    def __enter__(self) -> "TensorBoardLogger":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


# ============================================================================
# 7. Dtype / device helpers
# ============================================================================

def to_float32(arr: np.ndarray) -> np.ndarray:
    """Cast to float32 in-place-free manner."""
    return arr.astype(np.float32, copy=False)


def to_float64(arr: np.ndarray) -> np.ndarray:
    """Cast to float64 in-place-free manner."""
    return arr.astype(np.float64, copy=False)


def detect_devices() -> Dict[str, List[str]]:
    """
    List the compute devices each installed backend can see.

    A thin convenience view over :func:`physresearch.hardware.detect_hardware`
    (which also reports memory, precision support and CPU limits -- use it
    when you need more than names).

    Returns
    -------
    dict with keys "torch", "jax", "tensorflow", each mapping to a list of
    backend-native device ids (``"cpu"`` first, then accelerators such as
    ``"cuda:0"`` or ``"mps"``).  A framework that is not installed maps to
    an empty list.
    """
    import importlib.util
    from .hardware import detect_hardware

    result: Dict[str, List[str]] = {}
    for name in ("torch", "jax", "tensorflow"):
        if importlib.util.find_spec(name) is None:
            result[name] = []
            continue
        profile = detect_hardware(name)
        result[name] = [profile.cpu.id] + [d.id for d in profile.devices]
    return result


def get_dtype_string(backend_name: str, dtype: Any) -> str:
    """Return a human-readable dtype string regardless of backend type."""
    dtype_str = str(dtype)
    if "float32" in dtype_str or dtype_str == "<class 'torch.float32'>":
        return "float32"
    if "float64" in dtype_str or dtype_str == "<class 'torch.float64'>":
        return "float64"
    if "float16" in dtype_str:
        return "float16"
    return dtype_str


# ============================================================================
# 8. Miscellaneous
# ============================================================================

@contextmanager
def timer(label: str = "", logger: Optional[logging.Logger] = None) -> Generator:
    """
    Context manager that measures and logs wall time.

    >>> with timer("forward pass"):
    ...     y = model(x)
    """
    t0  = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - t0
        msg     = f"{label + ': ' if label else ''}{elapsed:.4f}s"
        (logger or _logger).info(msg)


class ProgressBar:
    """
    Minimal ASCII progress bar (no dependencies).

    >>> pb = ProgressBar(total=1000, width=40)
    >>> for i in range(1000):
    ...     pb.update(i + 1, loss=f"{0.1/(i+1):.3e}")
    """

    def __init__(
        self,
        total: int,
        width: int = 50,
        prefix: str = "Training",
    ) -> None:
        self.total  = total
        self.width  = width
        self.prefix = prefix
        self._t0    = time.perf_counter()

    def update(self, n: int, **kwargs: Any) -> None:
        frac    = min(n / max(self.total, 1), 1.0)
        filled  = int(self.width * frac)
        bar     = "█" * filled + "░" * (self.width - filled)
        elapsed = time.perf_counter() - self._t0
        eta_s   = (elapsed / frac - elapsed) if frac > 0 else 0.0
        extras  = "  ".join(f"{k}={v}" for k, v in kwargs.items())
        print(
            f"\r{self.prefix} |{bar}| {n}/{self.total}  "
            f"ETA {eta_s:.0f}s  {extras}",
            end="",
            flush=True,
        )
        if n >= self.total:
            print()


def flatten_dict(
    d: Dict[str, Any],
    parent_key: str = "",
    sep: str = ".",
) -> Dict[str, Any]:
    """
    Recursively flatten a nested dict.

    >>> flatten_dict({"a": {"b": 1, "c": 2}, "d": 3})
    {'a.b': 1, 'a.c': 2, 'd': 3}
    """
    items: Dict[str, Any] = {}
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.update(flatten_dict(v, new_key, sep=sep))
        else:
            items[new_key] = v
    return items


def unflatten_dict(
    d: Dict[str, Any],
    sep: str = ".",
) -> Dict[str, Any]:
    """Inverse of ``flatten_dict``."""
    result: Dict[str, Any] = {}
    for key, value in d.items():
        parts = key.split(sep)
        node  = result
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    return result


def count_parameters_numpy(params: List[np.ndarray]) -> int:
    """Count the total number of scalar parameters in a list of arrays."""
    return sum(int(np.prod(p.shape)) for p in params)


def format_number(n: Union[int, float]) -> str:
    """Human-readable number: 1_234_567 → '1.23 M'."""
    if n < 1_000:
        return str(int(n))
    if n < 1_000_000:
        return f"{n / 1_000:.2f} K"
    if n < 1_000_000_000:
        return f"{n / 1_000_000:.2f} M"
    return f"{n / 1_000_000_000:.2f} B"


def pairwise_distance(
    X: np.ndarray,
    Y: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Compute pairwise Euclidean distances between rows of X (and Y).

    Returns
    -------
    np.ndarray of shape (len(X), len(Y or X))
    """
    Y = X if Y is None else Y
    # ||x - y||² = ||x||² + ||y||² - 2 x·y
    X2 = np.sum(X ** 2, axis=1, keepdims=True)
    Y2 = np.sum(Y ** 2, axis=1, keepdims=True)
    D2 = X2 + Y2.T - 2.0 * (X @ Y.T)
    return np.sqrt(np.maximum(D2, 0.0))


# ============================================================================
# 10. Training tools
#     Backend-agnostic building blocks used by :class:`physresearch.trainer.Trainer`
#     (and usable on their own).  NumPy, or written against the
#     ``AbstractBackend`` primitives (``b.sum``, ``b.sqrt`` ...), so each piece
#     can be unit-tested without a training loop.
# ============================================================================

# -- multi-term gradient combination ----------------------------------------

def config_direction(grads: np.ndarray) -> np.ndarray:
    """ConFIG (Liu et al., 2024): conflict-free update direction.

    ``grads`` is ``[m, n]``: one flattened gradient per loss term.  The
    returned direction has a positive inner product with every term's
    gradient, so no term is made worse to first order.  Its length is the
    summed projection of all gradients onto it.
    """
    grads = np.asarray(grads, dtype=np.float64)
    if grads.ndim != 2:
        raise ValueError("config_direction: grads must be a [m, n] array.")
    norms = np.linalg.norm(grads, axis=1)
    keep = norms > 0.0
    if not keep.any():
        return np.zeros(grads.shape[1])
    g = grads[keep]
    if g.shape[0] == 1:
        return g[0].copy()
    unit = g / norms[keep, None]
    d = np.linalg.pinv(unit) @ np.ones(unit.shape[0])
    dn = np.linalg.norm(d)
    if dn == 0.0 or not np.isfinite(dn):
        return g.sum(axis=0)
    d_unit = d / dn
    return float(g.sum(axis=0) @ d_unit) * d_unit


def pcgrad_combine(grads: np.ndarray, rng: RNGLike = None) -> np.ndarray:
    """PCGrad (Yu et al., 2020): project each gradient off the ones it
    conflicts with (negative inner product), then sum."""
    grads = np.asarray(grads, dtype=np.float64)
    rng = _resolve_rng(rng)
    m = grads.shape[0]
    out = grads.copy()
    for i in range(m):
        order = [j for j in rng.permutation(m) if j != i]
        for j in order:
            gj = grads[j]
            denom = float(gj @ gj)
            if denom == 0.0:
                continue
            dot = float(out[i] @ gj)
            if dot < 0.0:
                out[i] = out[i] - (dot / denom) * gj
    return out.sum(axis=0)


GRADIENT_COMBINATIONS = ("sum", "config", "pcgrad")


def combine_gradients(grads: np.ndarray, method: str = "config", rng: RNGLike = None) -> np.ndarray:
    """Combine per-term flat gradients ``[m, n]`` into one update direction ``[n]``."""
    grads = np.asarray(grads)
    if method == "sum":
        return grads.sum(axis=0)
    if method == "config":
        return config_direction(grads)
    if method == "pcgrad":
        return pcgrad_combine(grads, rng)
    raise ValueError(f"combine_gradients: unknown method {method!r} (use 'sum', 'config' or 'pcgrad').")


# -- causal training (Wang, Sankaran & Perdikaris 2022, arXiv:2203.07404) ----

def causal_exponential_weights(chunk_losses: Any, tol: float = 1.0) -> np.ndarray:
    """
    Raw causal weights ``w_i = exp(-tol * sum_{k<i} L_k)`` for time-ordered
    chunks with losses ``L_0 .. L_{n-1}`` (the first chunk always gets 1).

    Pure NumPy and constant (no gradient): the one place the causal-training rule
    is written down.  :func:`physresearch.core.losses.causal_weighted_loss` (backend tensors,
    weights normalised to sum to 1) and :func:`causal_point_weights` (per-point
    weights, left un-normalised) both build on it.
    """
    losses = np.asarray(chunk_losses, dtype=np.float64).ravel()
    prior = np.concatenate([[0.0], np.cumsum(losses)[:-1]])
    return np.exp(-float(tol) * prior)


def causal_point_weights(
    times: np.ndarray,
    per_point_loss: np.ndarray,
    n_chunks: int = 16,
    eps: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Per-point causal weights.

    Points are sorted by time and split into ``n_chunks`` equal-size
    chunks with mean losses ``L_i``.  Chunk ``i`` gets weight
    ``exp(-eps * sum_{k<i} L_k)`` (see :func:`causal_exponential_weights`), so
    later times only count once earlier times are fitted.  Returns
    ``(point_weights, chunk_weights)``; the weights are constants (no gradient
    flows through them).
    """
    times = np.asarray(times, dtype=np.float64).ravel()
    loss = np.asarray(per_point_loss, dtype=np.float64).ravel()
    if times.shape != loss.shape:
        raise ValueError("causal_point_weights: times and per_point_loss must have equal length.")
    n = times.size
    n_chunks = max(1, min(int(n_chunks), n))
    order = np.argsort(times, kind="stable")
    chunks = np.array_split(order, n_chunks)
    chunk_loss = np.array([loss[c].mean() if c.size else 0.0 for c in chunks])
    w_chunk = causal_exponential_weights(chunk_loss, eps)
    w_pt = np.empty(n, dtype=np.float64)
    for w, c in zip(w_chunk, chunks):
        w_pt[c] = w
    return w_pt, w_chunk


# -- neural-operator data losses (backend primitives) -----------------------

def _flat_per_sample(b, x):
    return b.reshape(x, (x.shape[0], -1))


def relative_l2_loss(b, pred, target, eps: float = 1e-12):
    """Mean over the batch of ``||pred - target||_2 / ||target||_2``."""
    d = _flat_per_sample(b, pred - target)
    t = _flat_per_sample(b, target)
    num = b.sqrt(b.sum(b.square(d), axis=1) + eps)
    den = b.sqrt(b.sum(b.square(t), axis=1) + eps)
    return b.mean(num / den)


def _spatial_axes(ndim: int) -> Sequence[int]:
    # FNO fields are [B, C, *spatial]; DeepONet outputs are [B, n_points].
    first = 2 if ndim >= 3 else 1
    return list(range(first, ndim))


def _diff(x, axis: int):
    ndim = len(x.shape)
    hi = [slice(None)] * ndim
    lo = [slice(None)] * ndim
    hi[axis] = slice(1, None)
    lo[axis] = slice(None, -1)
    n = int(x.shape[axis])
    # grid spacing 1/(n-1) on the unit interval -> resolution-invariant weights
    return (x[tuple(hi)] - x[tuple(lo)]) * float(max(n - 1, 1))


def relative_h1_loss(b, pred, target, eps: float = 1e-12):
    """Relative Sobolev H1 loss: L2 plus first finite differences along every
    spatial axis, each term normalised by the target's own norm."""
    e = pred - target
    num_sq = b.sum(b.square(_flat_per_sample(b, e)), axis=1)
    den_sq = b.sum(b.square(_flat_per_sample(b, target)), axis=1)
    for ax in _spatial_axes(len(e.shape)):
        if int(e.shape[ax]) < 2:
            continue
        num_sq = num_sq + b.sum(b.square(_flat_per_sample(b, _diff(e, ax))), axis=1)
        den_sq = den_sq + b.sum(b.square(_flat_per_sample(b, _diff(target, ax))), axis=1)
    return b.mean(b.sqrt(num_sq + eps) / b.sqrt(den_sq + eps))


GRID_LOSSES = ("mse", "rel_l2", "rel_h1")


def grid_loss(b, name: str, pred, target):
    """Dispatch for ``Trainer(operator_loss=...)``."""
    if name == "mse":
        return b.mean(b.square(pred - target))
    if name == "rel_l2":
        return relative_l2_loss(b, pred, target)
    if name == "rel_h1":
        return relative_h1_loss(b, pred, target)
    raise ValueError(f"operator_loss must be one of {GRID_LOSSES}, got {name!r}.")


# -- residual-based adaptive sampling: RAD and RAR-D (Wu et al., 2023) ------

ADAPTIVE_STRATEGIES = ("rad", "rar_d")


def rad_probabilities(scores: np.ndarray, k: float = 2.0, c: float = 0.0) -> np.ndarray:
    """Sampling distribution ``p ~ s^k / E[s^k] + c`` over candidate points."""
    s = np.maximum(np.nan_to_num(np.asarray(scores, dtype=np.float64), nan=0.0, posinf=0.0), 0.0)
    sk = s ** float(k)
    mean = sk.mean()
    p = sk / mean + float(c) if mean > 0 else np.ones_like(sk)
    p = np.maximum(p, 0.0)
    total = p.sum()
    if total <= 0 or not np.isfinite(total):
        return np.full_like(p, 1.0 / p.size)
    return p / total


def adaptive_collocation(
    strategy: str,
    current: np.ndarray,
    current_scores: np.ndarray,
    pool: np.ndarray,
    pool_scores: np.ndarray,
    *,
    n_new: int,
    k: float = 2.0,
    c: float = 0.0,
    budget: Optional[int] = None,
    rng: RNGLike = None,
) -> np.ndarray:
    """Return the next collocation set as a NumPy array.

    ``"rad"``   : draw ``len(current)`` points from the pool with
                  probability ~ residual^k (the whole set is refreshed).
    ``"rar_d"`` : keep the current points and *add* ``n_new`` pool points
                  drawn the same way; if ``budget`` is set and exceeded, the
                  lowest-residual points are dropped to fit it.
    """
    rng = _resolve_rng(rng)
    p = rad_probabilities(pool_scores, k, c)
    if strategy == "rad":
        n = min(len(current), len(pool))
        idx = rng.choice(len(pool), size=n, replace=False, p=p)
        return pool[idx]
    if strategy == "rar_d":
        n_add = min(int(n_new), len(pool))
        idx = rng.choice(len(pool), size=n_add, replace=False, p=p)
        pts = np.concatenate([current, pool[idx]], axis=0)
        if budget is not None and len(pts) > budget:
            scores = np.concatenate([np.asarray(current_scores), np.asarray(pool_scores)[idx]])
            keep = np.sort(np.argsort(scores)[::-1][:budget])
            pts = pts[keep]
        return pts
    raise ValueError(f"adaptive_collocation: unknown strategy {strategy!r} (use one of {ADAPTIVE_STRATEGIES}).")


# -- learning-rate range test -----------------------------------------------

def suggest_lr(lrs: Sequence[float], losses: Sequence[float], smooth: float = 0.8) -> Optional[float]:
    """Learning rate at the steepest descent of the smoothed loss curve.

    Returns ``None`` when the sweep has too few finite points to judge.
    """
    lrs = np.asarray(lrs, dtype=np.float64)
    losses = np.asarray(losses, dtype=np.float64)
    ok = np.isfinite(losses) & np.isfinite(lrs) & (lrs > 0)
    lrs, losses = lrs[ok], losses[ok]
    if lrs.size < 4:
        return None
    sm = np.empty_like(losses)
    acc = losses[0]
    for i, v in enumerate(losses):
        acc = smooth * acc + (1.0 - smooth) * v
        sm[i] = acc
    slope = np.gradient(np.log(np.maximum(sm, 1e-300)), np.log10(lrs))
    i = int(np.argmin(slope))
    if slope[i] >= 0:
        return None
    return float(lrs[i])


# ============================================================================
# __all__
# ============================================================================

__all__ = [
    # Sampling
    "sample_uniform",
    "sample_lhs",
    "sample_sobol",
    "sample_boundary",
    "sample_initial_condition",
    "sample_adaptive",
    # Normalisation
    "MinMaxScaler",
    "ZScoreScaler",
    # Metrics
    "relative_l2_error",
    "relative_linf_error",
    "rmse",
    "r_squared",
    "compute_metrics",
    # Domain
    "rectangular_distance_fn",
    "spherical_distance_fn",
    "extract_boundary_points",
    # Reproducibility
    "set_global_seed",
    # Logging
    "JSONLogger",
    "TensorBoardLogger",
    # Dtype / device
    "to_float32",
    "to_float64",
    "detect_devices",
    "get_dtype_string",
    # Misc
    "timer",
    "ProgressBar",
    "flatten_dict",
    "unflatten_dict",
    "count_parameters_numpy",
    "format_number",
    "pairwise_distance",
    # Training tools
    "config_direction",
    "pcgrad_combine",
    "combine_gradients",
    "GRADIENT_COMBINATIONS",
    "causal_exponential_weights",
    "causal_point_weights",
    "relative_l2_loss",
    "relative_h1_loss",
    "grid_loss",
    "GRID_LOSSES",
    "ADAPTIVE_STRATEGIES",
    "rad_probabilities",
    "adaptive_collocation",
    "suggest_lr",
    # Arbitrary geometry (see geometry.py)
    "Geometry",
    "box", "ball", "ellipsoid", "cylinder", "torus", "capsule",
    "half_space", "polygon",
    "translate", "scale", "rotate2d", "rotate3d",
    "union", "intersection", "difference", "invert",
    "smooth_union", "smooth_difference",
    "custom_geometry", "geometry_from_file",
    "BoundaryCondition", "BoundaryConditionSet",
    "face_region", "everywhere",
]