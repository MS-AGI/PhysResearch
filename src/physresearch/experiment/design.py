"""Experiment design: where to measure next to best constrain a parameter (NumPy/SciPy only).

For a model ``f(x; theta)`` measured with Gaussian noise ``sigma(x)`` the Fisher information of a set of
points is ``I = sum_i J_i^T J_i / sigma_i^2`` with ``J_i = df/dtheta`` at ``x_i``; the parameter covariance
is bounded below by ``I^-1`` (Cramer-Rao). Adding points changes ``I``; the *best* new point is the one that
most improves a scalar criterion of ``I^-1``:

* ``"D"``  minimise ``det(I^-1)``: shrink the joint confidence ellipsoid (default);
* ``"A"``  minimise ``trace(I^-1)``: shrink the average variance;
* ``"E"``  minimise the largest eigenvalue of ``I^-1``: shrink the worst direction;
* ``"c"``  minimise the variance of one parameter (``target="tau"``) or of any linear combination /
  derived quantity given as ``target=callable(theta)`` (delta method);
* ``"I"``  minimise the average prediction variance over a region.

:func:`next_measurement` returns the best next point(s) greedily from a candidate set;
:func:`design_points` builds a full design with Fedorov exchange; :func:`discriminating_point` picks where two
competing models differ most relative to their uncertainty. :func:`points_needed` answers "how many more
measurements until a parameter is known to a target precision".
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

__all__ = [
    "jacobian", "fisher_information", "parameter_covariance", "criterion_value", "DesignResult",
    "next_measurement", "design_points", "discriminating_point", "points_needed",
]

ArrayLike = Union[Sequence[float], np.ndarray]
Sigma = Union[float, ArrayLike, Callable[[np.ndarray], np.ndarray]]


def _sigma_at(sigma: Sigma, x: np.ndarray) -> np.ndarray:
    if callable(sigma):
        s = np.asarray(sigma(x), dtype=float)
    else:
        s = np.asarray(sigma, dtype=float)
    s = np.broadcast_to(s, x.shape[:1] if x.ndim else (1,)).astype(float)
    if np.any(s <= 0) or not np.all(np.isfinite(s)):
        raise ValueError("sigma must be positive and finite")
    return s


def jacobian(model: Callable[..., np.ndarray], theta: ArrayLike, x: ArrayLike, *,
             indices: Optional[Sequence[int]] = None, rel_step: float = 1e-6) -> np.ndarray:
    """``d model / d theta`` at points ``x`` by central differences, shape ``(n_points, n_params)``."""
    th = np.asarray(theta, dtype=float)
    x = np.asarray(x, dtype=float)
    idx = list(range(th.size)) if indices is None else list(indices)
    J = np.zeros((x.shape[0] if x.ndim else 1, len(idx)))
    for col, k in enumerate(idx):
        h = rel_step * max(abs(th[k]), 1e-3)
        tp, tm = th.copy(), th.copy()
        tp[k] += h
        tm[k] -= h
        J[:, col] = (np.asarray(model(x, *tp), dtype=float) - np.asarray(model(x, *tm), dtype=float)) / (2.0 * h)
    return J


def fisher_information(model: Callable[..., np.ndarray], theta: ArrayLike, x: ArrayLike, sigma: Sigma = 1.0, *,
                       free: Optional[Sequence[int]] = None) -> np.ndarray:
    """Fisher information matrix ``sum_i J_i^T J_i / sigma_i^2`` of measuring at ``x`` (optionally only for the
    parameters with indices ``free``; the others are treated as known)."""
    x = np.asarray(x, dtype=float)
    J = jacobian(model, theta, x, indices=free)
    s = _sigma_at(sigma, x)
    Jw = J / s[:, None]
    return Jw.T @ Jw


def parameter_covariance(info: np.ndarray, ridge: float = 0.0) -> np.ndarray:
    """Cramer-Rao covariance ``I^-1`` (pseudo-inverse when singular, i.e. parameters not yet identifiable)."""
    if ridge:
        info = info + ridge * np.eye(info.shape[0])
    return np.linalg.pinv(info, hermitian=True)


def _target_variance(grad: np.ndarray, info: np.ndarray, rtol: float = 1e-10) -> float:
    """``g^T I^-1 g`` that is ``inf`` when the target depends on a direction the data do not constrain.

    The information matrix is rescaled to unit diagonal first so ``rtol`` does not depend on parameter units.
    A pseudo-inverse would silently report zero variance for an unidentifiable parameter.
    """
    I = 0.5 * (np.asarray(info, dtype=float) + np.asarray(info, dtype=float).T)
    d = np.sqrt(np.clip(np.diag(I), 0.0, None))
    dead = d <= 0.0
    dd = np.where(dead, 1.0, d)
    Is = I / np.outer(dd, dd)
    Is[dead, :] = 0.0
    Is[:, dead] = 0.0
    gs = np.asarray(grad, dtype=float) / dd
    gnorm = float(np.linalg.norm(gs))
    if gnorm == 0.0:
        return 0.0
    if np.any(dead & (np.asarray(grad) != 0.0)):
        return math.inf
    w, V = np.linalg.eigh(Is)
    keep = w > rtol * max(float(w.max()), 1e-300)
    coef = V.T @ gs
    if np.any(np.abs(coef[~keep]) > 1e-9 * gnorm):
        return math.inf
    return float(np.sum(coef[keep] ** 2 / w[keep]))


def _target_gradient(model: Callable, theta: np.ndarray, target: Any, names: Optional[Sequence[str]],
                     free: Optional[Sequence[int]]) -> np.ndarray:
    """Gradient (w.r.t. the free parameters) of the quantity whose variance we want to minimise."""
    n = theta.size
    idx = list(range(n)) if free is None else list(free)
    if target is None:
        raise ValueError("criterion 'c' needs a target: a parameter name or index, a callable of theta, "
                         "or an explicit gradient vector")
    if isinstance(target, str):
        if names is None:
            raise ValueError("a parameter name target needs param_names")
        g = np.zeros(n)
        if target in list(names):
            g[list(names).index(target)] = 1.0
        elif re.fullmatch(r"p\d+", target) and int(target[1:]) < n:
            g[int(target[1:])] = 1.0                   # positional alias: "p2" is the third parameter
        else:
            raise ValueError(f"target {target!r} is not a parameter; known: {list(names)} (or 'p0'..'p{n - 1}')")
    elif callable(target):
        g = np.zeros(n)
        for k in range(n):
            h = 1e-6 * max(abs(theta[k]), 1e-3)
            tp, tm = theta.copy(), theta.copy()
            tp[k] += h
            tm[k] -= h
            g[k] = (float(target(tp)) - float(target(tm))) / (2.0 * h)
    elif isinstance(target, int):
        g = np.zeros(n)
        g[target] = 1.0
    else:
        g = np.asarray(target, dtype=float)
    return g[idx]


def criterion_value(info: np.ndarray, criterion: str = "D", *, gradient: Optional[np.ndarray] = None,
                    prediction_jac: Optional[np.ndarray] = None) -> float:
    """Scalar badness (lower is better) of an information matrix under a design criterion.

    ``"D"`` log-determinant of the covariance, ``"A"`` trace, ``"E"`` largest eigenvalue, ``"c"`` variance
    ``g^T I^-1 g`` of the target gradient, ``"I"`` mean prediction variance ``mean(diag(P I^-1 P^T))`` with
    ``prediction_jac = P``."""
    c = criterion.upper()
    cov = parameter_covariance(info)
    if c == "D":
        w = np.linalg.eigvalsh(info)
        if w.min() <= 1e-14 * max(w.max(), 1e-300):
            return float("inf")
        return float(-np.sum(np.log(w)))
    if c == "A":
        return float(np.trace(cov))
    if c == "E":
        return float(np.max(np.linalg.eigvalsh(cov)))
    if c == "C":
        if gradient is None:
            raise ValueError("criterion 'c' needs a target")
        return float(gradient @ cov @ gradient)
    if c == "I":
        if prediction_jac is None:
            raise ValueError("criterion 'I' needs a region")
        return float(np.mean(np.einsum("ij,jk,ik->i", prediction_jac, cov, prediction_jac)))
    raise ValueError("criterion must be 'D', 'A', 'E', 'c' or 'I'")


@dataclass
class DesignResult:
    """Chosen points with the predicted precision before/after."""

    points: np.ndarray
    criterion: str
    score_before: float
    score_after: float
    std_before: Dict[str, float]
    std_after: Dict[str, float]
    info: np.ndarray
    history: List[Tuple[float, float]] = field(default_factory=list)

    @property
    def gain(self) -> float:
        """Factor by which the criterion's standard-deviation-like measure improves (``> 1`` is better)."""
        if not np.isfinite(self.score_before):
            return float("inf")
        c = self.criterion.upper()
        if c == "D":
            return float(math.exp(0.5 * (self.score_before - self.score_after) / max(len(self.std_after), 1)))
        return float(math.sqrt(self.score_before / self.score_after)) if self.score_after > 0 else float("inf")


def _stds(info: np.ndarray, names: Sequence[str], free: Optional[Sequence[int]]) -> Dict[str, float]:
    cov = parameter_covariance(info)
    sd = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    idx = list(range(len(names))) if free is None else list(free)
    return {names[i]: float(sd[k]) for k, i in enumerate(idx)}


def _prepare(model, theta, existing_x, existing_sigma, free, param_names):
    th = np.asarray(theta, dtype=float)
    names = list(param_names) if param_names is not None else [f"p{i}" for i in range(th.size)]
    nfree = th.size if free is None else len(free)
    if existing_x is not None and np.size(existing_x):
        ex = np.asarray(existing_x, dtype=float)
        info0 = fisher_information(model, th, ex, existing_sigma if existing_sigma is not None else 1.0, free=free)
    else:
        info0 = np.zeros((nfree, nfree))
    return th, names, info0


def next_measurement(model: Callable[..., np.ndarray], theta: ArrayLike, candidates: ArrayLike, *,
                     existing_x: Optional[ArrayLike] = None, sigma: Sigma = 1.0,
                     existing_sigma: Optional[Sigma] = None, n_new: int = 1, criterion: str = "D",
                     target: Any = None, free: Optional[Sequence[int]] = None,
                     param_names: Optional[Sequence[str]] = None, region: Optional[ArrayLike] = None,
                     cost: Optional[Callable[[np.ndarray], np.ndarray]] = None,
                     allow_repeats: bool = True, ridge: float = 1e-12) -> DesignResult:
    """Pick the next ``n_new`` measurement positions from ``candidates`` (greedy sequential design).

    Parameters
    ----------
    model, theta : the model ``model(x, *theta)`` and the *current best estimate* of its parameters (the
        locally optimal design depends on them; re-run as the estimate improves).
    candidates : 1-D array of allowed x values (or ``(n, d)`` for vector x).
    existing_x : already measured points (their information is kept).
    sigma : noise of a new measurement: a number, a per-candidate array or ``callable(x)`` (heteroscedastic
        noise such as shot noise is expressed here).
    criterion, target : see module docs. For ``"c"`` give ``target`` as a parameter name, an index or a
        function of the parameter vector (e.g. a derived quantity ``lambda th: th[0] / th[1]``).
    free : indices of parameters to be constrained (others are known).
    cost : optional ``callable(x)`` giving the relative cost of a measurement at ``x``; the gain of each
        candidate is divided by it.
    region : points over which prediction variance is averaged for the ``"I"`` criterion.
    """
    th, names, info0 = _prepare(model, theta, existing_x, existing_sigma, free, param_names)
    cand = np.asarray(candidates, dtype=float)
    if cand.ndim == 1:
        cand_pts = cand
    else:
        cand_pts = cand
    n_c = cand_pts.shape[0]
    Jc = jacobian(model, th, cand_pts, indices=free)
    sc = _sigma_at(sigma, cand_pts)
    outer = np.einsum("ij,ik->ijk", Jc / sc[:, None], Jc / sc[:, None])
    grad = _target_gradient(model, th, target, names, free) if criterion.upper() == "C" else None
    pj = jacobian(model, th, np.asarray(region, dtype=float), indices=free) if (criterion.upper() == "I" and region is not None) else None
    costs = np.ones(n_c) if cost is None else np.asarray(cost(cand_pts), dtype=float)
    info = info0 + ridge * np.eye(info0.shape[0])
    before = criterion_value(info, criterion, gradient=grad, prediction_jac=pj)
    chosen: List[int] = []
    hist: List[Tuple[float, float]] = []
    for _ in range(int(n_new)):
        best_k, best_score = -1, float("inf")
        cur = criterion_value(info, criterion, gradient=grad, prediction_jac=pj)
        for k in range(n_c):
            if not allow_repeats and k in chosen:
                continue
            score = criterion_value(info + outer[k], criterion, gradient=grad, prediction_jac=pj)
            if cost is not None and np.isfinite(cur) and np.isfinite(score):
                score = cur - (cur - score) / costs[k]
            elif cost is not None and np.isfinite(score):
                score = score + math.log(costs[k]) if criterion.upper() == "D" else score
            if score < best_score:
                best_k, best_score = k, score
        if best_k < 0:
            break
        chosen.append(best_k)
        info = info + outer[best_k]
        hist.append((float(np.asarray(cand_pts[best_k]).ravel()[0]), best_score))
    after = criterion_value(info, criterion, gradient=grad, prediction_jac=pj)
    return DesignResult(points=cand_pts[chosen], criterion=criterion.upper(), score_before=before, score_after=after,
                        std_before=_stds(info0 + ridge * np.eye(info0.shape[0]), names, free),
                        std_after=_stds(info, names, free), info=info, history=hist)


def design_points(model: Callable[..., np.ndarray], theta: ArrayLike, candidates: ArrayLike, n: int, *,
                  sigma: Sigma = 1.0, criterion: str = "D", target: Any = None,
                  free: Optional[Sequence[int]] = None, param_names: Optional[Sequence[str]] = None,
                  region: Optional[ArrayLike] = None, n_start: int = 20, max_iter: int = 200,
                  seed: Optional[int] = 0, ridge: float = 1e-12) -> DesignResult:
    """Optimal *non-sequential* design of ``n`` points by Fedorov exchange with random restarts: start from
    random points and swap a design point for a candidate while that improves the criterion."""
    th = np.asarray(theta, dtype=float)
    names = list(param_names) if param_names is not None else [f"p{i}" for i in range(th.size)]
    cand = np.asarray(candidates, dtype=float)
    nc = cand.shape[0]
    Jc = jacobian(model, th, cand, indices=free)
    sc = _sigma_at(sigma, cand)
    outer = np.einsum("ij,ik->ijk", Jc / sc[:, None], Jc / sc[:, None])
    grad = _target_gradient(model, th, target, names, free) if criterion.upper() == "C" else None
    pj = jacobian(model, th, np.asarray(region, dtype=float), indices=free) if (criterion.upper() == "I" and region is not None) else None
    nf = Jc.shape[1]
    eye = ridge * np.eye(nf)
    rng = np.random.default_rng(seed)

    def score(idx: np.ndarray) -> float:
        return criterion_value(outer[idx].sum(axis=0) + eye, criterion, gradient=grad, prediction_jac=pj)

    best_idx, best = None, float("inf")
    for _ in range(max(1, n_start)):
        idx = rng.choice(nc, size=n, replace=nc < n)
        cur = score(idx)
        for _it in range(max_iter):
            improved = False
            for pos in range(n):
                trial_best, trial_k = cur, idx[pos]
                for k in range(nc):
                    t = idx.copy()
                    t[pos] = k
                    s = score(t)
                    if s < trial_best - 1e-12 * max(1.0, abs(trial_best)):
                        trial_best, trial_k = s, k
                if trial_k != idx[pos]:
                    idx[pos] = trial_k
                    cur = trial_best
                    improved = True
            if not improved:
                break
        if cur < best:
            best, best_idx = cur, idx.copy()
    info = outer[best_idx].sum(axis=0) + eye
    order = np.argsort(np.asarray(cand[best_idx]).reshape(n, -1)[:, 0])
    return DesignResult(points=cand[best_idx][order], criterion=criterion.upper(), score_before=float("inf"),
                        score_after=best, std_before={k: float("inf") for k in _stds(info, names, free)},
                        std_after=_stds(info, names, free), info=info)


def discriminating_point(model_a: Callable[..., np.ndarray], theta_a: ArrayLike, model_b: Callable[..., np.ndarray],
                         theta_b: ArrayLike, candidates: ArrayLike, *, sigma: Sigma = 1.0,
                         cov_a: Optional[np.ndarray] = None, cov_b: Optional[np.ndarray] = None,
                         n_best: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """Where to measure to tell two competing models apart: maximise the squared prediction difference over its
    total variance ``(f_a - f_b)^2 / (sigma^2 + var_a + var_b)`` (a signal-to-noise for model discrimination;
    ``cov_a`` / ``cov_b`` are parameter covariances, e.g. ``FitResult.cov``). Returns ``(points, scores)``
    of the ``n_best`` best candidates."""
    c = np.asarray(candidates, dtype=float)
    fa = np.asarray(model_a(c, *np.asarray(theta_a, dtype=float)), dtype=float)
    fb = np.asarray(model_b(c, *np.asarray(theta_b, dtype=float)), dtype=float)
    var = _sigma_at(sigma, c) ** 2
    for model, th, cov in ((model_a, theta_a, cov_a), (model_b, theta_b, cov_b)):
        if cov is not None:
            J = jacobian(model, th, c)
            var = var + np.einsum("ij,jk,ik->i", J, np.asarray(cov, dtype=float), J)
    score = (fa - fb) ** 2 / var
    order = np.argsort(-score)[:n_best]
    return c[order], score[order]


def points_needed(model: Callable[..., np.ndarray], theta: ArrayLike, candidates: ArrayLike, target_std: float, *,
                  parameter: Union[str, int, Callable[[np.ndarray], float]], sigma: Sigma = 1.0,
                  existing_x: Optional[ArrayLike] = None, existing_sigma: Optional[Sigma] = None,
                  free: Optional[Sequence[int]] = None, param_names: Optional[Sequence[str]] = None,
                  max_points: int = 10000) -> Dict[str, Any]:
    """How many *additional* measurements (placed optimally for that parameter, ``c``-criterion, greedily) are needed
    for its standard error to drop below ``target_std``. Returns ``{"n_new": int or None, "std": [...]}``
    with the predicted standard error after each added point (``None`` if unreachable within ``max_points``,
    e.g. because the parameter is not identifiable)."""
    th, names, info0 = _prepare(model, theta, existing_x, existing_sigma, free, param_names)
    cand = np.asarray(candidates, dtype=float)
    A = jacobian(model, th, cand, indices=free) / _sigma_at(sigma, cand)[:, None]   # (n_cand, p)
    grad = _target_gradient(model, th, parameter, names, free)
    nf = A.shape[1]
    info = info0.copy()

    def std_now(I: np.ndarray) -> float:
        v = _target_variance(grad, I)
        return math.inf if math.isinf(v) else math.sqrt(max(v, 0.0))

    s0 = std_now(info)
    stds: List[float] = []
    if s0 <= target_std:
        return {"n_new": 0, "std": [s0]}
    C: Optional[np.ndarray] = None          # inverse information, kept by rank-1 (Sherman-Morrison) updates
    gCg = 0.0
    for n in range(1, max_points + 1):
        if C is None:
            # information still (nearly) singular: evaluate every candidate exactly
            scores = np.array([_target_variance(grad, info + np.outer(a, a)) for a in A])
            if not np.any(np.isfinite(scores)):
                # nothing identifies the target yet: take the point that adds most information along it
                reg = 1e-9 * max(float(np.trace(info)), 1.0) * np.eye(nf)
                scores = np.array([float(grad @ np.linalg.inv(info + np.outer(a, a) + reg) @ grad) for a in A])
                k = int(np.argmin(scores))
                info = info + np.outer(A[k], A[k])
                s = math.inf
            else:
                k = int(np.argmin(scores))
                info = info + np.outer(A[k], A[k])
                s = math.sqrt(max(float(scores[k]), 0.0))
            if np.linalg.cond(info) < 1e10:
                C = np.linalg.inv(info)
                gCg = float(grad @ C @ grad)
            elif n > 5 * nf + 10:
                return {"n_new": None, "std": stds}      # still not identifiable: give up
        else:
            CA = A @ C                                    # (n_cand, p)
            num = (CA @ grad) ** 2
            den = 1.0 + np.einsum("ij,ij->i", A, CA)
            var_k = gCg - num / den
            k = int(np.argmin(var_k))
            C = C - np.outer(CA[k], CA[k]) / den[k]
            gCg = float(var_k[k])
            s = math.sqrt(max(gCg, 0.0))
        stds.append(s)
        if s <= target_std:
            return {"n_new": n, "std": stds}
    return {"n_new": None, "std": stds}