"""Constraint monitoring: divergence constraints, gauge conditions and the
Einstein constraint equations.

Many field theories carry equations that are not evolved in time but must hold
at every instant (``div B = 0``, Gauss's law, the Hamiltonian and momentum
constraints of general relativity), and gauge conditions that a solution
should respect. A solver that satisfies the evolution equations can still
violate these slowly. The checks here measure that violation.

Everything is NumPy/SciPy only.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from ._grid import GriddedSolution

__all__ = [
    "ConstraintResult", "divergence", "curl", "check_divergence_free", "check_gauss_law",
    "check_lorenz_gauge", "check_coulomb_gauge", "check_de_donder_gauge",
    "christoffel", "riemann", "einstein_tensor", "check_einstein_constraints",
    "check_einstein_equations", "EinsteinCheck",
]


@dataclass
class ConstraintResult:
    """Violation of one constraint."""

    name: str
    residual: np.ndarray
    relative_l2: float
    max_abs: float
    tolerance: float
    passed: bool

    def summary(self) -> str:
        flag = "PASS" if self.passed else "FAIL"
        return (f"{flag}  {self.name:<22s} relative L2 violation={self.relative_l2:.3e}  "
                f"max |violation|={self.max_abs:.3e}  (tol {self.tolerance:.1e})")

    def __str__(self) -> str:
        return self.summary()


def _trim_slices(sol: GriddedSolution, trim: int) -> Tuple[slice, ...]:
    sl = [slice(None)] * len(sol.axes)
    for name in sol.axes:
        if name not in sol.periodic and trim > 0:
            sl[sol.axis_index(name)] = slice(trim, -trim)
    return tuple(sl)


def _result(name: str, sol: GriddedSolution, res: np.ndarray, scale_terms: Sequence[np.ndarray],
            floor: float, tol: float, trim: int) -> ConstraintResult:
    sl = _trim_slices(sol, trim)
    core = np.asarray(res)[sl]
    if core.size == 0:
        raise ValueError(
            f"trim={trim} removes every grid point of {name!r} (grid shape {tuple(sol.shape)}); "
            "use a smaller trim or a finer grid on the non-periodic axes")
    rms = lambda a: float(np.sqrt(np.mean(np.abs(np.asarray(a)[sl]) ** 2)))
    scale = max(np.sqrt(sum(rms(t) ** 2 for t in scale_terms)), floor, 1e-300)
    rel = float(np.sqrt(np.mean(np.abs(core) ** 2)) / scale)
    return ConstraintResult(name, np.asarray(res), rel, float(np.abs(core).max()), tol, bool(rel <= tol))


# ------------------------------------------------------------------ vector calculus
def divergence(sol: GriddedSolution, components: Sequence[Any], axes: Sequence[str]) -> np.ndarray:
    """Divergence of a vector field given component names or arrays and the axes
    they differentiate along."""
    if len(components) != len(axes):
        raise ValueError("components and axes must have the same length")
    return sum(sol.derivative(c, a) for c, a in zip(components, axes))


def curl(sol: GriddedSolution, components: Sequence[Any], axes: Sequence[str]):
    """Curl. 3 components give a vector (tuple of three arrays); 2 give the scalar z component."""
    d = lambda c, a: sol.derivative(c, a)
    if len(components) == 3:
        fx, fy, fz = components
        x, y, z = axes
        return (d(fz, y) - d(fy, z), d(fx, z) - d(fz, x), d(fy, x) - d(fx, y))
    if len(components) == 2:
        fx, fy = components
        x, y = axes
        return d(fy, x) - d(fx, y)
    raise ValueError("curl needs 2 or 3 components")


def check_divergence_free(sol: GriddedSolution, components: Sequence[Any], axes: Sequence[str],
                          *, tol: float = 1e-2, trim: int = 2, name: str = "div = 0") -> ConstraintResult:
    """``div F = 0``, the magnetic-field constraint ``div B = 0`` or incompressibility.

    The violation is normalised by the size of the individual derivative terms
    ``d_i F_i``, so a field that is divergence-free only through cancellation is
    judged fairly.
    """
    terms = [sol.derivative(c, a) for c, a in zip(components, axes)]
    div = sum(terms)
    mags = [np.asarray(sol[c] if isinstance(c, str) else c) for c in components]
    length = float(max(sol.axes[a][-1] - sol.axes[a][0] for a in axes))
    floor = 1e-8 * float(np.sqrt(sum(np.mean(np.abs(m) ** 2) for m in mags))) / max(length, 1e-300)
    return _result(name, sol, div, terms, floor, tol, trim)


def check_gauss_law(sol: GriddedSolution, E: Sequence[Any], axes: Sequence[str], rho: Any,
                    *, eps0: float = 1.0, tol: float = 1e-2, trim: int = 2) -> ConstraintResult:
    """Gauss's law ``div E = rho / eps0`` (use ``rho=0`` for vacuum)."""
    r = sol[rho] if isinstance(rho, str) else np.asarray(rho)
    terms = [sol.derivative(c, a) for c, a in zip(E, axes)]
    res = sum(terms) - r / eps0
    return _result("Gauss law", sol, res, terms + [r / eps0], 0.0, tol, trim)


def check_lorenz_gauge(sol: GriddedSolution, phi: Any, A: Sequence[Any], axes: Sequence[str],
                       *, time_axis: str = "t", c: float = 1.0, tol: float = 1e-2, trim: int = 2
                       ) -> ConstraintResult:
    """Lorenz gauge ``(1/c^2) d(phi)/dt + div A = 0`` (SI-type convention)."""
    terms = [sol.derivative(phi, time_axis) / c ** 2] + [sol.derivative(a_, ax) for a_, ax in zip(A, axes)]
    return _result("Lorenz gauge", sol, sum(terms), terms, 0.0, tol, trim)


def check_coulomb_gauge(sol: GriddedSolution, A: Sequence[Any], axes: Sequence[str],
                        *, tol: float = 1e-2, trim: int = 2) -> ConstraintResult:
    """Coulomb gauge ``div A = 0``."""
    return check_divergence_free(sol, A, axes, tol=tol, trim=trim, name="Coulomb gauge")


def check_de_donder_gauge(sol: GriddedSolution, h: Mapping[Tuple[int, int], Any],
                          axes: Sequence[str], *, tol: float = 1e-2, trim: int = 2
                          ) -> Dict[int, ConstraintResult]:
    """De Donder (harmonic) gauge of linearised gravity, ``d^mu hbar_{mu nu} = 0``.

    ``h`` maps index pairs ``(mu, nu)`` (symmetric: give either order) to the
    metric perturbation ``h_{mu nu}`` on the grid; ``axes`` are the four
    coordinate axis names in order (t, x, y, z). Signature (-, +, +, +).
    Returns one result per free index ``nu``.
    """
    if len(axes) != 4:
        raise ValueError("axes must list the four coordinate names (t, x, y, z)")
    eta = np.diag([-1.0, 1.0, 1.0, 1.0])

    def comp(m: int, n: int) -> np.ndarray:
        v = h.get((m, n), h.get((n, m)))
        if v is None:
            return np.zeros(sol.shape)
        return np.asarray(sol[v] if isinstance(v, str) else v)

    trace = sum(eta[m, m] * comp(m, m) for m in range(4))   # eta^{mu nu} h_{mu nu}
    # Round-off floor (same convention as check_continuity): when every term is
    # analytically zero (a wave uniform along some axes) the residual is pure
    # round-off, and "round-off relative to round-off" must not read as a violation.
    h_rms = max((float(np.sqrt(np.mean(np.abs(comp(m, n)) ** 2))) for m in range(4) for n in range(m, 4)),
                default=0.0)
    span = max(float(sol.axes[a][-1] - sol.axes[a][0]) for a in axes)
    floor = 1e-6 * h_rms / max(span, 1e-300)
    out: Dict[int, ConstraintResult] = {}
    for nu in range(4):
        terms = []
        for mu in range(4):
            hbar = comp(mu, nu) - 0.5 * eta[mu, nu] * trace
            terms.append(eta[mu, mu] * sol.derivative(hbar, axes[mu]))   # eta^{mu mu} d_mu hbar
        out[nu] = _result(f"de Donder nu={nu}", sol, sum(terms), terms, floor, tol, trim)
    return out


# ------------------------------------------------------------------ general relativity
_STENCIL1 = {-2: 1 / 12, -1: -2 / 3, 1: 2 / 3, 2: -1 / 12}        # f'(x) * h
_STENCIL2 = {-2: -1 / 12, -1: 4 / 3, 0: -5 / 2, 1: 4 / 3, 2: -1 / 12}   # f''(x) * h^2


def _shift(points: np.ndarray, idx: int, k: float, h: np.ndarray) -> np.ndarray:
    p = points.copy()
    p[:, idx] += k * h[idx]
    return p


def _metric_derivatives(metric_fn: Callable[[np.ndarray], np.ndarray], points: np.ndarray, h: np.ndarray
                        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """g, dg[l,m,n] = d_l g_mn, ddg[l,k,m,n] = d_l d_k g_mn with 4th-order stencils."""
    n = len(points)
    g = np.asarray(metric_fn(points), float)
    dg = np.zeros((n, 4, 4, 4))
    ddg = np.zeros((n, 4, 4, 4, 4))
    cache: Dict[Tuple[int, int, int, int], np.ndarray] = {}

    def g_at(offsets: Tuple[int, int, int, int]) -> np.ndarray:
        if offsets not in cache:
            p = points.copy()
            for i, k in enumerate(offsets):
                if k:
                    p[:, i] += k * h[i]
            cache[offsets] = np.asarray(metric_fn(p), float)
        return cache[offsets]

    for i in range(4):
        for k, w in _STENCIL1.items():
            off = [0, 0, 0, 0]; off[i] = k
            dg[:, i] += w * g_at(tuple(off)) / h[i]
    for i in range(4):
        for j in range(i, 4):
            acc = np.zeros((n, 4, 4))
            if i == j:
                for k, w in _STENCIL2.items():
                    off = [0, 0, 0, 0]; off[i] = k
                    acc += w * g_at(tuple(off))
                acc /= h[i] ** 2
            else:
                for ki, wi in _STENCIL1.items():
                    for kj, wj in _STENCIL1.items():
                        off = [0, 0, 0, 0]; off[i] = ki; off[j] = kj
                        acc += wi * wj * g_at(tuple(off))
                acc /= h[i] * h[j]
            ddg[:, i, j] = acc
            ddg[:, j, i] = acc
    return g, dg, ddg


def _geometry(metric_fn, points, step):
    points = np.atleast_2d(np.asarray(points, float))
    if points.shape[1] != 4:
        raise ValueError("points must have shape (N, 4) in the chart's coordinate order")
    h = np.broadcast_to(np.asarray(step, float), (4,)).copy()
    g, dg, ddg = _metric_derivatives(metric_fn, points, h)
    ginv = np.linalg.inv(g)
    # Gamma^r_{mn} = 1/2 g^{rs} (d_m g_{sn} + d_n g_{sm} - d_s g_{mn})
    # build Gamma_{s m k} = 1/2 (d_m g_{sk} + d_k g_{sm} - d_s g_{mk})
    Gam_low = 0.5 * (np.einsum("nmsk->nsmk", dg) + np.einsum("nksm->nsmk", dg) - np.einsum("nsmk->nsmk", dg))
    Gam = np.einsum("nrs,nsmk->nrmk", ginv, Gam_low)
    # derivative of inverse metric: d_l g^{rs} = -g^{ra} d_l g_{ab} g^{bs}
    dginv = -np.einsum("nra,nlab,nbs->nlrs", ginv, dg, ginv)
    # d_l Gamma_low_{s m k}
    dGam_low = 0.5 * (np.einsum("nlmsk->nlsmk", ddg) + np.einsum("nlksm->nlsmk", ddg)
                      - np.einsum("nlsmk->nlsmk", ddg))
    dGam = np.einsum("nlrs,nsmk->nlrmk", dginv, Gam_low) + np.einsum("nrs,nlsmk->nlrmk", ginv, dGam_low)
    return points, g, ginv, Gam, dGam


def christoffel(metric_fn: Callable[[np.ndarray], np.ndarray], points: np.ndarray,
                step: Any = 1e-2) -> np.ndarray:
    """Christoffel symbols ``Gamma[n, rho, mu, nu]`` at each point.

    ``metric_fn(points)`` takes an (N, 4) array of chart coordinates and returns
    the (N, 4, 4) lower-index metric. Derivatives use 4th-order central
    differences with spacing ``step`` (scalar or per-coordinate).
    """
    return _geometry(metric_fn, points, step)[3]


def riemann(metric_fn: Callable[[np.ndarray], np.ndarray], points: np.ndarray, step: Any = 1e-2
            ) -> np.ndarray:
    """Riemann tensor ``R[n, rho, sigma, mu, nu]`` (first index up)."""
    return einstein_tensor(metric_fn, points, step)["riemann"]


def einstein_tensor(metric_fn: Callable[[np.ndarray], np.ndarray], points: np.ndarray, step: Any = 1e-2
                    ) -> Dict[str, np.ndarray]:
    """Curvature at the given points.

    Returns a dict with ``metric``, ``inverse``, ``riemann``, ``ricci``
    (``R_{mu nu}``), ``scalar`` (``R``) and ``einstein`` (``G_{mu nu}``).
    """
    pts, g, ginv, Gam, dGam = _geometry(metric_fn, points, step)
    n = len(pts)
    R = np.zeros((n, 4, 4, 4, 4))
    for r in range(4):
        for s in range(4):
            for m in range(4):
                for k in range(4):
                    val = dGam[:, m, r, k, s] - dGam[:, k, r, m, s]
                    val = val + np.einsum("nl,nl->n", Gam[:, r, m, :], Gam[:, :, k, s])
                    val = val - np.einsum("nl,nl->n", Gam[:, r, k, :], Gam[:, :, m, s])
                    R[:, r, s, m, k] = val
    ricci = np.einsum("nrsrk->nsk", R)
    scalar = np.einsum("nsk,nsk->n", ginv, ricci)
    G = ricci - 0.5 * g * scalar[:, None, None]
    return {"metric": g, "inverse": ginv, "riemann": R, "ricci": ricci, "scalar": scalar, "einstein": G}


@dataclass
class EinsteinCheck:
    """Residuals of the Einstein equations at sample points."""

    components: str
    residual: np.ndarray          # (N, 4) constraints or (N, 4, 4) full equations
    relative: float               # max over points of |residual| / scale
    scale: np.ndarray             # per-point normalisation
    tolerance: float
    passed: bool

    def summary(self) -> str:
        flag = "PASS" if self.passed else "FAIL"
        return (f"{flag}  Einstein {self.components}: max relative violation={self.relative:.3e}  "
                f"(tol {self.tolerance:.1e})")

    def __str__(self) -> str:
        return self.summary()


def _einstein_residual(metric_fn, points, step, stress_energy, Lambda, coupling, tol=1e-5):
    c = einstein_tensor(metric_fn, points, step)
    g, G, R = c["metric"], c["einstein"], c["riemann"]
    T = np.zeros_like(G) if stress_energy is None else np.asarray(stress_energy(np.atleast_2d(points)), float)
    full = G + Lambda * g - coupling * T
    scale = (np.abs(R).reshape(len(g), -1).max(axis=1) + np.abs(coupling * T).reshape(len(g), -1).max(axis=1)
             + abs(Lambda))
    # Round-off allowance: second differences of an O(|g|) metric carry ~eps |g| / h^2 of numerical curvature even
    # when the metric is exactly flat. A violation below 100x that level counts as satisfied, so the relative
    # measure is never taken against a scale smaller than allowance / tol.
    h_min = float(np.min(np.broadcast_to(np.asarray(step, float), (4,))))
    allowance = 100.0 * np.finfo(float).eps * float(np.abs(g).max()) / h_min ** 2
    return c, full, np.maximum(scale, max(allowance / max(tol, 1e-300), 1e-300))


def check_einstein_equations(metric_fn: Callable[[np.ndarray], np.ndarray], points: np.ndarray, *,
                             stress_energy: Optional[Callable[[np.ndarray], np.ndarray]] = None,
                             Lambda: float = 0.0, coupling: float = 8.0 * np.pi, step: Any = 1e-2,
                             tol: float = 1e-5) -> EinsteinCheck:
    """Full field equations ``G_{mu nu} + Lambda g_{mu nu} = coupling * T_{mu nu}``.

    ``stress_energy(points)`` returns the lower-index ``T_{mu nu}`` as (N, 4, 4);
    omit it for vacuum. ``coupling`` is 8*pi in geometric units (G = c = 1).
    The violation is normalised by the size of the Riemann tensor and the
    source, so it is dimensionless and comparable between points.
    """
    _, full, scale = _einstein_residual(metric_fn, points, step, stress_energy, Lambda, coupling, tol)
    rel = np.abs(full).reshape(len(full), -1).max(axis=1) / scale
    return EinsteinCheck("equations", full, float(rel.max()), scale, tol, bool(rel.max() <= tol))


def check_einstein_constraints(metric_fn: Callable[[np.ndarray], np.ndarray], points: np.ndarray, *,
                               stress_energy: Optional[Callable[[np.ndarray], np.ndarray]] = None,
                               Lambda: float = 0.0, coupling: float = 8.0 * np.pi, step: Any = 1e-2,
                               tol: float = 1e-5, time_index: int = 0) -> EinsteinCheck:
    """The four constraint equations (Hamiltonian and momentum constraints).

    These are ``C_nu = g^{0 a} (G_{a nu} + Lambda g_{a nu} - coupling T_{a nu})``
    (the ``t`` row of the mixed field equations), which contain no second time
    derivatives of the metric, so they must hold on every time slice
    independently of how the evolution equations were solved. ``time_index`` is
    the position of the time coordinate (0 for the library's ``[t, x, y, z]``).
    """
    c, full, scale = _einstein_residual(metric_fn, points, step, stress_energy, Lambda, coupling, tol)
    ginv = c["inverse"]
    C = np.einsum("na,nak->nk", ginv[:, time_index, :], full)
    rel = np.abs(C).max(axis=1) / scale
    return EinsteinCheck("constraints", C, float(rel.max()), scale, tol, bool(rel.max() <= tol))