"""Spectral methods and spectral analysis (NumPy/SciPy only).

Two halves that belong together:

**Spectral discretisations** (exponential convergence for smooth problems)

* :func:`cheb`, :func:`fourier_diff`, :func:`legendre_gauss_lobatto`,
  :func:`clenshaw_curtis`, :func:`chebyshev_interpolate`: nodes and differentiation matrices.
* :func:`collocation_eig`: the general boundary-value *eigenproblem* ``L u = lambda M u`` with any set of linear
  boundary constraints (Dirichlet, Neumann, Robin, clamped ``u = u' = 0`` ...), solved by collocation.
* :func:`sturm_liouville`: ``-(p y')' + q y = lambda w y`` on an interval with any of those boundary conditions,
  or periodic.
* :func:`schrodinger_dvr`: matrix-free sine / Fourier discrete-variable representation for the stationary
  Schrodinger equation in 1, 2 or 3 dimensions (symmetric, so the spectrum is exactly real).

**Spectral analysis** (what to do with a spectrum once you have it)

* counting function, Weyl's law, heat trace and zeta function: :func:`counting_function`, :func:`weyl_law`,
  :func:`heat_trace`, :func:`spectral_zeta`;
* densities of states: :func:`density_of_states` (broadened) and :func:`kpm_dos` (kernel polynomial method for
  large sparse operators, no diagonalisation);
* level statistics: :func:`unfold_spectrum`, :func:`spacing_ratios`, :func:`level_statistics`,
  :func:`wigner_surmise`;
* resolvents: :func:`green_function`, :func:`local_dos`, :func:`spectral_function`;
* functional calculus: :func:`matrix_function`, :func:`spectral_projector`.

Conventions: ``cheb`` returns *ascending* nodes ``x_0 < ... < x_N``; eigenvalues are sorted by increasing real part.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sps
import scipy.sparse.linalg as spla

__all__ = [
    "eigsh_complete",
    "cheb", "chebyshev_nodes", "clenshaw_curtis", "chebyshev_interpolate", "fourier_diff",
    "legendre_gauss_lobatto", "SpectralEigenResult", "collocation_eig", "sturm_liouville", "schrodinger_dvr",
    "DVRResult", "counting_function", "weyl_law", "heat_trace", "spectral_zeta", "density_of_states", "kpm_dos",
    "unfold_spectrum", "spacing_ratios", "level_statistics", "LevelStatistics", "wigner_surmise",
    "poisson_spacing", "green_function", "local_dos", "spectral_function", "matrix_function",
    "spectral_projector", "REFERENCE_SPACING_RATIO",
]

Bounds = Tuple[float, float]
ArrayLike = Union[float, Sequence[float], np.ndarray]


# ===================================================================== nodes and matrices
def chebyshev_nodes(N: int, bounds: Bounds = (-1.0, 1.0)) -> np.ndarray:
    """Chebyshev-Gauss-Lobatto nodes ``x_j = -cos(pi j / N)`` mapped to ``bounds`` (ascending)."""
    if N < 1:
        raise ValueError("N must be >= 1")
    a, b = map(float, bounds)
    return a + (b - a) * (1.0 - np.cos(np.pi * np.arange(N + 1) / N)) / 2.0


def cheb(N: int, bounds: Bounds = (-1.0, 1.0)) -> Tuple[np.ndarray, np.ndarray]:
    """Chebyshev differentiation matrix ``D`` and nodes ``x`` on ``bounds`` (ascending nodes).

    ``D @ f(x)`` approximates ``f'(x)`` with spectral accuracy; ``D @ D`` is the second derivative.
    """
    if N < 1:
        raise ValueError("N must be >= 1")
    x = -np.cos(np.pi * np.arange(N + 1) / N)
    c = np.hstack([2.0, np.ones(N - 1), 2.0]) * (-1.0) ** np.arange(N + 1)
    dX = x[:, None] - x[None, :]
    D = np.outer(c, 1.0 / c) / (dX + np.eye(N + 1))
    D -= np.diag(D.sum(axis=1))                       # negative-sum trick: rows sum to zero
    a, b = map(float, bounds)
    return D * (2.0 / (b - a)), a + (b - a) * (x + 1.0) / 2.0


def clenshaw_curtis(N: int, bounds: Bounds = (-1.0, 1.0)) -> np.ndarray:
    """Clenshaw-Curtis quadrature weights at the :func:`cheb` nodes (exact for degree ``N`` polynomials)."""
    theta = np.pi * np.arange(N + 1) / N
    w = np.zeros(N + 1)
    ii = np.arange(1, N)
    v = np.ones(N - 1)
    if N % 2 == 0:
        w[0] = w[N] = 1.0 / (N ** 2 - 1)
        for k in range(1, N // 2):
            v -= 2.0 * np.cos(2 * k * theta[ii]) / (4 * k ** 2 - 1)
        v -= np.cos(N * theta[ii]) / (N ** 2 - 1)
    else:
        w[0] = w[N] = 1.0 / N ** 2
        for k in range(1, (N - 1) // 2 + 1):
            v -= 2.0 * np.cos(2 * k * theta[ii]) / (4 * k ** 2 - 1)
    w[ii] = 2.0 * v / N
    a, b = map(float, bounds)
    return w * (b - a) / 2.0


def chebyshev_interpolate(values: np.ndarray, x_new: ArrayLike, bounds: Bounds = (-1.0, 1.0)) -> np.ndarray:
    """Barycentric interpolation of ``values`` given at :func:`cheb` nodes to arbitrary ``x_new``.

    ``values`` may be 1-D ``(N+1,)`` or 2-D ``(N+1, m)`` (interpolated column by column).
    """
    values = np.asarray(values)
    N = values.shape[0] - 1
    a, b = map(float, bounds)
    x = a + (b - a) * (1.0 - np.cos(np.pi * np.arange(N + 1) / N)) / 2.0
    w = (-1.0) ** np.arange(N + 1)
    w[0] *= 0.5
    w[-1] *= 0.5
    xn = np.atleast_1d(np.asarray(x_new, dtype=float))
    diff = xn[:, None] - x[None, :]
    exact = np.isclose(diff, 0.0, atol=1e-14 * max(1.0, abs(b - a)))
    diff[exact] = 1.0
    ww = w[None, :] / diff
    num = ww @ values
    den = ww.sum(axis=1)
    out = num / (den[:, None] if values.ndim == 2 else den)
    hit = exact.any(axis=1)
    if hit.any():
        out[hit] = values[exact[hit].argmax(axis=1)]
    return out if np.ndim(x_new) else out[0]


def fourier_diff(N: int, order: int = 1, period: float = 2 * np.pi) -> Tuple[np.ndarray, np.ndarray]:
    """Periodic Fourier differentiation matrix of the given ``order`` on ``N`` equispaced points.

    Returns ``(D, x)`` with ``x = period * arange(N) / N``. The Nyquist mode is handled so that odd-order
    matrices are real and antisymmetric and even-order matrices real and symmetric.
    """
    if N < 2:
        raise ValueError("N must be >= 2")
    if order < 0:
        raise ValueError("order must be >= 0")
    k = np.fft.fftfreq(N, d=1.0 / N) * (2 * np.pi / period)
    mult = (1j * k) ** order
    if N % 2 == 0 and order % 2 == 1:
        mult[N // 2] = 0.0                            # odd derivative kills the Nyquist mode
    D = np.fft.ifft(mult[:, None] * np.fft.fft(np.eye(N), axis=0), axis=0).real
    return D, period * np.arange(N) / N


def legendre_gauss_lobatto(N: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Legendre-Gauss-Lobatto nodes, weights and differentiation matrix on ``[-1, 1]`` (``N + 1`` points).

    The natural nodes for spectral-element and Galerkin methods (the weights are the lumped mass matrix).
    """
    if N < 1:
        raise ValueError("N must be >= 1")
    x = -np.cos(np.pi * np.arange(N + 1) / N)         # Chebyshev start, then Newton on (1-x^2) P_N'
    P = np.zeros((N + 1, N + 1))
    xold = 2 * np.ones_like(x)
    while np.max(np.abs(x - xold)) > 1e-15:
        xold = x.copy()
        P[:, 0] = 1.0
        P[:, 1] = x
        for k in range(2, N + 1):
            P[:, k] = ((2 * k - 1) * x * P[:, k - 1] - (k - 1) * P[:, k - 2]) / k
        x = xold - (x * P[:, N] - P[:, N - 1]) / ((N + 1) * P[:, N])
    w = 2.0 / (N * (N + 1) * P[:, N] ** 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        D = (P[:, N][:, None] / P[:, N][None, :]) / (x[:, None] - x[None, :])
    np.fill_diagonal(D, 0.0)
    D[0, 0] = -N * (N + 1) / 4.0
    D[N, N] = N * (N + 1) / 4.0
    return x, w, D


# ===================================================================== collocation eigenproblems
@dataclass
class SpectralEigenResult:
    """Eigenpairs of a collocation problem.

    ``values`` are sorted by increasing real part; ``vectors[:, i]`` is the eigenfunction sampled at the nodes
    ``x``. :meth:`evaluate` interpolates an eigenfunction anywhere on the interval (Chebyshev) or on the
    periodic cell (Fourier).
    """

    values: np.ndarray
    vectors: np.ndarray
    x: np.ndarray
    bounds: Bounds
    kind: str = "chebyshev"
    info: Dict[str, Any] = field(default_factory=dict)

    def evaluate(self, i: int, x_new: ArrayLike) -> np.ndarray:
        v = self.vectors[:, i]
        if self.kind == "chebyshev":
            return chebyshev_interpolate(v, x_new, self.bounds)
        a, b = self.bounds
        n = len(v)
        c = np.fft.fft(v) / n
        k = np.fft.fftfreq(n, d=1.0 / n) * (2 * np.pi / (b - a))
        xs = np.atleast_1d(np.asarray(x_new, float)) - a
        if n % 2 == 0:                                 # Nyquist mode: real interpolant uses cos(k_N x)
            c = c.copy()
            c[n // 2] *= 0.5
            kn = abs(k[n // 2])
            out = (c[None, :] * np.exp(1j * k[None, :] * xs[:, None])).sum(axis=1) \
                + c[n // 2] * np.exp(1j * kn * xs)
        else:
            out = (c[None, :] * np.exp(1j * k[None, :] * xs[:, None])).sum(axis=1)
        out = out.real if np.isrealobj(v) else out
        return out if np.ndim(x_new) else out[0]

    def __len__(self) -> int:
        return len(self.values)

    def __repr__(self) -> str:
        head = ", ".join(f"{v:.6g}" for v in self.values[:4])
        return f"<SpectralEigenResult {self.kind} N={len(self.x) - 1} values=[{head}{', ...' if len(self.values) > 4 else ''}]>"


def collocation_eig(
    L: np.ndarray,
    M: Optional[np.ndarray],
    constraints: np.ndarray,
    *,
    drop_rows: Optional[Sequence[int]] = None,
    n_eigs: Optional[int] = None,
    sort_by: str = "real",
    x: Optional[np.ndarray] = None,
    bounds: Bounds = (-1.0, 1.0),
    finite_only: bool = True,
) -> SpectralEigenResult:
    """Solve ``L u = lambda M u`` on collocation nodes subject to linear constraints ``C u = 0``.

    ``u`` is restricted to the null space of ``constraints`` (so every boundary condition is satisfied
    *exactly*), and ``len(constraints)`` equations are dropped (by default half from each end of the
    node list, the standard choice for boundary-value problems). This handles Dirichlet, Neumann, Robin
    and clamped (``u = u' = 0``) conditions in one code path, and generalised problems with a singular ``M``.

    Parameters
    ----------
    L, M : ``(N+1, N+1)`` collocation matrices (``M=None`` means identity).
    constraints : ``(m, N+1)`` matrix ``C``; each row is one linear boundary condition on the node values.
    drop_rows : rows of the discrete equations to discard (default: ``m//2`` from each end).
    n_eigs : keep the first ``n_eigs`` after sorting (default: all).
    sort_by : ``"real"`` (default), ``"imag"`` (descending: most unstable first) or ``"abs"``.
    finite_only : drop infinite / NaN generalised eigenvalues.
    """
    L = np.asarray(L)
    n = L.shape[0]
    M = np.eye(n) if M is None else np.asarray(M)
    C = np.atleast_2d(np.asarray(constraints))
    m = C.shape[0]
    Z = sla.null_space(C)                              # u = Z c satisfies C u = 0 exactly
    if drop_rows is None:
        drop_rows = list(range(m // 2)) + list(range(n - (m - m // 2), n))
    keep = np.setdiff1d(np.arange(n), np.asarray(list(drop_rows), dtype=int))
    if len(keep) != Z.shape[1]:
        raise ValueError(f"constraints leave {Z.shape[1]} unknowns but {len(keep)} equations are kept; "
                         "adjust drop_rows")
    w, V = sla.eig(L[keep] @ Z, M[keep] @ Z)
    ok = np.isfinite(w) if finite_only else np.ones(len(w), bool)
    w, V = w[ok], V[:, ok]
    if sort_by == "real":
        order = np.argsort(w.real, kind="stable")
    elif sort_by == "imag":
        order = np.argsort(-w.imag, kind="stable")
    elif sort_by == "abs":
        order = np.argsort(np.abs(w), kind="stable")
    else:
        raise ValueError("sort_by must be 'real', 'imag' or 'abs'")
    if n_eigs is not None:
        order = order[:n_eigs]
    vecs = Z @ V[:, order]
    vecs /= np.where(np.max(np.abs(vecs), axis=0) > 0, np.max(np.abs(vecs), axis=0), 1.0)
    if np.allclose(w.imag, 0.0, atol=1e-10 * max(1.0, np.abs(w).max())):
        w = w.real
        if np.allclose(vecs.imag, 0.0):
            vecs = vecs.real
    return SpectralEigenResult(w[order], vecs, x if x is not None else np.arange(n, dtype=float), bounds)


def _as_fn(f: Union[float, Callable[[np.ndarray], np.ndarray]]) -> Callable[[np.ndarray], np.ndarray]:
    if callable(f):
        return lambda x: np.asarray(f(x), dtype=float) * np.ones_like(x)
    c = float(f)
    return lambda x: c * np.ones_like(x)


def _bc_row(bc: Any, D_row: np.ndarray, e_row: np.ndarray) -> np.ndarray:
    """One boundary-condition row ``a u + b u'`` from a spec (see :func:`sturm_liouville`)."""
    if isinstance(bc, str):
        key = bc.lower()
        if key == "dirichlet":
            return e_row
        if key == "neumann":
            return D_row
        raise ValueError(f"unknown boundary condition {bc!r}")
    a, b = bc                                          # Robin: a u + b u' = 0
    return a * e_row + b * D_row


def sturm_liouville(
    p: Union[float, Callable] = 1.0,
    q: Union[float, Callable] = 0.0,
    w: Union[float, Callable] = 1.0,
    bounds: Bounds = (0.0, 1.0),
    *,
    N: int = 64,
    bc: Union[str, Tuple[Any, Any]] = ("dirichlet", "dirichlet"),
    n_eigs: int = 10,
) -> SpectralEigenResult:
    """Spectral solution of the Sturm-Liouville problem ``-(p y')' + q y = lambda w y``.

    ``p, q, w`` are numbers or vectorised callables of ``x``; ``bc`` is a pair for the two ends, each one of
    ``"dirichlet"``, ``"neumann"`` or a Robin pair ``(a, b)`` meaning ``a y + b y' = 0``; or the string
    ``"periodic"`` (Fourier collocation, then ``N`` is the number of points and ``bounds`` one period).

    Chebyshev collocation converges geometrically: ``N = 32`` already gives the first eigenvalues of smooth
    problems to machine precision.
    """
    pf, qf, wf = _as_fn(p), _as_fn(q), _as_fn(w)
    if isinstance(bc, str) and bc.lower() == "periodic":
        period = bounds[1] - bounds[0]
        D1, xr = fourier_diff(N, 1, period)
        x = bounds[0] + xr
        L = -D1 @ np.diag(pf(x)) @ D1 + np.diag(qf(x))
        M = np.diag(wf(x))
        vals, vecs = sla.eig(L, M)
        order = np.argsort(vals.real, kind="stable")[:n_eigs]
        vals, vecs = vals[order], vecs[:, order]
        if np.allclose(vals.imag, 0, atol=1e-9 * max(1.0, abs(vals).max())):
            vals = vals.real
            vecs = vecs.real if np.allclose(vecs.imag, 0) else vecs
        return SpectralEigenResult(np.asarray(vals), vecs, x, bounds, kind="fourier")
    if isinstance(bc, str):
        bc = (bc, bc)
    D, x = cheb(N, bounds)
    pv = pf(x)
    L = -(np.diag(pv) @ (D @ D) + np.diag(D @ pv) @ D) + np.diag(qf(x))
    M = np.diag(wf(x))
    I = np.eye(N + 1)
    C = np.vstack([_bc_row(bc[0], D[0], I[0]), _bc_row(bc[1], D[N], I[N])])
    res = collocation_eig(L, M, C, n_eigs=n_eigs, x=x, bounds=bounds)
    res.info["bc"] = bc
    return res


# ===================================================================== discrete variable representation
@dataclass
class DVRResult:
    """Eigenpairs of :func:`schrodinger_dvr`. ``vectors[..., i]`` has shape ``(n,) * dim`` per state."""

    values: np.ndarray
    vectors: np.ndarray
    axes: List[np.ndarray]
    spacing: List[float]
    bc: str

    def mode(self, i: int) -> np.ndarray:
        return self.vectors[..., i]

    def __repr__(self) -> str:
        head = ", ".join(f"{v:.8g}" for v in self.values[:4])
        return f"<DVRResult dim={len(self.axes)} n={len(self.axes[0])} E=[{head}{', ...' if len(self.values) > 4 else ''}]>"


def _kinetic_1d(n: int, length: float, bc: str, hbar: float, mass: float) -> np.ndarray:
    pref = hbar ** 2 / (2.0 * mass)
    if bc == "dirichlet":
        j = np.arange(1, n + 1)
        S = np.sqrt(2.0 / (n + 1)) * np.sin(np.pi * np.outer(j, j) / (n + 1))
        k = j * np.pi / length
        return pref * (S * k ** 2) @ S
    D2, _ = fourier_diff(n, 2, length)
    return -pref * 0.5 * (D2 + D2.T)


def schrodinger_dvr(
    V: Union[None, float, Callable[[np.ndarray], np.ndarray]],
    bounds: Sequence[Bounds],
    n: Union[int, Sequence[int]] = 48,
    n_states: int = 6,
    *,
    hbar: float = 1.0,
    mass: float = 1.0,
    bc: str = "dirichlet",
    dense_limit: int = 1500,
) -> DVRResult:
    """Lowest eigenstates of ``-hbar^2/(2m) Laplacian + V`` on a box by a (sine or Fourier) DVR.

    ``V`` is evaluated on the grid, ``V(points) -> (n_points,)`` with points of shape ``(n_points, dim)``
    (or a constant, or ``None``). The kinetic operator is applied matrix-free, one axis at a time, so
    3-D problems with ~10^5 points are cheap. Because the scheme is symmetric, eigenvalues are real and
    eigenvectors orthonormal; for smooth ``V`` the error decays exponentially in ``n``.

    ``bc`` is ``"dirichlet"`` (box with hard walls) or ``"periodic"``.
    """
    bc = bc.lower()
    if bc not in ("dirichlet", "periodic"):
        raise ValueError("bc must be 'dirichlet' or 'periodic'")
    bounds = [tuple(map(float, b)) for b in bounds]
    d = len(bounds)
    ns = [int(n)] * d if np.isscalar(n) else [int(v) for v in n]
    axes, hs, Ts = [], [], []
    for (lo, hi), ni in zip(bounds, ns):
        if bc == "dirichlet":
            h = (hi - lo) / (ni + 1)
            ax = lo + h * np.arange(1, ni + 1)
        else:
            h = (hi - lo) / ni
            ax = lo + h * np.arange(ni)
        axes.append(ax)
        hs.append(h)
        Ts.append(_kinetic_1d(ni, hi - lo, bc, hbar, mass))
    shape = tuple(ns)
    N = int(np.prod(shape))
    pts = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, d)
    if V is None:
        Vg = np.zeros(N)
    elif callable(V):
        Vg = np.asarray(V(pts), dtype=float).reshape(N)
    else:
        Vg = np.full(N, float(V))

    def matvec(v):
        arr = np.asarray(v).reshape(shape + ((-1,) if np.ndim(v) == 2 else ()))
        out = np.zeros_like(arr, dtype=np.result_type(arr.dtype, float))
        for ax, T in enumerate(Ts):
            out += np.moveaxis(np.tensordot(T, arr, axes=([1], [ax])), 0, ax)
        out = out.reshape(N, -1) if np.ndim(v) == 2 else out.reshape(N)
        return out + (Vg[:, None] * np.asarray(v) if np.ndim(v) == 2 else Vg * np.asarray(v))

    k = min(n_states, N - 1)
    if N <= dense_limit:
        H = np.zeros((N, N))
        for ax in range(d):
            pre = int(np.prod(shape[:ax]))
            post = int(np.prod(shape[ax + 1:]))
            H += np.kron(np.kron(np.eye(pre), Ts[ax]), np.eye(post))
        H += np.diag(Vg)
        w, U = sla.eigh(H, subset_by_index=[0, k - 1])
    else:
        op = spla.LinearOperator((N, N), matvec=matvec, matmat=matvec, dtype=float)
        w, U = eigsh_complete(op, k, which="SA", tol=1e-12)
    vol = float(np.prod(hs))
    U = U / np.sqrt(vol)                                # continuum normalisation: sum |psi|^2 dV = 1
    return DVRResult(w, U.reshape(shape + (k,)), axes, hs, bc)


# ===================================================================== degeneracy-safe sparse eigensolver
def eigsh_complete(A, k: int, *, which: str = "SA", sigma: Optional[float] = None, tol: float = 0.0,
                   rounds: int = 8) -> Tuple[np.ndarray, np.ndarray]:
    """Like ``scipy.sparse.linalg.eigsh`` for a symmetric matrix or ``LinearOperator``, but it does not lose
    degenerate copies.

    A Lanczos run builds one Krylov space from one start vector, which holds only *one* vector of each eigenspace;
    ARPACK recovers the other copies of a degenerate level (squares, cubes, harmonic oscillators in 2-D and 3-D,
    rotationally symmetric shapes) only by rounding error, so ``k`` requested states may silently omit a copy. Here
    the search is repeated on the orthogonal complement of the vectors already found, until no eigenvalue better than
    the ``k``-th turns up. ``which`` is ``'SA'`` or ``'LA'``; with ``sigma`` (a real shift, matrix input only) the
    ``k`` eigenvalues nearest ``sigma`` are returned by shift-and-invert. Returns ``(values, vectors)``, ascending.
    """
    import scipy.sparse as sps
    N = A.shape[0]
    k = int(min(k, N - 2))
    if sigma is not None:
        lu = spla.splu((sps.csc_matrix(A) - sigma * sps.identity(N, format="csc")).tocsc())
        base = spla.LinearOperator((N, N), matvec=lu.solve, matmat=lu.solve, dtype=A.dtype)
        inner, art_sign = "LM", 0.0
        score = lambda mu: -np.abs(mu)
        to_eig = lambda mu: sigma + 1.0 / mu
    else:
        if which not in ("SA", "LA"):
            raise ValueError("which must be 'SA' or 'LA' (or pass sigma for interior eigenvalues)")
        base = spla.aslinearoperator(A)
        inner, art_sign = which, (1.0 if which == "SA" else -1.0)
        score = (lambda mu: mu) if which == "SA" else (lambda mu: -mu)
        to_eig = lambda mu: mu
    mu, U = spla.eigsh(base, k=k, which=inner, tol=tol)
    for _ in range(rounds):
        keep = np.argsort(score(mu))[:k]
        mu, U = mu[keep], U[:, keep]
        if U.shape[1] + k + 2 > N:
            break
        worst = score(mu).max()
        art = art_sign * 10.0 * (np.abs(mu).max() + 1.0)
        Uh = U.conj().T

        def mv(v, U=U, Uh=Uh, art=art):
            pv = v - U @ (Uh @ v)                           # project out the vectors already found ...
            w = base.matmat(pv) if pv.ndim == 2 else base.matvec(pv)
            return w - U @ (Uh @ w) + art * (v - pv)        # ... and park them at an unwanted eigenvalue
        op2 = spla.LinearOperator((N, N), matvec=mv, matmat=mv, dtype=base.dtype)
        mu2, U2 = spla.eigsh(op2, k=k, which=inner, tol=tol)
        better = score(mu2) < worst - 1e-9 * max(abs(worst), 1.0)
        if not better.any():
            break
        mu, U = np.concatenate([mu, mu2[better]]), np.hstack([U, U2[:, better]])
        U, _ = np.linalg.qr(U)                           # re-orthonormalise the merged set
    keep = np.argsort(score(mu))[:k]
    w = to_eig(mu[keep])
    order = np.argsort(w)
    return w[order], U[:, keep][:, order]


# ===================================================================== counting, Weyl, heat trace
def counting_function(eigs: ArrayLike, lam: ArrayLike) -> np.ndarray:
    """Staircase ``N(lam) = #{eigenvalues <= lam}``."""
    e = np.sort(np.asarray(eigs, dtype=float).ravel())
    return np.searchsorted(e, np.asarray(lam, dtype=float), side="right")


def weyl_law(volume: float, lam: ArrayLike, dim: int = 2, boundary_measure: Optional[float] = None,
             bc: str = "dirichlet") -> np.ndarray:
    """Weyl asymptotics for the counting function of ``-Laplacian`` eigenvalues ``lam`` (not frequencies).

    Leading term ``omega_d V lam^{d/2} / (2 pi)^d``; if ``boundary_measure`` (perimeter / surface area) is given,
    the second term ``-+ omega_{d-1} S lam^{(d-1)/2} / (4 (2 pi)^{d-1})`` is added (minus sign for Dirichlet, plus
    for Neumann). ``omega_k`` is the volume of the unit k-ball.
    """
    lam = np.asarray(lam, dtype=float)
    om = lambda k: math.pi ** (k / 2) / math.gamma(k / 2 + 1)
    out = om(dim) * volume * np.maximum(lam, 0.0) ** (dim / 2) / (2 * math.pi) ** dim
    if boundary_measure is not None:
        sign = {"dirichlet": -1.0, "neumann": +1.0}[bc.lower()]
        out = out + sign * om(dim - 1) * boundary_measure * np.maximum(lam, 0.0) ** ((dim - 1) / 2) \
            / (4.0 * (2 * math.pi) ** (dim - 1))
    return out


def heat_trace(eigs: ArrayLike, t: ArrayLike) -> np.ndarray:
    """``K(t) = sum_n exp(-lambda_n t)``; for a planar Dirichlet domain
    ``K(t) ~ A/(4 pi t) - P/(8 sqrt(pi t)) + chi/6`` (Kac), with ``chi`` the Euler characteristic."""
    e = np.asarray(eigs, dtype=float).ravel()
    tt = np.atleast_1d(np.asarray(t, dtype=float))
    out = np.exp(-np.outer(tt, e - e.min())).sum(axis=1) * np.exp(-tt * e.min())
    return out if np.ndim(t) else out[0]


def spectral_zeta(eigs: ArrayLike, s: ArrayLike) -> np.ndarray:
    """Truncated spectral zeta function ``sum_n lambda_n^{-s}`` over the positive eigenvalues given
    (converges for ``Re s > d/2``; for smaller ``s`` this is only a partial sum)."""
    e = np.asarray(eigs, dtype=float).ravel()
    e = e[e > 0]
    ss = np.atleast_1d(np.asarray(s, dtype=float))
    out = (e[None, :] ** (-ss[:, None])).sum(axis=1)
    return out if np.ndim(s) else out[0]


# ===================================================================== densities of states
def density_of_states(eigs: ArrayLike, energies: ArrayLike, width: float,
                      kernel: str = "gaussian") -> np.ndarray:
    """Broadened density of states ``rho(E) = sum_n delta_width(E - E_n)`` (integrates to the number of levels)."""
    e = np.asarray(eigs, dtype=float).ravel()
    E = np.atleast_1d(np.asarray(energies, dtype=float))
    x = E[:, None] - e[None, :]
    if kernel == "gaussian":
        out = np.exp(-0.5 * (x / width) ** 2).sum(axis=1) / (width * np.sqrt(2 * np.pi))
    elif kernel == "lorentzian":
        out = (width / np.pi / (x ** 2 + width ** 2)).sum(axis=1)
    else:
        raise ValueError("kernel must be 'gaussian' or 'lorentzian'")
    return out if np.ndim(energies) else out[0]


def _spectral_bounds(H, margin: float = 0.01) -> Tuple[float, float]:
    if sps.issparse(H) or isinstance(H, spla.LinearOperator):
        n = H.shape[0]
        try:
            hi = spla.eigsh(H, k=1, which="LA", return_eigenvectors=False, tol=1e-4)[0]
            lo = spla.eigsh(H, k=1, which="SA", return_eigenvectors=False, tol=1e-4)[0]
        except spla.ArpackNoConvergence:                # fall back to a Gershgorin bound
            A = abs(H) if sps.issparse(H) else None
            r = np.asarray(A.sum(axis=1)).ravel() if A is not None else np.full(n, 1.0)
            hi, lo = r.max(), -r.max()
    else:
        w = np.linalg.eigvalsh(np.asarray(H))
        lo, hi = w[0], w[-1]
    pad = margin * (hi - lo) + 1e-12
    return float(lo - pad), float(hi + pad)


def kpm_dos(
    H,
    n_moments: int = 256,
    n_vectors: int = 20,
    *,
    energies: Optional[ArrayLike] = None,
    n_energies: int = 1000,
    bounds: Optional[Tuple[float, float]] = None,
    rng: Union[None, int, np.random.Generator] = 0,
    kernel: str = "jackson",
) -> Tuple[np.ndarray, np.ndarray]:
    """Kernel-polynomial-method density of states of a Hermitian operator, with no diagonalisation.

    Chebyshev moments ``mu_n = Tr T_n(H~) / D`` are estimated stochastically with ``n_vectors`` random-phase
    vectors (cost: ``n_moments * n_vectors`` matrix-vector products) and damped with the Jackson kernel.
    Resolution is ~``(E_max - E_min) / n_moments``. Returns ``(energies, rho)`` with ``rho`` normalised to
    ``integral rho dE = 1`` (multiply by the dimension for a level count). ``H`` can be dense, sparse or a
    ``LinearOperator``.
    """
    n = H.shape[0]
    lo, hi = bounds if bounds is not None else _spectral_bounds(H)
    a, b = (hi - lo) / 2.0, (hi + lo) / 2.0
    gen = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
    mv = (lambda v: H @ v) if not isinstance(H, spla.LinearOperator) else H.matvec
    Ht = lambda v: (mv(v) - b * v) / a
    mu = np.zeros(n_moments)
    for _ in range(n_vectors):
        r0 = np.exp(2j * np.pi * gen.random(n)) if np.iscomplexobj(H) else gen.choice([-1.0, 1.0], size=n)
        t0, t1 = r0, Ht(r0)
        mu[0] += np.real(np.vdot(r0, t0))
        if n_moments > 1:
            mu[1] += np.real(np.vdot(r0, t1))
        for m in range(2, n_moments):
            t0, t1 = t1, 2 * Ht(t1) - t0
            mu[m] += np.real(np.vdot(r0, t1))
    mu /= n_vectors * n
    m = np.arange(n_moments)
    if kernel == "jackson":
        g = ((n_moments - m + 1) * np.cos(np.pi * m / (n_moments + 1))
             + np.sin(np.pi * m / (n_moments + 1)) / np.tan(np.pi / (n_moments + 1))) / (n_moments + 1)
    elif kernel == "none":
        g = np.ones(n_moments)
    else:
        raise ValueError("kernel must be 'jackson' or 'none'")
    if energies is None:
        x = np.cos(np.pi * (np.arange(n_energies) + 0.5) / n_energies)[::-1]
        E = a * x + b
    else:
        E = np.asarray(energies, dtype=float)
        x = np.clip((E - b) / a, -1 + 1e-12, 1 - 1e-12)
    coeff = g * mu
    coeff[1:] *= 2.0
    rho = np.polynomial.chebyshev.chebval(x, coeff) / (np.pi * a * np.sqrt(1 - x ** 2))
    return E, rho


# ===================================================================== level statistics
#: Large-N mean of the consecutive-spacing ratio ``r~ = min(s_n, s_{n+1}) / max(s_n, s_{n+1})`` (Atas et al.,
#: PRL 110, 084101 (2013)); it needs no unfolding.
REFERENCE_SPACING_RATIO: Dict[str, float] = {"poisson": 0.38629, "goe": 0.5307, "gue": 0.5996, "gse": 0.6744}


def unfold_spectrum(eigs: ArrayLike, degree: int = 7, trim: float = 0.0) -> np.ndarray:
    """Map levels to unit mean spacing: ``x_n = N_smooth(E_n)`` from a polynomial fit to the staircase.

    ``trim`` discards that fraction of levels from each end (spectral edges are not universal).
    """
    e = np.sort(np.asarray(eigs, dtype=float).ravel())
    n = len(e)
    stair = np.arange(n) + 0.5
    t = (e - e.min()) / max(e.max() - e.min(), 1e-300) * 2 - 1
    coef = np.polynomial.chebyshev.chebfit(t, stair, min(degree, max(1, n // 10)))
    u = np.polynomial.chebyshev.chebval(t, coef)
    lo, hi = int(trim * n), n - int(trim * n)
    return u[lo:hi]


def spacing_ratios(eigs: ArrayLike) -> np.ndarray:
    """Consecutive-spacing ratios ``r~_n = min(s_n, s_{n+1}) / max(s_n, s_{n+1})`` (degeneracies removed)."""
    e = np.sort(np.asarray(eigs, dtype=float).ravel())
    s = np.diff(e)
    s = s[s > 1e-12 * max(1.0, np.abs(e).max())]
    if len(s) < 2:
        return np.array([])
    return np.minimum(s[:-1], s[1:]) / np.maximum(s[:-1], s[1:])


@dataclass
class LevelStatistics:
    """Summary of a level sequence; :attr:`ensemble` is the nearest of Poisson / GOE / GUE / GSE by ``<r~>``."""

    n_levels: int
    mean_ratio: float
    ratio_error: float
    ensemble: str
    spacings: np.ndarray
    brody: float

    def summary(self) -> str:
        return (f"{self.n_levels} levels: <r> = {self.mean_ratio:.4f} +- {self.ratio_error:.4f} "
                f"(Poisson {REFERENCE_SPACING_RATIO['poisson']:.3f}, GOE {REFERENCE_SPACING_RATIO['goe']:.3f}, "
                f"GUE {REFERENCE_SPACING_RATIO['gue']:.3f}) -> closest: {self.ensemble}; Brody q = {self.brody:.2f}")

    __str__ = summary


def level_statistics(eigs: ArrayLike, *, unfold_degree: int = 7, trim: float = 0.05) -> LevelStatistics:
    """Classify a spectrum as integrable (Poisson) or chaotic (random-matrix) from its level statistics.

    Reports the unfolding-free ``<r~>`` with its standard error, the nearest reference ensemble, and a
    Brody parameter ``q`` (0 = Poisson, 1 = Wigner-Dyson) fitted to the unfolded spacing distribution.
    """
    r = spacing_ratios(eigs)
    if len(r) < 10:
        raise ValueError("need at least ~12 distinct levels")
    mean, err = float(r.mean()), float(r.std(ddof=1) / np.sqrt(len(r)))
    ens = min(REFERENCE_SPACING_RATIO, key=lambda k: abs(REFERENCE_SPACING_RATIO[k] - mean))
    u = unfold_spectrum(eigs, degree=unfold_degree, trim=trim)
    s = np.diff(u)
    s = s[s > 0]
    s = s / s.mean()
    from scipy.optimize import minimize_scalar
    from scipy.special import gamma as G

    def nll(q):                                         # Brody density P(s) = (q+1) b s^q exp(-b s^{q+1})
        b = G((q + 2) / (q + 1)) ** (q + 1)
        return -np.sum(np.log((q + 1) * b) + q * np.log(s) - b * s ** (q + 1))

    q = float(minimize_scalar(nll, bounds=(0.0, 1.5), method="bounded").x)
    return LevelStatistics(len(np.asarray(eigs).ravel()), mean, err, ens, s, q)


def wigner_surmise(s: ArrayLike, beta: int = 1) -> np.ndarray:
    """Wigner surmise ``P_beta(s)`` for the nearest-neighbour spacing of the GOE (1), GUE (2) or GSE (4)."""
    s = np.asarray(s, dtype=float)
    if beta == 1:
        return np.pi / 2 * s * np.exp(-np.pi * s ** 2 / 4)
    if beta == 2:
        return 32 / np.pi ** 2 * s ** 2 * np.exp(-4 * s ** 2 / np.pi)
    if beta == 4:
        return (2 ** 18 / (3 ** 6 * np.pi ** 3)) * s ** 4 * np.exp(-64 * s ** 2 / (9 * np.pi))
    raise ValueError("beta must be 1, 2 or 4")


def poisson_spacing(s: ArrayLike) -> np.ndarray:
    """Nearest-neighbour spacing density of uncorrelated levels, ``exp(-s)``."""
    return np.exp(-np.asarray(s, dtype=float))


# ===================================================================== resolvents
def green_function(H, energy: complex, eta: float = 1e-3, rhs: Optional[np.ndarray] = None):
    """Retarded Green's function ``G(E) = (E + i eta - H)^{-1}`` of a sparse or dense ``H``.

    With ``rhs`` (a vector or matrix) returns ``G @ rhs`` by one sparse solve instead of forming the inverse.
    """
    n = H.shape[0]
    z = complex(energy) + 1j * eta
    if sps.issparse(H):
        A = (z * sps.identity(n, format="csc") - H).tocsc()
        if rhs is None:
            if n > 2000:
                raise ValueError("pass rhs= for large sparse systems (the full inverse is dense)")
            return np.linalg.inv(A.toarray())
        return spla.splu(A).solve(np.asarray(rhs, dtype=complex))
    A = z * np.eye(n) - np.asarray(H)
    return np.linalg.inv(A) if rhs is None else np.linalg.solve(A, rhs)


def local_dos(H, sites: Union[int, Sequence[int]], energies: ArrayLike, eta: float = 1e-2) -> np.ndarray:
    """Local density of states ``-Im G_ii(E + i eta) / pi`` for one site or a list (rows of the result)."""
    idx = [int(sites)] if np.isscalar(sites) else [int(s) for s in sites]
    E = np.atleast_1d(np.asarray(energies, dtype=float))
    n = H.shape[0]
    out = np.zeros((len(idx), len(E)))
    for k, e in enumerate(E):
        rhs = np.zeros((n, len(idx)), dtype=complex)
        for j, i in enumerate(idx):
            rhs[i, j] = 1.0
        G = green_function(H, e, eta, rhs=rhs)
        out[:, k] = [-G[i, j].imag / np.pi for j, i in enumerate(idx)]
    return out[0] if np.isscalar(sites) else out


def spectral_function(H, vector: np.ndarray, energies: ArrayLike, eta: float = 1e-2) -> np.ndarray:
    """Spectral function ``A(E) = -Im <v| G(E + i eta) |v> / pi`` of a state ``v`` (weights of ``v`` on the
    eigenstates of ``H``, broadened by ``eta``)."""
    v = np.asarray(vector, dtype=complex).ravel()
    v = v / np.linalg.norm(v)
    E = np.atleast_1d(np.asarray(energies, dtype=float))
    out = np.array([-np.vdot(v, green_function(H, e, eta, rhs=v)).imag / np.pi for e in E])
    return out if np.ndim(energies) else out[0]


# ===================================================================== functional calculus
def matrix_function(H: np.ndarray, f: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """``f(H)`` for a Hermitian ``H`` by spectral decomposition (e.g. ``exp(-beta H)``, ``sqrt(H)``)."""
    w, U = np.linalg.eigh(np.asarray(H))
    return (U * np.asarray(f(w))) @ U.conj().T


def spectral_projector(H: np.ndarray, window: Tuple[float, float]) -> np.ndarray:
    """Orthogonal projector onto the eigenspaces of Hermitian ``H`` with eigenvalue in ``[lo, hi]``."""
    lo, hi = window
    w, U = np.linalg.eigh(np.asarray(H))
    sel = (w >= lo) & (w <= hi)
    return U[:, sel] @ U[:, sel].conj().T