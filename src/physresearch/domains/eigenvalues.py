"""Eigenvalue problems: energy levels, modes, bands, stability, scattering and resonances.

NumPy/SciPy only (SymPy for :func:`dispersion_relation` and :func:`qnm_wkb` on symbolic potentials).

1. **Stationary problems on arbitrary geometry**: :func:`schrodinger`, :func:`helmholtz` and
   :func:`waveguide_modes` solve ``-hbar^2/(2m) Laplacian psi + V psi = E psi`` (and the Helmholtz and scalar
   waveguide variants) on any signed-distance :class:`physresearch.geometry.Geometry`, in 1-3 dimensions, with a
   symmetric second-order embedded-boundary (ghost-fluid) finite-difference scheme. Boxes also support
   Neumann and periodic walls per axis. Potential wells and quantum dots: :func:`well_potential`.
2. **Band structure of periodic media** (Bloch / Floquet theory): :func:`bloch_bands` is a plane-wave
   expansion for ``-div(a grad u) + V u = lambda b u`` on any 1-3-D lattice, and :func:`schrodinger_bands`,
   :func:`photonic_bands`, :func:`phononic_bands` are the standard specialisations; Brillouin-zone paths from
   :func:`bz_path`. Time-periodic problems: :func:`floquet_multipliers`.
3. **Linear stability and dispersion**: :func:`linear_stability` (Jacobian spectra of ODE fixed points),
   :func:`dispersion_relation` (symbolic ``omega(k)`` of any linearisable PDE system),
   :func:`dispersion_numeric`, and :func:`orr_sommerfeld` (hydrodynamic stability, Chebyshev collocation).
4. **Scattering and resonances**: :func:`smatrix_1d`, :func:`transmission_spectrum`,
   :func:`resonances_complex_scaling`, and black-hole quasi-normal modes: :func:`qnm_wkb`
   (Schutz-Will / Iyer-Will WKB), :func:`schwarzschild_qnm` (Leaver continued fraction with Nollert's
   remainder) and the exact :func:`poschl_teller_qnm`.

All grid problems return an :class:`EigenResult`; eigenvalues are sorted ascending.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sps
import scipy.sparse.linalg as spla

from ..geometry import Geometry
from .spectral import cheb, collocation_eig, eigsh_complete, SpectralEigenResult

__all__ = [
    # grid problems
    "EigenGrid", "EigenResult", "schrodinger", "helmholtz", "waveguide_modes", "well_potential",
    # bands
    "Lattice", "lattice", "BZPath", "bz_path", "bz_grid", "BandStructure", "bloch_bands", "schrodinger_bands",
    "photonic_bands", "phononic_bands", "FloquetResult", "floquet_multipliers",
    # stability
    "StabilityResult", "linear_stability", "DispersionRelation", "dispersion_relation", "dispersion_numeric",
    "orr_sommerfeld", "critical_reynolds",
    # scattering
    "smatrix_1d", "transmission_spectrum", "resonances_complex_scaling", "ResonanceResult", "poschl_teller_qnm",
    "qnm_wkb", "regge_wheeler_potential", "schwarzschild_qnm", "tortoise_coordinate",
]

ArrayLike = Union[float, Sequence[float], np.ndarray]
Domain = Union[Geometry, Sequence[Tuple[float, float]]]
Potential = Union[None, float, Callable[[np.ndarray], np.ndarray]]


# ============================================================================ grid problems
@dataclass
class EigenGrid:
    """The Cartesian grid behind an :class:`EigenResult`.

    ``points`` are the ``n_nodes`` active (interior) nodes, ``shape`` the full tensor grid and ``inside`` the flat
    boolean mask of active nodes on it. Use :meth:`embed` to put a node vector back on the full grid.
    """

    axes: List[np.ndarray]
    shape: Tuple[int, ...]
    spacing: Tuple[float, ...]
    inside: np.ndarray
    points: np.ndarray
    bc: Tuple[str, ...]

    @property
    def dim(self) -> int:
        return len(self.axes)

    @property
    def cell_volume(self) -> float:
        return float(np.prod(self.spacing))

    @property
    def n_nodes(self) -> int:
        return int(self.inside.sum())

    def embed(self, v: np.ndarray, fill: float = np.nan) -> np.ndarray:
        out = np.full(self.inside.shape, fill, dtype=np.result_type(v.dtype, float))
        out[self.inside] = v
        return out.reshape(self.shape)


@dataclass
class EigenResult:
    """Eigenpairs of a grid problem.

    ``values`` ascending; ``vectors[:, i]`` is eigenvector ``i`` on the active nodes, normalised so that
    ``sum |psi|^2 dV = 1``. For Helmholtz problems ``values`` are ``k^2`` (see :attr:`wavenumbers`).
    """

    values: np.ndarray
    vectors: np.ndarray
    grid: EigenGrid
    kind: str = "schrodinger"
    params: Dict[str, Any] = field(default_factory=dict)

    # -- convenience views
    @property
    def energies(self) -> np.ndarray:
        return self.values

    @property
    def wavenumbers(self) -> np.ndarray:
        """``sqrt(lambda)`` for Helmholtz-type problems (``k``)."""
        return np.sqrt(np.maximum(self.values, 0.0))

    @property
    def effective_indices(self) -> np.ndarray:
        """Waveguide modes: ``n_eff = beta / k0`` (``nan`` if not a waveguide result)."""
        return self.params.get("n_eff", np.full(len(self.values), np.nan))

    @property
    def guided(self) -> np.ndarray:
        """Waveguide modes: boolean mask of truly guided modes (``n_eff`` above the cladding index)."""
        return self.params.get("guided", np.ones(len(self.values), bool))

    def mode(self, i: int, fill: float = np.nan) -> np.ndarray:
        """Eigenfunction ``i`` on the full tensor grid (``fill`` outside the domain)."""
        return self.grid.embed(self.vectors[:, i], fill)

    def probability_density(self, i: int) -> np.ndarray:
        return np.abs(self.mode(i, 0.0)) ** 2

    def degeneracies(self, rtol: float = 1e-6, atol: float = 1e-9) -> List[List[int]]:
        """Groups of indices whose eigenvalues agree to ``rtol`` (exact degeneracies up to discretisation error;
        symmetric domains split slightly on a grid, so loosen ``rtol`` to ~1e-3 for curved boundaries)."""
        groups: List[List[int]] = []
        for i, v in enumerate(self.values):
            if groups and abs(v - self.values[groups[-1][0]]) <= atol + rtol * abs(v):
                groups[-1].append(i)
            else:
                groups.append([i])
        return groups

    def expectation(self, i: int, f: Callable[[np.ndarray], np.ndarray]) -> float:
        """``<psi_i| f(x) |psi_i>`` for a function of position."""
        w = np.abs(self.vectors[:, i]) ** 2
        return float(np.sum(w * np.asarray(f(self.grid.points))) * self.grid.cell_volume)

    def plot(self, i: int = 0, ax=None, **kw):  # pragma: no cover - needs matplotlib display
        import matplotlib.pyplot as plt
        ax = ax or plt.subplots()[1]
        z = self.mode(i)
        if self.grid.dim == 1:
            ax.plot(self.grid.axes[0], z, **kw)
        elif self.grid.dim == 2:
            ax.pcolormesh(self.grid.axes[0], self.grid.axes[1], z.T, shading="auto", cmap="RdBu_r", **kw)
            ax.set_aspect("equal")
        else:
            mid = z.shape[2] // 2
            ax.pcolormesh(self.grid.axes[0], self.grid.axes[1], z[:, :, mid].T, shading="auto", cmap="RdBu_r", **kw)
        ax.set_title(f"mode {i}: {self.kind} eigenvalue {self.values[i]:.6g}")
        return ax

    def summary(self, n: int = 8) -> str:
        lines = [f"{self.kind}: {len(self.values)} eigenvalues on {self.grid.n_nodes} nodes "
                 f"(dim {self.grid.dim}, h = {self.grid.spacing[0]:.4g}, bc = {','.join(self.grid.bc)})"]
        for i, v in enumerate(self.values[:n]):
            lines.append(f"  [{i}] {v:.8g}")
        return "\n".join(lines)

    __str__ = summary

    def __repr__(self) -> str:
        return f"<EigenResult {self.kind} n={len(self.values)} lowest={self.values[0]:.6g}>"


# ---- 1-D difference operators for boxes
def _op_1d(n: int, h: float, bc: str) -> sps.csr_matrix:
    main = np.full(n, 2.0)
    off = -np.ones(n - 1)
    T = sps.diags([off, main, off], [-1, 0, 1], format="lil")
    if bc == "neumann":
        T[0, 0] = 1.0
        T[n - 1, n - 1] = 1.0
    elif bc == "periodic":
        if n < 3:
            raise ValueError("periodic axes need at least 3 points")
        T[0, n - 1] = -1.0
        T[n - 1, 0] = -1.0
    elif bc != "dirichlet":
        raise ValueError(f"unknown boundary condition {bc!r} (use 'dirichlet', 'neumann' or 'periodic')")
    return (T / h ** 2).tocsr()


def _box_problem(bounds, n, bc):
    d = len(bounds)
    bcs = (bc,) * d if isinstance(bc, str) else tuple(bc)
    if len(bcs) != d:
        raise ValueError(f"need one boundary condition per axis ({d}), got {len(bcs)}")
    bcs = tuple(b.lower() for b in bcs)
    lens = np.array([hi - lo for lo, hi in bounds], float)
    if np.isscalar(n):
        ns = [max(int(round(n * L / lens.max())), 3) for L in lens]
    else:
        ns = [int(v) for v in n]
    axes, hs, ops = [], [], []
    for (lo, hi), ni, b in zip(bounds, ns, bcs):
        if b == "dirichlet":
            h = (hi - lo) / (ni + 1)
            ax = lo + h * np.arange(1, ni + 1)
        elif b == "neumann":
            h = (hi - lo) / ni
            ax = lo + h * (np.arange(ni) + 0.5)
        else:
            h = (hi - lo) / ni
            ax = lo + h * np.arange(ni)
        axes.append(ax)
        hs.append(h)
        ops.append(_op_1d(ni, h, b))
    K = None
    for a, op in enumerate(ops):
        pre = sps.identity(int(np.prod(ns[:a])), format="csr")
        post = sps.identity(int(np.prod(ns[a + 1:])), format="csr")
        term = sps.kron(sps.kron(pre, op, format="csr"), post, format="csr")
        K = term if K is None else K + term
    shape = tuple(ns)
    pts = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, d)
    grid = EigenGrid(axes, shape, tuple(hs), np.ones(int(np.prod(shape)), bool), pts, bcs)
    return K.tocsr(), grid


def _sdf_problem(geo: Geometry, n, h):
    """Symmetric ghost-fluid Laplacian on the interior of ``geo`` (Dirichlet on the SDF zero level set)."""
    bounds = geo.bounds
    d = len(bounds)
    ext = max(hi - lo for lo, hi in bounds)
    h = float(h) if h is not None else ext / float(n)
    axes = [lo - h + h * np.arange(int(np.ceil((hi - lo) / h)) + 3) for lo, hi in bounds]
    shape = tuple(len(a) for a in axes)
    X = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, d)
    inside = geo.distance(X) < 0.0
    n_in = int(inside.sum())
    if n_in == 0:
        raise ValueError("the geometry contains no grid nodes; increase n or decrease h")
    idx = -np.ones(len(X), dtype=np.int64)
    idx[inside] = np.arange(n_in)
    strides = np.array([int(np.prod(shape[i + 1:])) for i in range(d)])
    flat = np.flatnonzero(inside)
    rows: List[np.ndarray] = []
    cols: List[np.ndarray] = []
    diag = np.zeros(n_in)
    for a in range(d):
        for s in (-1, 1):
            nb = flat + s * strides[a]
            ok = (nb >= 0) & (nb < len(X))
            nb_in = np.zeros(len(flat), bool)
            nb_in[ok] = inside[nb[ok]]
            diag[nb_in] += 1.0 / h ** 2
            rows.append(idx[flat[nb_in]])
            cols.append(idx[nb[nb_in]])
            cut = ~nb_in
            if cut.any():
                p0 = X[flat[cut]]
                p1 = p0.copy()
                p1[:, a] += s * h
                lo, hi = np.zeros(cut.sum()), np.ones(cut.sum())
                for _ in range(52):                    # bisect the distance to the boundary along this axis
                    mid = 0.5 * (lo + hi)
                    inn = geo.distance(p0 + (p1 - p0) * mid[:, None]) < 0.0
                    lo = np.where(inn, mid, lo)
                    hi = np.where(inn, hi, mid)
                theta = np.maximum(0.5 * (lo + hi), 1e-3)  # clamp: avoids 1/theta blow-up for near-touching nodes
                diag[cut] += 1.0 / (theta * h ** 2)
    R = np.concatenate(rows)
    C = np.concatenate(cols)
    K = sps.coo_matrix((-np.ones(len(R)) / h ** 2, (R, C)), shape=(n_in, n_in)).tocsr() + sps.diags(diag)
    grid = EigenGrid(axes, shape, (h,) * d, inside, X[inside], ("dirichlet",) * d)
    return K.tocsr(), grid


def _evaluate_potential(V: Potential, pts: np.ndarray) -> np.ndarray:
    if V is None:
        return np.zeros(len(pts))
    if callable(V):
        out = np.asarray(V(pts), dtype=float)
        if out.shape != (len(pts),):
            out = np.broadcast_to(out, (len(pts),)).copy()
        return out
    return np.full(len(pts), float(V))


def _lowest(A: sps.spmatrix, k: int, near: Optional[float], shift_hint: float, dense_limit: int = 900):
    """``k`` eigenpairs of a symmetric sparse matrix: lowest, or nearest to ``near``."""
    n = A.shape[0]
    k = min(k, n - 1) if n > 1 else 1
    if n <= dense_limit:
        w, U = sla.eigh(A.toarray())
        if near is None:
            sel = np.arange(k)
        else:
            sel = np.sort(np.argsort(np.abs(w - near))[:k])
        return w[sel], U[:, sel]
    sigma = (shift_hint - 1e-3 * (abs(shift_hint) + 1.0)) if near is None else near
    return eigsh_complete(A.tocsc(), k, sigma=sigma, tol=1e-10)      # does not drop degenerate copies


def _normalise(U: np.ndarray, dv: float) -> np.ndarray:
    U = U / np.sqrt(dv)
    for j in range(U.shape[1]):                          # deterministic sign: largest component positive
        i = np.argmax(np.abs(U[:, j]))
        if U[i, j] < 0:
            U[:, j] = -U[:, j]
    return U


def _build(domain: Domain, n, h, bc):
    if isinstance(domain, Geometry):
        bcs = (bc,) * domain.dim if isinstance(bc, str) else tuple(bc)
        if any(b.lower() != "dirichlet" for b in bcs):
            raise ValueError("arbitrary SDF geometries support Dirichlet walls only; pass box bounds "
                             "[(lo, hi), ...] to use Neumann or periodic boundaries per axis")
        return _sdf_problem(domain, n, h)
    bounds = [tuple(map(float, b)) for b in domain]
    if h is not None:
        bcs = (bc,) * len(bounds) if isinstance(bc, str) else tuple(bc)
        n = [max(int(round((hi - lo) / h)) - (1 if b.lower() == "dirichlet" else 0), 3)
             for (lo, hi), b in zip(bounds, bcs)]
    return _box_problem(bounds, n, bc)


def schrodinger(
    domain: Domain,
    potential: Potential = None,
    *,
    n_states: int = 6,
    n: int = 64,
    h: Optional[float] = None,
    hbar: float = 1.0,
    mass: float = 1.0,
    bc: Union[str, Sequence[str]] = "dirichlet",
    near: Optional[float] = None,
) -> EigenResult:
    """Energy levels and eigenstates of ``-hbar^2/(2m) Laplacian psi + V psi = E psi`` on ``domain``.

    Parameters
    ----------
    domain : a :class:`physresearch.geometry.Geometry` (any SDF shape or CSG combination, 1-3 D, Dirichlet walls)
        or box bounds ``[(lo, hi), ...]`` (per-axis ``bc`` in ``'dirichlet' | 'neumann' | 'periodic'``).
    potential : ``None``, a constant, or ``V(points) -> (n_points,)`` with points of shape ``(n_points, dim)``.
    n : grid points along the longest axis (or ``h`` for the spacing). The error is ``O(h^2)`` for smooth
        potentials and boundaries; halve ``h`` and compare to estimate it, or use
        :func:`physresearch.domains.spectral.schrodinger_dvr` on boxes for spectral accuracy.
    near : if given, return the ``n_states`` levels closest to this energy instead of the lowest ones
        (shift-invert), e.g. to look at the interior of a spectrum.

    Examples
    --------
    >>> from physresearch import ball
    >>> res = schrodinger(ball([0, 0], 1.0), n_states=4, n=80)        # particle in a disk
    >>> res.values                                                    # ~ j_{m,k}^2 / 2
    """
    K, grid = _build(domain, n, h, bc)
    V = _evaluate_potential(potential, grid.points)
    A = (hbar ** 2 / (2.0 * mass)) * K + sps.diags(V)
    w, U = _lowest(A, n_states, near, float(V.min()))
    return EigenResult(w, _normalise(U, grid.cell_volume), grid, "schrodinger",
                       {"hbar": hbar, "mass": mass})


def helmholtz(
    domain: Domain,
    *,
    n_modes: int = 6,
    n: int = 64,
    h: Optional[float] = None,
    bc: Union[str, Sequence[str]] = "dirichlet",
    wave_speed: float = 1.0,
    near: Optional[float] = None,
) -> EigenResult:
    """Modes of the Helmholtz equation ``-Laplacian u = k^2 u`` (vibrating membranes, TM waveguide / cavity modes).

    ``values`` are ``k^2``; :attr:`EigenResult.wavenumbers` gives ``k`` and ``result.params['frequencies']`` the
    angular frequencies ``omega = wave_speed * k``. For a perfectly conducting waveguide the Dirichlet
    problem gives the TM cutoffs and (on box bounds with ``bc='neumann'``) the TE cutoffs.
    """
    K, grid = _build(domain, n, h, bc)
    w, U = _lowest(K, n_modes, near, 0.0)
    res = EigenResult(w, _normalise(U, grid.cell_volume), grid, "helmholtz", {"wave_speed": wave_speed})
    res.params["frequencies"] = wave_speed * res.wavenumbers
    return res


def waveguide_modes(
    domain: Domain,
    index: Callable[[np.ndarray], np.ndarray],
    wavelength: float,
    *,
    n_modes: int = 4,
    n: int = 96,
    h: Optional[float] = None,
    cladding_index: Optional[float] = None,
) -> EigenResult:
    """Guided modes of a dielectric waveguide in the scalar (weak-guidance) approximation.

    Solves ``Laplacian_t psi + k0^2 n(x)^2 psi = beta^2 psi`` on a computational window ``domain`` with
    ``psi = 0`` on its boundary, where ``index(points)`` is the refractive-index profile of the cross-section.
    Returns modes sorted by decreasing effective index ``n_eff = beta / k0``; :attr:`EigenResult.guided` marks
    the modes with ``n_eff`` above the cladding index (the rest are box modes of the finite window).
    """
    K, grid = _build(domain, n, h, "dirichlet")
    k0 = 2.0 * math.pi / wavelength
    nidx = np.asarray(index(grid.points), dtype=float)
    A = K - sps.diags((k0 * nidx) ** 2)
    w, U = _lowest(A, n_modes, None, float(-(k0 * nidx.max()) ** 2))
    beta2 = -w
    n_eff = np.sqrt(np.maximum(beta2, 0.0)) / k0
    clad = float(nidx.min() if cladding_index is None else cladding_index)
    return EigenResult(w, _normalise(U, grid.cell_volume), grid, "waveguide",
                       {"n_eff": n_eff, "beta": n_eff * k0, "k0": k0, "guided": n_eff > clad,
                        "cladding_index": clad})


def well_potential(geometry: Geometry, depth: float, *, outside: bool = True, smooth: float = 0.0
                   ) -> Callable[[np.ndarray], np.ndarray]:
    """Potential that is ``0`` inside ``geometry`` and ``depth`` outside (a finite well / quantum dot).

    ``outside=False`` gives a barrier instead (``depth`` inside, ``0`` outside). ``smooth`` (a length) replaces the
    step by ``(1 + tanh(sdf / smooth)) / 2``, useful for convergence studies.
    """
    def V(x: np.ndarray) -> np.ndarray:
        s = geometry.distance(x)
        step = 0.5 * (1.0 + np.tanh(s / smooth)) if smooth > 0 else (s > 0).astype(float)
        return depth * (step if outside else 1.0 - step)
    return V


# ============================================================================ lattices and Brillouin zones
_SQ3 = math.sqrt(3.0)


@dataclass
class Lattice:
    """A Bravais lattice with its reciprocal lattice and named high-symmetry points.

    ``vectors`` has the primitive vectors as rows; ``reciprocal`` the rows ``b_i`` with ``a_i . b_j = 2 pi delta_ij``.
    ``points`` maps a label to fractional coordinates in the reciprocal basis (``k = sum f_i b_i``).
    """

    vectors: np.ndarray
    name: str = "custom"
    points: Dict[str, Tuple[float, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.vectors = np.atleast_2d(np.asarray(self.vectors, dtype=float))
        if self.vectors.shape[0] != self.vectors.shape[1]:
            raise ValueError("lattice vectors must form a square (dim x dim) matrix")
        self.points = {k: tuple(float(x) for x in v) for k, v in self.points.items()}
        self.points.setdefault("G", (0.0,) * self.dim)

    @property
    def dim(self) -> int:
        return self.vectors.shape[0]

    @property
    def reciprocal(self) -> np.ndarray:
        return 2.0 * np.pi * np.linalg.inv(self.vectors).T

    @property
    def cell_volume(self) -> float:
        return float(abs(np.linalg.det(self.vectors)))

    def k_cartesian(self, fractional: ArrayLike) -> np.ndarray:
        return np.atleast_2d(np.asarray(fractional, float)) @ self.reciprocal

    def point(self, label: str) -> np.ndarray:
        """Cartesian wave vector of a named high-symmetry point."""
        key = {"Γ": "G", "Gamma": "G", "GAMMA": "G"}.get(label, label)
        if key not in self.points:
            raise KeyError(f"unknown point {label!r}; this lattice has {sorted(self.points)}")
        return self.k_cartesian(self.points[key])[0]

    def real_points(self, fractional: ArrayLike) -> np.ndarray:
        return np.atleast_2d(np.asarray(fractional, float)) @ self.vectors


def lattice(kind: str = "square", a: float = 1.0, *, b: Optional[float] = None, c: Optional[float] = None
            ) -> Lattice:
    """Standard lattices: ``'chain'`` (1-D), ``'square'``, ``'rectangular'`` (``b``), ``'hexagonal'`` (triangular,
    60 degrees), ``'cubic'``, ``'fcc'`` and ``'bcc'`` (primitive vectors, cubic constant ``a``)."""
    k = kind.lower()
    if k in ("chain", "1d", "line"):
        return Lattice([[a]], "chain", {"X": (0.5,)})
    if k == "square":
        return Lattice([[a, 0], [0, a]], "square", {"X": (0.5, 0.0), "M": (0.5, 0.5)})
    if k in ("rectangular", "rect"):
        return Lattice([[a, 0], [0, b if b is not None else a]], "rectangular",
                       {"X": (0.5, 0.0), "Y": (0.0, 0.5), "M": (0.5, 0.5)})
    if k in ("hexagonal", "triangular", "hex"):
        return Lattice([[a, 0], [a / 2, a * _SQ3 / 2]], "hexagonal",
                       {"M": (0.5, 0.0), "K": (2 / 3, 1 / 3)})
    if k in ("cubic", "sc"):
        return Lattice(a * np.eye(3), "cubic", {"X": (0, 0.5, 0), "M": (0.5, 0.5, 0), "R": (0.5, 0.5, 0.5)})
    if k == "fcc":
        return Lattice(a / 2 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]), "fcc",
                       {"X": (0.5, 0, 0.5), "L": (0.5, 0.5, 0.5), "W": (0.5, 0.25, 0.75),
                        "K": (3 / 8, 3 / 8, 0.75), "U": (5 / 8, 0.25, 5 / 8)})
    if k == "bcc":
        return Lattice(a / 2 * np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]]), "bcc",
                       {"H": (0.5, -0.5, 0.5), "N": (0.0, 0.0, 0.5), "P": (0.25, 0.25, 0.25)})
    raise ValueError(f"unknown lattice {kind!r}")


@dataclass
class BZPath:
    """A polyline through the Brillouin zone: ``k`` (cartesian, ``(nk, dim)``), cumulative ``distance`` and the
    ``ticks`` / ``labels`` of the vertices."""

    k: np.ndarray
    distance: np.ndarray
    ticks: np.ndarray
    labels: List[str]

    def __len__(self) -> int:
        return len(self.k)


def bz_path(lat: Lattice, path: Union[str, Sequence[Union[str, Sequence[float]]]], n: int = 60) -> BZPath:
    """Sample a path through high-symmetry points, e.g. ``bz_path(lattice('square'), 'G-X-M-G', 80)``.

    ``path`` is a string of labels separated by ``-`` or a list mixing labels and explicit fractional vectors.
    ``n`` is the *total* number of k-points (distributed in proportion to segment length).
    """
    items = re.split(r"[-,>\s]+", path.strip()) if isinstance(path, str) else list(path)
    items = [i for i in items if not (isinstance(i, str) and i == "")]
    pts, labels = [], []
    for it in items:
        if isinstance(it, str):
            pts.append(lat.point(it))
            labels.append("Γ" if it in ("G", "Gamma", "GAMMA", "Γ") else it)
        else:
            pts.append(lat.k_cartesian(it)[0])
            labels.append("(" + ",".join(f"{x:g}" for x in it) + ")")
    if len(pts) < 2:
        raise ValueError("a path needs at least two points")
    lengths = np.array([np.linalg.norm(pts[i + 1] - pts[i]) for i in range(len(pts) - 1)])
    counts = np.maximum(np.round(n * lengths / lengths.sum()).astype(int), 2)
    ks, dist, ticks, offset = [], [], [0.0], 0.0
    for i, (p0, p1, cnt) in enumerate(zip(pts[:-1], pts[1:], counts)):
        t = np.linspace(0.0, 1.0, cnt, endpoint=False)
        ks.append(p0[None, :] + t[:, None] * (p1 - p0)[None, :])
        dist.append(offset + t * lengths[i])
        offset += lengths[i]
        ticks.append(offset)
    ks.append(pts[-1][None, :])
    dist.append(np.array([offset]))
    return BZPath(np.vstack(ks), np.concatenate(dist), np.array(ticks), labels)


def bz_grid(lat: Lattice, n: Union[int, Sequence[int]] = 8, *, shifted: bool = False) -> np.ndarray:
    """Uniform (Monkhorst-Pack) grid over the first Brillouin zone's reciprocal cell, as Cartesian k-points."""
    ns = [int(n)] * lat.dim if np.isscalar(n) else [int(v) for v in n]
    off = 0.5 if shifted else 0.0
    fr = np.stack(np.meshgrid(*[(np.arange(m) + off) / m for m in ns], indexing="ij"), -1).reshape(-1, lat.dim)
    return fr @ lat.reciprocal


# ============================================================================ plane-wave band structure
@dataclass
class BandStructure:
    """Bands ``values[ik, ib]`` of ``-div(a grad u) + V u = lambda b u`` along ``k``.

    ``kind`` is ``'energy'`` (``lambda`` is an energy) or ``'wave'`` (``lambda = omega^2``); ``frequencies`` are
    only meaningful for ``'wave'``.
    """

    k: np.ndarray
    values: np.ndarray
    lattice: Lattice
    kind: str = "energy"
    path: Optional[BZPath] = None
    info: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_bands(self) -> int:
        return self.values.shape[1]

    @property
    def frequencies(self) -> np.ndarray:
        """``omega = sqrt(lambda)`` for wave problems (``lambda`` clipped at 0)."""
        return np.sqrt(np.maximum(self.values, 0.0))

    def normalized_frequencies(self, speed: float = 1.0) -> np.ndarray:
        """``omega a / (2 pi c)`` with ``a`` the lattice constant (``|a_1|``) — the usual photonic-crystal axis."""
        a = float(np.linalg.norm(self.lattice.vectors[0]))
        return self.frequencies * a / (2.0 * np.pi * speed)

    def _axis(self) -> np.ndarray:
        return self.frequencies if self.kind == "wave" else self.values

    def gaps(self, *, min_ratio: float = 1e-6, normalized: bool = True) -> List[Dict[str, float]]:
        """Complete gaps between consecutive bands over the sampled k-points.

        For ``'wave'`` problems the gap is in frequency and ``ratio = 2 (upper - lower) / (upper + lower)`` is the
        gap-to-midgap ratio; for ``'energy'`` problems it is in energy. The gap is only complete over the k-points
        sampled; use a dense :func:`bz_grid` for a rigorous full-zone statement.
        """
        v = self._axis()
        if self.kind == "wave" and normalized:
            v = self.normalized_frequencies()
        out = []
        for b in range(v.shape[1] - 1):
            lo, hi = v[:, b].max(), v[:, b + 1].min()
            if hi > lo:
                mid = 0.5 * (hi + lo)
                ratio = (hi - lo) / mid if mid > 0 else np.inf
                if ratio >= min_ratio:
                    out.append({"band": b, "lower": float(lo), "upper": float(hi), "width": float(hi - lo),
                                "midgap": float(mid), "ratio": float(ratio)})
        return out

    def plot(self, ax=None, normalized: bool = True, **kw):  # pragma: no cover - needs a display
        import matplotlib.pyplot as plt
        ax = ax or plt.subplots()[1]
        x = self.path.distance if self.path is not None else np.arange(len(self.k))
        y = (self.normalized_frequencies() if (self.kind == "wave" and normalized) else self._axis())
        ax.plot(x, y, color=kw.pop("color", "C0"), **kw)
        if self.path is not None:
            ax.set_xticks(self.path.ticks)
            ax.set_xticklabels(self.path.labels)
            for t in self.path.ticks:
                ax.axvline(t, color="0.8", lw=0.6)
        ax.set_xlim(x[0], x[-1])
        ax.set_ylabel(r"$\omega a / 2\pi c$" if self.kind == "wave" and normalized else
                      (r"$\omega$" if self.kind == "wave" else "E"))
        return ax


def _cell_samples(lat: Lattice, f, M: int) -> np.ndarray:
    """Sample a scalar field on an ``M^dim`` grid of the unit cell. ``f`` is a constant, an array already of shape
    ``(M,)*dim`` or a callable of cartesian points."""
    d = lat.dim
    if f is None:
        return None
    if np.isscalar(f):
        return np.full((M,) * d, float(f))
    if callable(f):
        fr = np.stack(np.meshgrid(*[np.arange(M) / M] * d, indexing="ij"), -1).reshape(-1, d)
        return np.asarray(f(fr @ lat.vectors), dtype=float).reshape((M,) * d)
    arr = np.asarray(f, dtype=float)
    if arr.shape != (M,) * d:
        raise ValueError(f"array coefficients must have shape {(M,) * d} for N={(M - 2) // 4}; pass a callable instead")
    return arr


def _g_indices(N: int, d: int) -> np.ndarray:
    r = np.arange(-N, N + 1)
    return np.stack(np.meshgrid(*[r] * d, indexing="ij"), -1).reshape(-1, d)


def _conv_matrix(samples: np.ndarray, ns: np.ndarray, M: int) -> np.ndarray:
    """Toeplitz-like matrix ``F[i, j] = c(n_i - n_j)`` from the Fourier coefficients of ``samples``."""
    c = np.fft.fftn(samples) / samples.size
    diff = (ns[:, None, :] - ns[None, :, :]) % M
    return c[tuple(diff[..., ax] for ax in range(ns.shape[1]))]


def bloch_bands(
    lat: Lattice,
    kpoints: Union[BZPath, np.ndarray],
    *,
    a: Union[float, Callable, np.ndarray] = 1.0,
    b: Union[float, Callable, np.ndarray] = 1.0,
    V: Union[None, float, Callable, np.ndarray] = None,
    n_bands: int = 6,
    N: int = 7,
    kind: str = "energy",
) -> BandStructure:
    """Plane-wave expansion of ``-div(a(r) grad u) + V(r) u = lambda b(r) u`` with Bloch boundary conditions.

    ``a``, ``b`` and ``V`` are lattice-periodic: constants or callables of Cartesian points
    ``f(points) -> (n_points,)``. ``N`` is the plane-wave cutoff per axis, giving ``(2N+1)^dim`` plane waves
    (cost ``O((2N+1)^(3 dim))`` per k-point). ``b`` must be positive. Smooth coefficients converge
    exponentially in ``N``; discontinuous ones (photonic rods) converge algebraically, so check by
    raising ``N``.

    The named special cases are :func:`schrodinger_bands` (``a = hbar^2/2m, b = 1``), :func:`photonic_bands`
    and :func:`phononic_bands`.
    """
    d = lat.dim
    M = 4 * N + 2
    ns = _g_indices(N, d)
    G = ns @ lat.reciprocal
    nG = len(ns)
    fa = _cell_samples(lat, a, M)
    fb = _cell_samples(lat, b, M)
    fV = _cell_samples(lat, V, M)
    Fa = _conv_matrix(fa, ns, M)
    Fb = _conv_matrix(fb, ns, M)
    FV = _conv_matrix(fV, ns, M) if fV is not None else 0.0
    constant_a = np.isscalar(a)
    ks = kpoints.k if isinstance(kpoints, BZPath) else np.atleast_2d(np.asarray(kpoints, float))
    if ks.shape[1] != d:
        raise ValueError(f"k-points must have {d} components")
    nb = min(n_bands, nG)
    vals = np.zeros((len(ks), nb))
    for i, k in enumerate(ks):
        kg = k[None, :] + G
        dot = kg @ kg.T
        A = dot * (float(a) * np.eye(nG) if constant_a else Fa) + FV
        A = 0.5 * (A + A.conj().T)
        B = 0.5 * (Fb + Fb.conj().T)
        vals[i] = sla.eigh(A, B, subset_by_index=[0, nb - 1], eigvals_only=True)
    return BandStructure(ks, vals, lat, kind, kpoints if isinstance(kpoints, BZPath) else None,
                         {"N": N, "plane_waves": nG})


def schrodinger_bands(lat: Lattice, V: Union[float, Callable, np.ndarray], kpoints, *, hbar: float = 1.0,
                      mass: float = 1.0, n_bands: int = 6, N: int = 7) -> BandStructure:
    """Electron bands of a periodic potential: ``(-hbar^2/2m Laplacian + V) psi = E psi``."""
    return bloch_bands(lat, kpoints, a=hbar ** 2 / (2 * mass), b=1.0, V=V, n_bands=n_bands, N=N, kind="energy")


def photonic_bands(lat: Lattice, eps: Union[float, Callable, np.ndarray], kpoints, *, polarization: str = "TM",
                   n_bands: int = 6, N: int = 7) -> BandStructure:
    """Photonic-crystal bands in units where ``c = 1`` (``lambda = omega^2``).

    1-D: normal incidence (``polarization`` ignored). 2-D: ``'TM'`` (``E_z``: ``-Laplacian E = omega^2 eps E``) or
    ``'TE'`` (``H_z``: ``-div(eps^{-1} grad H) = omega^2 H``, using the inverse rule for fast convergence).
    ``eps`` is the (periodic) relative permittivity, a callable of Cartesian points. Full-vector 3-D crystals are
    not implemented.
    """
    pol = polarization.upper()
    if lat.dim == 3:
        raise NotImplementedError("3-D photonic crystals need the full vector Maxwell operator; only 1-D and 2-D "
                                  "(scalar TE/TM) are implemented")
    if lat.dim == 1 or pol == "TE":
        inv = (lambda x: 1.0 / np.asarray(eps(x), float)) if callable(eps) else (
            (1.0 / float(eps)) if np.isscalar(eps) else 1.0 / np.asarray(eps, float))
        return bloch_bands(lat, kpoints, a=inv, b=1.0, n_bands=n_bands, N=N, kind="wave")
    if pol != "TM":
        raise ValueError("polarization must be 'TE' or 'TM'")
    return bloch_bands(lat, kpoints, a=1.0, b=eps, n_bands=n_bands, N=N, kind="wave")


def phononic_bands(lat: Lattice, density: Union[float, Callable, np.ndarray],
                   modulus: Union[float, Callable, np.ndarray], kpoints, *, n_bands: int = 6, N: int = 7
                   ) -> BandStructure:
    """Phononic-crystal bands ``-div(mu grad u) = omega^2 rho u`` (out-of-plane shear waves in 2-D, longitudinal
    waves in 1-D). ``modulus`` is the shear (1-D: Young's) modulus ``mu(r)``; ``density`` is ``rho(r)``."""
    if lat.dim == 3:
        raise NotImplementedError("3-D elastic waves are vector-valued; only the scalar 1-D/2-D problem is implemented")
    return bloch_bands(lat, kpoints, a=modulus, b=density, n_bands=n_bands, N=N, kind="wave")


# ============================================================================ Floquet theory
@dataclass
class FloquetResult:
    """Monodromy matrix and Floquet multipliers ``mu`` (``mu = exp(lambda T)``, ``lambda`` the exponents)."""

    monodromy: np.ndarray
    multipliers: np.ndarray
    exponents: np.ndarray
    period: float
    stable: bool
    trivial_index: Optional[int] = None

    def summary(self) -> str:
        m = ", ".join(f"{x:.6g}" for x in self.multipliers)
        return f"Floquet multipliers [{m}]  ->  {'stable' if self.stable else 'unstable'}"

    __str__ = summary


def floquet_multipliers(
    rhs: Optional[Callable[[float, np.ndarray], np.ndarray]] = None,
    period: float = 1.0,
    y0: Optional[ArrayLike] = None,
    *,
    A: Optional[Callable[[float], np.ndarray]] = None,
    jac: Optional[Callable[[float, np.ndarray], np.ndarray]] = None,
    dim: Optional[int] = None,
    t0: float = 0.0,
    rtol: float = 1e-10,
    atol: float = 1e-12,
    tol: float = 1e-4,
) -> FloquetResult:
    """Floquet multipliers of a periodic orbit or of a linear periodic system ``y' = A(t) y``.

    Pass either ``A(t)`` (linear: Mathieu / Hill equations, parametric resonance) or ``rhs(t, y)`` with the orbit's
    initial point ``y0`` (nonlinear: the variational equation is integrated along the orbit, with the Jacobian
    from ``jac(t, y)`` or central differences). The system is *stable* when every multiplier has modulus
    ``<= 1 + tol`` (``tol`` absorbs the ``sqrt(eps)`` sensitivity of a double multiplier on a stability boundary); for autonomous orbits one multiplier is exactly 1 and is reported as ``trivial_index``.
    """
    from scipy.integrate import solve_ivp
    if A is not None:
        n = np.asarray(A(t0)).shape[0]

        def f(t, z):
            return (np.asarray(A(t)) @ z.reshape(n, n)).ravel()
        z0 = np.eye(n).ravel()
        trivial = False
    else:
        if rhs is None or y0 is None:
            raise ValueError("give A(t), or rhs(t, y) together with y0")
        y0 = np.asarray(y0, dtype=float)
        n = y0.size

        def J(t, y):
            if jac is not None:
                return np.asarray(jac(t, y), dtype=float)
            out = np.empty((n, n))
            for j in range(n):
                e = np.zeros(n)
                e[j] = 1e-6 * max(1.0, abs(y[j]))
                out[:, j] = (np.asarray(rhs(t, y + e)) - np.asarray(rhs(t, y - e))) / (2 * e[j])
            return out

        def f(t, z):
            y, Phi = z[:n], z[n:].reshape(n, n)
            return np.concatenate([np.asarray(rhs(t, y), dtype=float), (J(t, y) @ Phi).ravel()])
        z0 = np.concatenate([y0, np.eye(n).ravel()])
        trivial = True
    sol = solve_ivp(f, (t0, t0 + period), z0, method="DOP853", rtol=rtol, atol=atol)
    if not sol.success:
        raise RuntimeError(f"monodromy integration failed: {sol.message}")
    last = sol.y[:, -1]
    Phi = (last[n:] if trivial else last).reshape(n, n)
    mu = np.linalg.eigvals(Phi)
    mu = mu[np.argsort(-np.abs(mu), kind="stable")]
    exps = np.log(mu.astype(complex)) / period
    triv = int(np.argmin(np.abs(mu - 1.0))) if trivial else None
    return FloquetResult(Phi, mu, exps, period, bool(np.all(np.abs(mu) <= 1.0 + tol)), triv)


# ============================================================================ linear stability and dispersion
@dataclass
class StabilityResult:
    """Linearisation of ``dx/dt = f(x)`` at a fixed point."""

    point: np.ndarray
    jacobian: np.ndarray
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    classification: str
    stable: bool
    n_unstable: int

    @property
    def max_growth(self) -> float:
        """Largest real part of the spectrum (``> 0`` means exponentially unstable)."""
        return float(self.eigenvalues.real.max())

    def summary(self) -> str:
        ev = ", ".join(f"{z.real:+.5g}{z.imag:+.5g}j" if abs(z.imag) > 1e-12 else f"{z.real:+.5g}"
                       for z in self.eigenvalues)
        return f"{self.classification}; eigenvalues [{ev}]"

    __str__ = summary


def _classify(ev: np.ndarray, tol: float) -> Tuple[str, bool, int]:
    re, im = ev.real, ev.imag
    n_unst = int((re > tol).sum())
    n_cent = int((np.abs(re) <= tol).sum())
    n_stab = int((re < -tol).sum())
    if len(ev) == 2:
        if n_unst == 1 and n_stab == 1:
            return "saddle", False, 1
        osc = bool(np.any(np.abs(im) > tol))
        if n_cent == 2 and osc:
            return "center (linearly marginal)", True, 0
        if n_stab == 2:
            return ("stable focus (spiral sink)" if osc else "stable node"), True, 0
        if n_unst == 2:
            return ("unstable focus (spiral source)" if osc else "unstable node"), False, 2
    if n_unst:
        return f"unstable ({n_unst} growing direction{'s' if n_unst > 1 else ''})", False, n_unst
    if n_cent:
        return f"marginal ({n_cent} neutral direction{'s' if n_cent > 1 else ''}; linearisation inconclusive)", True, 0
    return "asymptotically stable", True, 0


def linear_stability(f: Callable[[np.ndarray], np.ndarray], x0: ArrayLike, *, jac: Optional[Callable] = None,
                     tol: float = 1e-9, check_fixed_point: bool = True) -> StabilityResult:
    """Linear stability of the fixed point ``x0`` of ``dx/dt = f(x)``.

    The Jacobian is ``jac(x)`` if given, otherwise a Richardson-extrapolated central difference. Raises if ``x0`` is not
    a fixed point (``|f(x0)| > 1e-6 (1 + |x0|)``) unless ``check_fixed_point=False``. A negative eigenvalue
    spectrum means asymptotic stability; eigenvalues on the imaginary axis are reported as *marginal*
    because the linearisation cannot decide.
    """
    x0 = np.atleast_1d(np.asarray(x0, dtype=float))
    n = x0.size
    fx = np.atleast_1d(np.asarray(f(x0), dtype=float))
    if check_fixed_point and np.linalg.norm(fx) > 1e-6 * (1.0 + np.linalg.norm(x0)):
        raise ValueError(f"x0 is not a fixed point: |f(x0)| = {np.linalg.norm(fx):.3g}")
    if jac is not None:
        J = np.atleast_2d(np.asarray(jac(x0), dtype=float))
    else:
        J = np.empty((n, n))
        for j in range(n):
            h = 1e-3 * max(1.0, abs(x0[j]))
            e = np.zeros(n)
            e[j] = h
            d1 = (np.asarray(f(x0 + e)) - np.asarray(f(x0 - e))) / (2 * h)
            d2 = (np.asarray(f(x0 + e / 2)) - np.asarray(f(x0 - e / 2))) / h
            J[:, j] = (4 * d2 - d1) / 3.0
    w, V = np.linalg.eig(J)
    order = np.argsort(-w.real, kind="stable")
    w, V = w[order], V[:, order]
    label, stable, nun = _classify(w, tol * max(1.0, np.abs(w).max()))
    return StabilityResult(x0, J, w, V, label, stable, nun)


@dataclass
class DispersionRelation:
    """Symbolic dispersion relation(s) ``omega(k)`` of a linearised PDE system (convention ``exp(i(k.x - omega t))``).

    A branch with ``Im omega > 0`` grows in time. :attr:`omega` lists the branches (solutions of
    ``det M(omega, k) = 0``), :attr:`matrix` is ``M`` and :attr:`determinant` its determinant.
    """

    omega: List[Any]
    matrix: Any
    determinant: Any
    k: List[Any]
    w: Any
    parameters: List[Any]
    fields: Tuple[str, ...]
    _cache: Dict[str, Any] = field(default_factory=dict, repr=False)

    def _fn(self, key: str, exprs: List[Any]):
        import sympy as sp
        if key not in self._cache:
            self._cache[key] = sp.lambdify(self.k + self.parameters, exprs, modules="numpy")
        return self._cache[key]

    def _args(self, ks, params):
        import sympy as sp
        ks = (ks,) if (len(self.k) == 1 and not isinstance(ks, (tuple, list)) or np.isscalar(ks)) else ks
        ks = [np.atleast_1d(np.asarray(v, dtype=complex)) for v in (ks if isinstance(ks, (tuple, list)) else (ks,))]
        vals = []
        for p in self.parameters:
            if p.name not in params:
                raise KeyError(f"parameter {p.name!r} needs a value: evaluate(k, {p.name}=...)")
            vals.append(params[p.name])
        return ks, vals

    def evaluate(self, k: Any, **params: float) -> np.ndarray:
        """Numeric ``omega`` for wavenumber(s) ``k`` (a tuple for several space dimensions); shape ``(nk, nbranch)``."""
        ks, vals = self._args(k, params)
        out = self._fn("omega", list(self.omega))(*ks, *vals)
        shape = np.broadcast(*ks).shape
        return np.stack([np.broadcast_to(np.asarray(o, dtype=complex), shape) for o in out], axis=-1)

    def growth_rate(self, k: Any, **params: float) -> np.ndarray:
        """``max_branch Im omega`` at each ``k`` (positive = linearly unstable)."""
        return self.evaluate(k, **params).imag.max(axis=-1)

    def is_stable(self, k: Any, tol: float = 1e-10, **params: float) -> bool:
        return bool(np.all(self.growth_rate(k, **params) <= tol))

    def unstable_range(self, k_values: ArrayLike, tol: float = 1e-10, **params: float) -> Optional[Tuple[float, float]]:
        """``(k_min, k_max)`` of the sampled wavenumbers with positive growth, or ``None``."""
        kv = np.asarray(k_values, dtype=float)
        g = self.growth_rate(kv, **params)
        bad = kv[g > tol]
        return (float(bad.min()), float(bad.max())) if bad.size else None

    def phase_velocity(self, k: Any, **params: float) -> np.ndarray:
        """``Re omega / |k|`` per branch."""
        ks, _ = self._args(k, params)
        kk = np.sqrt(sum(np.abs(v) ** 2 for v in ks))
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.evaluate(k, **params).real / kk[..., None]

    def group_velocity(self, k: Any, **params: float) -> np.ndarray:
        """``d Re omega / dk`` per branch (1-D: shape ``(nk, nbranch)``; several dims: ``(ndim, nk, nbranch)``)."""
        import sympy as sp
        ks, vals = self._args(k, params)
        comps = []
        for ki in range(len(self.k)):
            exprs = [sp.diff(o, self.k[ki]) for o in self.omega]
            out = self._fn(f"vg{ki}", exprs)(*ks, *vals)
            shape = np.broadcast(*ks).shape
            comps.append(np.stack([np.broadcast_to(np.asarray(o, dtype=complex), shape) for o in out], axis=-1).real)
        return comps[0] if len(comps) == 1 else np.stack(comps)

    def latex(self) -> str:
        import sympy as sp
        return "\n".join(sp.latex(sp.Eq(self.w, o)) for o in self.omega)

    def __str__(self) -> str:
        import sympy as sp
        return "\n".join(f"omega_{i} = {sp.sstr(o)}" for i, o in enumerate(self.omega))


def _shorthand(text: str, fields: Sequence[str], coords: Sequence[str]) -> str:
    """``u_xxt`` -> ``diff(u, x, x, t)`` for single-letter coordinates."""
    if not all(len(c) == 1 for c in coords):
        return text
    cs = "".join(re.escape(c) for c in coords)
    for f in fields:
        text = re.sub(rf"\b{re.escape(f)}_([{cs}]+)\b",
                      lambda m, f=f: "diff(" + f + "," + ",".join(m.group(1)) + ")", text)
    return text


def dispersion_relation(
    equations: Union[str, Sequence[Any], Any],
    fields: Union[str, Sequence[str]] = ("u",),
    *,
    coords: Sequence[str] = ("x", "t"),
    time: str = "t",
    base: Optional[Dict[str, Any]] = None,
    solve: bool = True,
) -> DispersionRelation:
    """Derive ``omega(k)`` for a PDE system by substituting a plane wave about a uniform base state.

    Each field ``f`` is replaced by ``f0 + eps * a_f * exp(i (k.x - omega t))`` and the system is linearised in ``eps``;
    ``det M(omega, k) = 0`` is then solved for ``omega``. Equations are strings (residual form ``'lhs = rhs'`` or
    ``'expr'`` meaning ``expr = 0``, with ``diff(u, x, 2)``, ``Derivative`` or the shorthand ``u_xx``/``u_t``)
    or SymPy expressions. Unknown names become symbolic parameters, so the result is general.

    >>> dr = dispersion_relation('u_tt = c**2 * u_xx')
    >>> dr.omega                      # [-c*k, c*k]
    >>> dr = dispersion_relation(['rho_t + rho0*v_x', 'v_t + c**2/rho0*rho_x'], ['rho', 'v'],
    ...                          base={})                  # acoustic waves
    >>> dispersion_relation('u_t + u*u_x = nu*u_xx', base={'u': 'U0'})   # linearised Burgers about U0
    """
    import sympy as sp
    from sympy.core.function import AppliedUndef
    from sympy.parsing.sympy_parser import parse_expr, standard_transformations, convert_xor

    fields = (fields,) if isinstance(fields, str) else tuple(fields)
    coords = tuple(coords)
    if time not in coords:
        raise ValueError(f"time coordinate {time!r} must be one of coords {coords}")
    space = [c for c in coords if c != time]
    csym = {c: sp.Symbol(c, real=True) for c in coords}
    ffun = {f: sp.Function(f)(*[csym[c] for c in coords]) for f in fields}
    local: Dict[str, Any] = dict(csym)
    local.update(ffun)
    items = [equations] if isinstance(equations, (str, sp.Basic)) else list(equations)
    exprs = []
    for e in items:
        if isinstance(e, str):
            text = _shorthand(e, fields, coords)
            if "=" in text and "==" not in text:
                lhs, rhs = text.split("=", 1)
                ex = parse_expr(lhs, local_dict=dict(local), transformations=standard_transformations + (convert_xor,)) \
                    - parse_expr(rhs, local_dict=dict(local), transformations=standard_transformations + (convert_xor,))
            else:
                ex = parse_expr(text, local_dict=dict(local), transformations=standard_transformations + (convert_xor,))
        else:
            ex = e.lhs - e.rhs if isinstance(e, sp.Equality) else e
            ex = ex.xreplace({s: csym[s.name] for s in ex.free_symbols if s.name in csym})
            ex = ex.replace(lambda z: isinstance(z, AppliedUndef) and z.func.__name__ in fields,
                            lambda z: sp.Function(z.func.__name__)(*[csym[c] for c in coords]))
        exprs.append(ex)
    if len(exprs) != len(fields):
        raise ValueError(f"{len(exprs)} equations for {len(fields)} fields: the dispersion matrix must be square")
    eps, w = sp.Symbol("epsilon"), sp.Symbol("omega")
    ksyms = [sp.Symbol("k" if len(space) == 1 else f"k_{c}", real=True) for c in space]
    amps = {f: sp.Symbol(f"a_{f}") for f in fields}
    theta = sum(ksyms[i] * csym[c] for i, c in enumerate(space)) - w * csym[time]
    phase = sp.exp(sp.I * theta)
    base = base or {}
    ans = {}
    for f in fields:
        b = base.get(f, 0)
        b = sp.sympify(b, locals={}) if isinstance(b, str) else sp.sympify(b)
        ans[f] = b + eps * amps[f] * phase
    rows = []
    for ex in exprs:
        sub = ex
        for f in fields:
            sub = sub.subs(ffun[f], ans[f])
        sub = sub.doit()
        lin = sp.diff(sub, eps).subs(eps, 0)
        lin = sp.simplify(lin / phase)
        lin = sp.expand(lin)
        if any(lin.has(csym[c]) for c in coords):
            raise ValueError("coefficients depend on the coordinates after linearisation: the base state must be "
                             "uniform and the equations translation-invariant")
        rows.append(lin)
    Mx = sp.Matrix([[sp.diff(r, amps[f]) for f in fields] for r in rows])
    if any(sp.diff(Mx[i, j], amps[f]) != 0 for i in range(len(rows)) for j in range(len(fields)) for f in fields):
        raise ValueError("system did not linearise (amplitude dependence remains)")
    det = sp.factor(sp.simplify(Mx.det()))
    sols = sp.solve(det, w) if solve else []
    sols = [sp.simplify(s) for s in sols]
    skip = set(ksyms) | {w}
    params = sorted([s for s in det.free_symbols if s not in skip], key=lambda s: s.name)
    return DispersionRelation(sols, Mx, det, ksyms, w, params, fields)


def dispersion_numeric(symbol: Callable[[np.ndarray], np.ndarray], k: ArrayLike, *, form: str = "growth"
                       ) -> np.ndarray:
    """Dispersion of a linear constant-coefficient system from its numeric Fourier symbol.

    ``symbol(k)`` returns the matrix ``L(k)`` such that ``u_t = L(k) u`` for ``u ~ exp(i k x)`` (``form='growth'``,
    default) — or the matrix whose eigenvalues are ``omega`` directly (``form='omega'``). Returns ``omega`` with shape
    ``(nk, n)`` sorted by decreasing imaginary part (``Im omega > 0`` grows).
    """
    ks = np.atleast_1d(np.asarray(k, dtype=float))
    out = []
    for kk in ks:
        ev = np.linalg.eigvals(np.atleast_2d(np.asarray(symbol(kk), dtype=complex)))
        w = 1j * ev if form == "growth" else ev
        out.append(w[np.argsort(-w.imag, kind="stable")])
    return np.array(out)


# ---- Orr-Sommerfeld
_BASE_FLOWS = {
    "poiseuille": (lambda y: 1.0 - y ** 2, lambda y: -2.0 * np.ones_like(y)),
    "couette": (lambda y: y, lambda y: np.zeros_like(y)),
}


def orr_sommerfeld(alpha: float, Re: float, base_flow: Union[str, Tuple[Callable, Callable]] = "poiseuille", *,
                   N: int = 96, n_eigs: Optional[int] = 12, cmax: float = 10.0) -> SpectralEigenResult:
    """Temporal spectrum of the Orr-Sommerfeld equation for a parallel flow ``U(y)`` on ``y in [-1, 1]``.

    ``(U - c)(v'' - alpha^2 v) - U'' v = (v'''' - 2 alpha^2 v'' + alpha^4 v) / (i alpha Re)`` with ``v = v' = 0`` at the walls.
    ``values`` are the complex phase speeds ``c`` sorted by decreasing ``Im c`` (the first is the most unstable);
    the growth rate is ``alpha * Im c``. ``base_flow`` is ``'poiseuille'`` (plane Poiseuille ``1 - y^2``), ``'couette'`` or a
    pair of callables ``(U, U'')``. Spurious high-order collocation eigenvalues with ``|c| > cmax`` are discarded.
    Benchmark: ``alpha = 1, Re = 10000`` gives ``c = 0.23752649 + 0.00373967 i`` (Orszag 1971).
    """
    U_fn, Upp_fn = _BASE_FLOWS[base_flow.lower()] if isinstance(base_flow, str) else base_flow
    D, y = cheb(N)
    D2 = D @ D
    D4 = D2 @ D2
    I = np.eye(N + 1)
    Lap = D2 - alpha ** 2 * I
    U, Upp = U_fn(y), Upp_fn(y)
    A = (D4 - 2 * alpha ** 2 * D2 + alpha ** 4 * I) / (1j * alpha * Re) - (np.diag(U) @ Lap - np.diag(Upp))
    B = -Lap
    C = np.zeros((4, N + 1))
    C[0, 0] = 1.0
    C[1, N] = 1.0
    C[2] = D[0]
    C[3] = D[N]
    res = collocation_eig(A, B, C, sort_by="imag", x=y, bounds=(-1.0, 1.0))
    keep = np.abs(res.values) <= cmax
    res.values, res.vectors = res.values[keep], res.vectors[:, keep]
    if n_eigs is not None:
        res.values, res.vectors = res.values[:n_eigs], res.vectors[:, :n_eigs]
    res.info.update(alpha=alpha, Re=Re, base_flow=base_flow if isinstance(base_flow, str) else "custom")
    return res


def critical_reynolds(base_flow: Union[str, Tuple[Callable, Callable]] = "poiseuille", *,
                      alpha_bracket: Tuple[float, float] = (0.9, 1.05), Re_bracket: Tuple[float, float] = (2000.0, 1.0e4),
                      N: int = 80) -> Dict[str, float]:
    """Critical Reynolds number of linear instability: the minimum over ``alpha`` of the neutral curve
    ``Im c_max(alpha, Re) = 0``, located on the lower branch (the neutral Reynolds number is bracketed in
    ``Re_bracket`` and ``alpha`` searched in ``alpha_bracket``; widen them for other base flows). Plane Poiseuille
    flow: ``Re_c = 5772.22`` at ``alpha_c = 1.02056``."""
    from scipy.optimize import brentq, minimize_scalar

    def top(alpha, Re):
        return orr_sommerfeld(alpha, Re, base_flow, N=N, n_eigs=1).values[0]

    def neutral(alpha):
        return brentq(lambda Re: top(alpha, Re).imag, *Re_bracket, xtol=1e-3)

    r = minimize_scalar(neutral, bounds=alpha_bracket, method="bounded", options={"xatol": 1e-5})
    return {"Re_c": float(r.fun), "alpha_c": float(r.x), "c_c": complex(top(r.x, r.fun))}


# ============================================================================ scattering and resonances
@dataclass
class SMatrix:
    """1-D scattering data at one energy (flux-normalised amplitudes)."""

    energy: float
    r: complex            # reflection for a wave incident from the left
    t: complex            # transmission left -> right
    r_prime: complex      # reflection for a wave incident from the right
    t_prime: complex      # transmission right -> left
    k_left: float
    k_right: float

    @property
    def S(self) -> np.ndarray:
        return np.array([[self.r, self.t_prime], [self.t, self.r_prime]])

    @property
    def T(self) -> float:
        return float(abs(self.t) ** 2)

    @property
    def R(self) -> float:
        return float(abs(self.r) ** 2)

    @property
    def unitarity_error(self) -> float:
        return float(np.abs(self.S.conj().T @ self.S - np.eye(2)).max())


def smatrix_1d(V: Callable[[float], float], E: float, x_range: Tuple[float, float], *, hbar: float = 1.0,
               mass: float = 1.0, V_left: float = 0.0, V_right: float = 0.0, rtol: float = 1e-11,
               atol: float = 1e-13) -> SMatrix:
    """Scattering matrix of ``-hbar^2/(2m) psi'' + V psi = E psi`` for a potential that is constant
    (``V_left`` / ``V_right``) outside ``x_range = (a, b)``. Amplitudes are flux-normalised, so ``S`` is unitary and
    ``T = |t|^2``, ``R = |r|^2`` with ``T + R = 1``. ``V`` takes a float.
    """
    from scipy.integrate import solve_ivp
    a, b = map(float, x_range)
    kL2 = 2 * mass * (E - V_left) / hbar ** 2
    kR2 = 2 * mass * (E - V_right) / hbar ** 2
    if kL2 <= 0 or kR2 <= 0:
        raise ValueError("E must exceed both asymptotic potentials (open channels only)")
    kL, kR = math.sqrt(kL2), math.sqrt(kR2)
    q = 2 * mass / hbar ** 2

    def rhs(x, y):
        return [y[1], q * (float(V(x)) - E) * y[0]]

    # incident from the left: transmitted wave exp(i kR x) at b, integrate back to a
    s1 = solve_ivp(rhs, (b, a), np.array([np.exp(1j * kR * b), 1j * kR * np.exp(1j * kR * b)], dtype=complex),
                   method="DOP853", rtol=rtol, atol=atol)
    psi, dpsi = s1.y[0, -1], s1.y[1, -1]
    inc = 0.5 * (psi + dpsi / (1j * kL)) * np.exp(-1j * kL * a)
    ref = 0.5 * (psi - dpsi / (1j * kL)) * np.exp(1j * kL * a)
    t = (1.0 / inc) * math.sqrt(kR / kL)
    r = ref / inc
    # incident from the right: transmitted exp(-i kL x) at a, integrate forward to b
    s2 = solve_ivp(rhs, (a, b), np.array([np.exp(-1j * kL * a), -1j * kL * np.exp(-1j * kL * a)], dtype=complex),
                   method="DOP853", rtol=rtol, atol=atol)
    psi, dpsi = s2.y[0, -1], s2.y[1, -1]
    out = 0.5 * (psi + dpsi / (1j * kR)) * np.exp(-1j * kR * b)           # coefficient of exp(+i kR x)
    inc2 = 0.5 * (psi - dpsi / (1j * kR)) * np.exp(1j * kR * b)           # coefficient of exp(-i kR x)
    tp = (1.0 / inc2) * math.sqrt(kL / kR)
    rp = out / inc2
    return SMatrix(float(E), complex(r), complex(t), complex(rp), complex(tp), kL, kR)


def transmission_spectrum(V: Callable[[float], float], energies: ArrayLike, x_range: Tuple[float, float],
                          **kw: Any) -> Tuple[np.ndarray, np.ndarray]:
    """``(T(E), R(E))`` over an array of energies (see :func:`smatrix_1d`). Resonances show as peaks of ``T``."""
    es = np.atleast_1d(np.asarray(energies, dtype=float))
    T, R = np.empty(len(es)), np.empty(len(es))
    for i, e in enumerate(es):
        s = smatrix_1d(V, float(e), x_range, **kw)
        T[i], R[i] = s.T, s.R
    return T, R


@dataclass
class ResonanceResult:
    """Complex eigenvalues of the complex-scaled operator.

    ``energies`` are all computed eigenvalues nearest ``near``; :attr:`resonances` filters out the rotated
    continuum (which moves with the scaling angle) and the real bound states.
    """

    energies: np.ndarray
    theta: float
    mode: str
    vectors: np.ndarray
    x: np.ndarray

    @property
    def resonances(self) -> np.ndarray:
        """Eigenvalues clear of the rotated continuum (``arg E > -2 theta + 0.05``) and off the real axis."""
        e = self.energies
        ok = (np.angle(e) > -2 * self.theta + 0.05) & (e.imag < -1e-8)
        return e[ok]

    @property
    def bound_states(self) -> np.ndarray:
        e = self.energies
        return np.sort(e[np.abs(e.imag) <= 1e-8].real)

    @property
    def omega(self) -> np.ndarray:
        """``sqrt(E)`` (principal branch): the quasi-normal frequencies for the ``'wave'`` mode."""
        return np.sqrt(self.resonances.astype(complex))

    @property
    def widths(self) -> np.ndarray:
        """``Gamma = -2 Im E`` of each resonance."""
        return -2.0 * self.resonances.imag


def resonances_complex_scaling(
    V: Callable[[np.ndarray], np.ndarray],
    *,
    L: float = 30.0,
    R: float = 0.0,
    theta: float = 0.6,
    n: int = 2400,
    near: Optional[complex] = None,
    k: int = 10,
    mode: str = "schrodinger",
    hbar: float = 1.0,
    mass: float = 1.0,
) -> ResonanceResult:
    """Resonances and quasi-normal modes in 1-D by exterior complex scaling.

    Rotating the coordinate beyond ``|x| = R`` to ``R + (|x| - R) e^{i theta}`` turns outgoing waves into decaying ones,
    so poles of the S-matrix become ordinary (complex) eigenvalues of ``-(hbar^2/2m) d^2/dx^2 + V`` on ``[-L, L]``.
    ``V`` must be analytic in the rotated region and accept *complex* arguments (use ``np.cosh`` rather than
    a branchy ``abs``). The resonance at ``E = E_r - i Gamma/2`` is exposed once ``2 theta > |arg E|``.

    ``mode='wave'`` solves ``-psi'' + V psi = omega^2 psi`` (``hbar^2/2m = 1``), so ``result.omega`` are quasi-normal
    frequencies (black holes, optical resonators): decaying modes have ``Im omega < 0``.
    ``near`` is the target eigenvalue (the ``k`` nearest are returned). The error is ``O(h^2)``.
    """
    if mode not in ("schrodinger", "wave"):
        raise ValueError("mode must be 'schrodinger' or 'wave'")
    coef = 1.0 if mode == "wave" else hbar ** 2 / (2.0 * mass)
    s = np.linspace(-L, L, n)
    h = s[1] - s[0]
    ph = np.exp(1j * theta)
    out = np.abs(s) > R
    dz = np.where(out, ph, 1.0 + 0j)
    z = np.where(out, np.sign(s) * (R + (np.abs(s) - R) * ph), s + 0j)
    sm = 0.5 * (s[:-1] + s[1:])
    ih = 1.0 / np.where(np.abs(sm) > R, ph, 1.0 + 0j)            # 1/z' at half nodes
    main = np.zeros(n, complex)
    up = np.zeros(n - 1, complex)
    lo = np.zeros(n - 1, complex)
    main[1:-1] = (ih[1:] + ih[:-1]) / (h * h * dz[1:-1])
    up[1:] = -ih[1:] / (h * h * dz[1:-1])
    lo[:-1] = -ih[:-1] / (h * h * dz[1:-1])
    main[0] = main[-1] = 1e8
    H = coef * sps.diags([lo, main, up], [-1, 0, 1], format="csc") + sps.diags(np.asarray(V(z), dtype=complex))
    sigma = (1.0 - 0.5j) if near is None else complex(near)
    kk = min(k, n - 2)
    w, U = spla.eigs(H.tocsc(), k=kk, sigma=sigma, which="LM")
    order = np.argsort(np.abs(w - sigma))
    return ResonanceResult(w[order], float(theta), mode, U[:, order], s)


def poschl_teller_qnm(V0: float, alpha: float = 1.0, n: int = 0) -> complex:
    """Exact quasi-normal frequency of the barrier ``V(x) = V0 sech^2(alpha x)`` for ``-psi'' + V psi = omega^2 psi``:
    ``omega_n = sqrt(V0 - alpha^2/4) - i alpha (n + 1/2)`` (Ferrari and Mashhoon, 1984); requires ``V0 > alpha^2/4``."""
    if V0 <= alpha ** 2 / 4:
        raise ValueError("V0 must exceed alpha^2/4 for oscillatory quasi-normal modes")
    return complex(math.sqrt(V0 - alpha ** 2 / 4), -alpha * (n + 0.5))


# ---- WKB quasi-normal modes
def _wkb_omega2(d: Dict[int, complex], n: int, order: int) -> complex:
    """Iyer-Will WKB formula; ``d[j]`` is the j-th derivative of V at its peak (tortoise coordinate)."""
    V0, V2 = d[0], d[2]
    al = n + 0.5
    sq = np.sqrt(complex(-2.0 * V2))
    om2 = V0 - 1j * al * sq
    if order >= 2:
        V3, V4 = d[3], d[4]
        Lam = (1.0 / sq) * ((1 / 8) * (V4 / V2) * (0.25 + al ** 2) - (1 / 288) * (V3 / V2) ** 2 * (7 + 60 * al ** 2))
        om2 += sq * Lam
    if order >= 3:
        V3, V4, V5, V6 = d[3], d[4], d[5], d[6]
        Om = (1.0 / (-2.0 * V2)) * (
            (5 / 6912) * (V3 / V2) ** 4 * (77 + 188 * al ** 2)
            - (1 / 384) * (V3 ** 2 * V4 / V2 ** 3) * (51 + 100 * al ** 2)
            + (1 / 2304) * (V4 / V2) ** 2 * (67 + 68 * al ** 2)
            + (1 / 288) * (V3 * V5 / V2 ** 2) * (19 + 28 * al ** 2)
            - (1 / 288) * (V6 / V2) * (5 + 4 * al ** 2))
        om2 += -1j * al * sq * Om
    return om2


def qnm_wkb(
    potential: Any,
    *,
    n: int = 0,
    order: int = 3,
    variable: Any = None,
    dr_dx: Any = None,
    x0: Optional[float] = None,
    bounds: Optional[Tuple[float, float]] = None,
) -> complex:
    """Quasi-normal frequency ``omega`` of ``psi'' + (omega^2 - V) psi = 0`` by the WKB method of Schutz-Will
    (``order=1``) and Iyer-Will (``order=2, 3``) around the peak of ``V``.

    Two ways to give the potential:

    * a SymPy expression in ``variable``; with ``dr_dx`` (an expression, e.g. the Schwarzschild ``1 - 2M/r``) the
      derivatives are taken with respect to the *tortoise* coordinate ``x`` (``d/dx = dr_dx d/dr``). All orders work
      and derivatives are exact.
    * a callable ``V(x)`` of the tortoise coordinate with ``bounds`` bracketing the peak (orders 1 and 2 only:
      numerical sixth derivatives are not reliable).

    Accuracy is best for low overtones ``n < l`` of single-barrier potentials; for precision use
    :func:`schwarzschild_qnm` (Leaver) or :func:`resonances_complex_scaling`.
    """
    import sympy as sp
    if order not in (1, 2, 3):
        raise ValueError("order must be 1, 2 or 3")
    d: Dict[int, complex] = {}
    if isinstance(potential, sp.Basic):
        r = variable
        if r is None:
            fs = sorted(potential.free_symbols, key=lambda s: s.name)
            if len(fs) != 1:
                raise ValueError("pass variable= when the potential has several symbols")
            r = fs[0]
        f = sp.Integer(1) if dr_dx is None else sp.sympify(dr_dx)
        ders = [potential]
        for _ in range(6):
            ders.append(sp.simplify(f * sp.diff(ders[-1], r)))
        fn0 = sp.lambdify(r, potential, "mpmath")
        if x0 is None:
            if bounds is None:
                raise ValueError("pass x0 (a guess for the peak) or bounds")
            from scipy.optimize import minimize_scalar
            fv = sp.lambdify(r, potential, "numpy")
            x0 = float(minimize_scalar(lambda x: -float(fv(x)), bounds=bounds, method="bounded",
                                       options={"xatol": 1e-12}).x)
        dV = sp.lambdify(r, ders[1], "mpmath")
        import mpmath as mp
        mp.mp.dps = 30
        x_peak = mp.findroot(dV, x0)
        for j in range(7):
            d[j] = complex(sp.lambdify(r, ders[j], "mpmath")(x_peak))
        peak = float(x_peak)
    else:
        if order == 3:
            raise ValueError("order=3 needs derivatives to sixth order: pass a SymPy expression (exact) instead of "
                             "a callable, or use order<=2")
        if bounds is None:
            raise ValueError("bounds=(lo, hi) bracketing the peak is required for a callable potential")
        from scipy.optimize import minimize_scalar
        Vf = potential
        peak = float(minimize_scalar(lambda x: -float(Vf(x)), bounds=bounds, method="bounded",
                                     options={"xatol": 1e-12}).x) if x0 is None else float(x0)
        scale = max((bounds[1] - bounds[0]) / 20.0, 1e-6)
        for _ in range(3):                                   # fit a polynomial window sized to the peak
            ch = np.polynomial.chebyshev.Chebyshev.interpolate(lambda x: np.asarray(Vf(x), float), 14,
                                                               domain=[peak - scale, peak + scale])
            v2 = ch.deriv(2)(peak)
            scale = 0.7 * math.sqrt(abs(2 * ch(peak) / v2)) if v2 != 0 else scale
        ch = np.polynomial.chebyshev.Chebyshev.interpolate(lambda x: np.asarray(Vf(x), float), 14,
                                                           domain=[peak - scale, peak + scale])
        for j in range(5):
            d[j] = complex(ch.deriv(j)(peak) if j else ch(peak))
        d[5] = d[6] = 0.0
    om2 = _wkb_omega2(d, n, order)
    w = np.sqrt(om2)
    return complex(w if w.real >= 0 else -w.conjugate())


def regge_wheeler_potential(l: int, s: int = 2, M: float = 1.0, *, symbolic: bool = False):
    """Regge-Wheeler potential of Schwarzschild perturbations,
    ``V(r) = (1 - 2M/r) [ l(l+1)/r^2 + (1 - s^2) 2M/r^3 ]`` (``s = 0, 1, 2``: scalar, electromagnetic, axial
    gravitational), with ``G = c = 1``. ``symbolic=True`` returns ``(expr, r_symbol, dr_dx_expr)`` for :func:`qnm_wkb`."""
    if symbolic:
        import sympy as sp
        r = sp.Symbol("r", positive=True)
        f = 1 - 2 * sp.Float(M) / r if not isinstance(M, sp.Basic) else 1 - 2 * M / r
        return f * (l * (l + 1) / r ** 2 + (1 - s ** 2) * 2 * M / r ** 3), r, f
    return lambda r: (1 - 2 * M / np.asarray(r)) * (l * (l + 1) / np.asarray(r) ** 2
                                                    + (1 - s ** 2) * 2 * M / np.asarray(r) ** 3)


def tortoise_coordinate(r: ArrayLike, M: float = 1.0) -> np.ndarray:
    """Schwarzschild tortoise coordinate ``r* = r + 2M ln(r/2M - 1)``."""
    r = np.asarray(r, dtype=float)
    return r + 2 * M * np.log(r / (2 * M) - 1)


def _leaver_condition(w: complex, l: int, n: int, s: int, depth: int) -> complex:
    """Leaver's ``n``-th inversion of the Schwarzschild continued fraction (units ``2M = 1``)."""
    eps = s * s - 1
    rho = -1j * w
    alpha = lambda k: k * k + (2 * rho + 2) * k + 2 * rho + 1
    beta = lambda k: -(2 * k * k + (8 * rho + 2) * k + 8 * rho ** 2 + 4 * rho + l * (l + 1) - eps)
    gamma = lambda k: k * k + 4 * rho * k + 4 * rho ** 2 - eps - 1
    c1 = np.sqrt(-2j * w)
    if c1.real < 0:
        c1 = -c1
    c2 = 0.75 + 2j * w
    r_tail = -(-1.0 + c1 / math.sqrt(depth) + c2 / depth)         # Nollert's asymptotic remainder
    r = r_tail
    for k in range(depth, n, -1):
        r = -gamma(k) / (beta(k) + alpha(k) * r)
    low = 0.0 + 0j
    for k in range(0, n):
        low = -alpha(k) / (beta(k) + gamma(k) * low)
    return beta(n) + alpha(n) * r + gamma(n) * low


def _muller(f: Callable[[complex], complex], x0: complex, tol: float = 1e-13, maxit: int = 80) -> complex:
    xs = [x0, x0 * 1.001 + 1e-4j, x0 * 0.999 - 1e-4j]
    fs = [f(x) for x in xs]
    xn = xs[-1]
    for _ in range(maxit):
        x_a, x_b, x_c = xs
        f_a, f_b, f_c = fs
        h1, h2 = x_b - x_a, x_c - x_b
        d1, d2 = (f_b - f_a) / h1, (f_c - f_b) / h2
        aa = (d2 - d1) / (h2 + h1)
        bb = aa * h2 + d2
        disc = np.sqrt(bb * bb - 4 * aa * f_c)
        den = bb + disc if abs(bb + disc) > abs(bb - disc) else bb - disc
        xn = x_c - 2 * f_c / den
        xs, fs = [x_b, x_c, xn], [f_b, f_c, f(xn)]
        if abs(xn - x_c) < tol * max(1.0, abs(xn)):
            return complex(xn)
    raise RuntimeError("continued-fraction root search did not converge; pass a better guess=")


def schwarzschild_qnm(l: int = 2, n: int = 0, s: int = 2, M: float = 1.0, *, guess: Optional[complex] = None,
                      depth: int = 600) -> complex:
    """Quasi-normal frequency ``omega`` of a Schwarzschild black hole of mass ``M`` (``G = c = 1``) by Leaver's
    continued-fraction method with Nollert's remainder, to ~10 digits.

    ``l`` is the multipole, ``n`` the overtone (0 = fundamental), ``s`` the spin of the perturbation
    (0 scalar, 1 electromagnetic, 2 gravitational). Known values (``M = 1``, ``s = 2``, ``l = 2``):
    ``n = 0``: ``0.37367168 - 0.08896232 i``; ``n = 1``: ``0.34671100 - 0.27391488 i``.
    ``guess`` (in units ``1/M``) overrides the eikonal starting point.
    """
    if s not in (0, 1, 2):
        raise ValueError("s must be 0, 1 or 2")
    if l < s:
        raise ValueError("l must be >= s")
    if guess is None:
        # eikonal (photon-sphere) estimate, then refined by Muller's method
        g = ((l + 0.5) - 1j * (n + 0.5)) / (3.0 * math.sqrt(3.0))
        guess = g
    g2 = guess * 2.0 * M                                                  # to units 2M = 1
    w = _muller(lambda z: _leaver_condition(z, l, n, s, depth), g2)
    return w / (2.0 * M)