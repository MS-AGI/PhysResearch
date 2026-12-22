"""Native solvers (NumPy/SciPy only).

1. Time-steppers: :func:`integrate_implicit` ((E)SDIRK and BDF2), :func:`integrate_imex`, :func:`etdrk4`.
2. P1 finite elements on simplices (1-3 D): meshes, :func:`solve_pde`, :func:`eigs`, :func:`solve_parabolic`,
   and adaptive refinement :func:`adaptive_solve`.
3. Shock capturing: :func:`solve_conservation` (WENO5 or MUSCL, optionally adaptive cells).
4. Eigen back-ends: :func:`eigen` (dense / ARPACK / LOBPCG), :func:`lobpcg_matfree` (NumPy or CuPy arrays).
5. Design and control by adjoints: :func:`adjoint_gradient`, :func:`topology_optimize`, :func:`optimal_control`.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np
from scipy import linalg, optimize, sparse
from scipy.sparse import linalg as spla
from scipy.spatial import Delaunay, cKDTree

# ============================================================================ 1. time-steppers
_G2 = 1.0 - 1.0 / math.sqrt(2.0)
_G3 = 0.4358665215084590          # Alexander (1977)
_B1 = -1.5 * _G3 ** 2 + 4.0 * _G3 - 0.25
_B2 = 1.5 * _G3 ** 2 - 5.0 * _G3 + 1.25
#: name -> (A, b, c, order); a zero diagonal entry makes that stage explicit
IMPLICIT_METHODS = {
    "backward_euler": ([[1.0]], [1.0], [1.0], 1),
    "crank_nicolson": ([[0.0, 0.0], [0.5, 0.5]], [0.5, 0.5], [0.0, 1.0], 2),
    "sdirk2": ([[_G2, 0.0], [1 - _G2, _G2]], [1 - _G2, _G2], [_G2, 1.0], 2),
    "sdirk3": ([[_G3, 0, 0], [0.5 * (1 - _G3), _G3, 0], [_B1, _B2, _G3]], [_B1, _B2, _G3],
               [_G3, 0.5 * (1 + _G3), 1.0], 3),
}
IMEX_METHODS = ("sbdf1", "sbdf2", "sbdf3", "ars222")


@dataclass
class IVPResult:
    t: np.ndarray
    y: np.ndarray                  # (n, n_t)
    method: str
    success: bool = True
    message: str = "ok"
    steps: int = 0
    rejected: int = 0
    nfev: int = 0
    njev: int = 0
    nlu: int = 0
    info: dict = field(default_factory=dict)


def _color_columns(pattern):
    """Greedy column colouring (Curtis-Powell-Reid)."""
    color, used = -np.ones(pattern.shape[1], dtype=int), {}
    for j in range(pattern.shape[1]):
        rows = pattern.indices[pattern.indptr[j]:pattern.indptr[j + 1]]
        taken = set().union(*(used.get(int(r), set()) for r in rows))
        c = 0
        while c in taken:
            c += 1
        color[j] = c
        for r in rows:
            used.setdefault(int(r), set()).add(c)
    return color


class _Engine:
    def __init__(self, f, n, jac, sparsity, rtol, atol, newton_tol, max_newton):
        self.f, self.n, self.jac = f, n, jac
        self.pattern = None if sparsity is None else sparse.csc_matrix(sparsity)
        self.colors = None if self.pattern is None else _color_columns(self.pattern)
        self.rtol, self.atol, self.newton_tol, self.max_newton = rtol, atol, newton_tol, max_newton
        self.nfev = self.njev = self.nlu = 0

    def fe(self, t, y):
        self.nfev += 1
        return np.asarray(self.f(t, y), dtype=float)

    def jacobian(self, t, y, f0):
        self.njev += 1
        if self.jac is not None:
            J = self.jac(t, y)
            return J.tocsc() if sparse.issparse(J) else np.atleast_2d(np.asarray(J, dtype=float))
        h = math.sqrt(np.finfo(float).eps) * np.maximum(np.abs(y), 1.0)
        if self.pattern is None:
            J = np.empty((self.n, self.n))
            for k in range(self.n):
                yp = y.copy()
                yp[k] += h[k]
                J[:, k] = (self.fe(t, yp) - f0) / h[k]
            return J
        P, rows, cols, vals = self.pattern, [], [], []
        for c in range(self.colors.max() + 1):
            idx = np.where(self.colors == c)[0]
            yp = y.copy()
            yp[idx] += h[idx]
            d = self.fe(t, yp) - f0
            for j in idx:
                r = P.indices[P.indptr[j]:P.indptr[j + 1]]
                rows.append(r)
                cols.append(np.full(r.size, j))
                vals.append(d[r] / h[j])
        return sparse.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=P.shape)

    def newton(self, t, rhs, gh, guess, state):
        """Solve ``Y - gh f(t, Y) = rhs``; ``state`` caches the Jacobian and its LU factors."""
        Y = guess.copy()
        for refresh in (False, True):
            if refresh:
                state["J"], state["fac"] = self.jacobian(t, Y, self.fe(t, Y)), {}
            if gh not in state["fac"]:
                state["fac"][gh] = _lu(state["J"], gh)
                self.nlu += 1
            Yk, prev = Y.copy(), math.inf
            for it in range(self.max_newton):
                dY = -state["fac"][gh](Yk - gh * self.fe(t, Yk) - rhs)
                Yk = Yk + dY
                nrm = float(np.sqrt(np.mean((dY / (self.atol + self.rtol * np.abs(Yk))) ** 2)))
                if nrm < self.newton_tol:
                    return Yk, True
                if it and nrm > 0.9 * prev:
                    break
                prev = nrm
        return Yk, False

    def step(self, tab, t, y, h, f0=None):
        A, b, c, _ = tab
        f0 = self.fe(t, y) if f0 is None else f0
        state, F, Y = {"J": self.jacobian(t, y, f0), "fac": {}}, [], y
        for i in range(len(b)):
            rhs = y + h * sum(A[i][j] * F[j] for j in range(i))
            gam, ti = A[i][i], t + c[i] * h
            if gam == 0.0:
                Y = rhs if i else y
                F.append(self.fe(ti, Y) if i else f0)
            else:
                Y, ok = self.newton(ti, rhs, h * gam, Y, state)
                if not ok:
                    return None
                F.append((Y - rhs) / (h * gam))
        return y + h * sum(b[i] * F[i] for i in range(len(b)))


def _lu(L, ch):
    """Solver for ``(I - ch L) x = b``."""
    n = L.shape[0]
    if sparse.issparse(L):
        return spla.splu((sparse.identity(n, format="csc") - ch * L).tocsc()).solve
    lu = linalg.lu_factor(np.eye(n) - ch * L)
    return lambda b: linalg.lu_solve(lu, b)


def integrate_implicit(f, t_span, y0, *, method="sdirk3", dt=None, t_eval=None, jac=None, jac_sparsity=None,
                       rtol=None, atol=1e-8, newton_tol=1e-3, max_newton=12, max_steps=1_000_000, first_step=None):
    """Integrate stiff ``y' = f(t, y)``. Fixed step ``dt``, or adaptive (step doubling, one-step methods) with ``rtol``."""
    meth = method.lower()
    if meth != "bdf2" and meth not in IMPLICIT_METHODS:
        raise ValueError(f"method must be one of {sorted(IMPLICIT_METHODS) + ['bdf2']}")
    y = np.atleast_1d(np.asarray(y0, dtype=float)).ravel().copy()
    t0, t1 = map(float, t_span)
    adaptive = rtol is not None
    if t1 <= t0:
        raise ValueError("t_span must be increasing")
    if adaptive and meth == "bdf2":
        raise ValueError("use a fixed dt with bdf2")
    if dt is None and not adaptive:
        raise ValueError("give a fixed step dt or a tolerance rtol")
    eng = _Engine(f, y.size, jac, jac_sparsity, rtol if adaptive else 1e-6, atol, newton_tol, max_newton)
    marks = np.unique(np.append(np.asarray([] if t_eval is None else t_eval, dtype=float), t1))
    marks = marks[(marks > t0) & (marks <= t1)]
    tab = None if meth == "bdf2" else IMPLICIT_METHODS[meth]
    order = 2 if tab is None else tab[3]
    ts, ys, t, y_prev = [t0], [y.copy()], t0, None
    h = float(first_step or dt or 1e-3 * (t1 - t0))
    steps = rej = 0
    ok, msg = True, "ok"
    fail = "Newton iteration failed; reduce dt or supply a Jacobian"
    for tm in marks:
        while t < tm - 1e-13 * max(1.0, abs(tm)):
            if steps >= max_steps:
                ok, msg = False, "max_steps exceeded"
                break
            hh = min(h, tm - t)
            if meth == "bdf2":
                short = hh < dt * (1 - 1e-8)          # constant-step formula does not apply: restart with sdirk2
                if y_prev is None or short:
                    yn = eng.step(IMPLICIT_METHODS["sdirk2"], t, y, hh)
                else:
                    st = {"J": eng.jacobian(t + hh, y, eng.fe(t + hh, y)), "fac": {}}
                    yn, good = eng.newton(t + hh, (4 * y - y_prev) / 3, 2 * hh / 3, 2 * y - y_prev, st)
                    yn = yn if good else None
                if yn is None:
                    raise RuntimeError(fail)
                y_prev, y, t, steps = None if short else y, yn, t + hh, steps + 1
            elif adaptive:
                f0 = eng.fe(t, y)
                big = eng.step(tab, t, y, hh, f0)
                half = eng.step(tab, t, y, hh / 2, f0)
                half = None if half is None else eng.step(tab, t + hh / 2, half, hh / 2)
                if big is None or half is None:
                    h, rej = hh / 4, rej + 1
                    if h < 1e-14 * max(1.0, abs(t)):
                        raise RuntimeError("step size underflow")
                    continue
                ev = (half - big) / (2 ** order - 1)
                err = float(np.sqrt(np.mean((ev / (atol + rtol * np.maximum(np.abs(y), np.abs(half)))) ** 2)))
                fac = 0.9 * max(err, 1e-10) ** (-1 / (order + 1))
                if err <= 1:
                    y, t, steps, h = half + ev, t + hh, steps + 1, hh * min(5.0, max(0.2, fac))
                else:
                    rej, h = rej + 1, hh * min(0.9, max(0.1, fac))
            else:
                yn = eng.step(tab, t, y, hh)
                if yn is None:
                    raise RuntimeError(fail)
                y, t, steps = yn, t + hh, steps + 1
        if not ok:
            break
        t = tm
        ts.append(t)
        ys.append(y.copy())
        h = dt or h
    return IVPResult(np.array(ts), np.array(ys).T, meth, ok, msg, steps, rej, eng.nfev, eng.njev, eng.nlu)


def _steps(t_span, dt):
    n = int(round((t_span[1] - t_span[0]) / dt))
    if abs(n * dt - (t_span[1] - t_span[0])) > 1e-9 * max(1.0, abs(t_span[1] - t_span[0])):
        raise ValueError("(t1 - t0) must be a multiple of dt")
    return n


def integrate_imex(L, N, t_span, y0, *, dt, method="sbdf2", save_every=1):
    """``y' = L y + N(t, y)``, ``L`` (dense, sparse or 1-D diagonal) implicit, ``N`` explicit, fixed ``dt``."""
    meth = method.lower()
    if meth not in IMEX_METHODS:
        raise ValueError(f"method must be one of {IMEX_METHODS}")
    y = np.atleast_1d(np.asarray(y0, dtype=float)).ravel().copy()
    if sparse.issparse(L):
        L = L.tocsc()
    else:
        L = np.asarray(L, dtype=float)
        L = sparse.diags(L, format="csc") if L.ndim == 1 else L
    t0, nstep, nfev = float(t_span[0]), _steps(t_span, dt), 0

    def Nf(t, v):
        nonlocal nfev
        nfev += 1
        return np.asarray(N(t, v), dtype=float)

    g = _G2
    d = 1 - 1 / (2 * g)

    def ars(solve, t, v, h):
        N1 = Nf(t, v)
        Y2 = solve(v + h * g * N1)
        L2, N2 = L @ Y2, Nf(t + g * h, Y2)
        Y3 = solve(v + h * (d * N1 + (1 - d) * N2 + (1 - g) * L2))
        return v + h * ((1 - g) * (N2 + L2) + g * (Nf(t + h, Y3) + L @ Y3))

    ts, ys = [t0], [y.copy()]

    def keep(k, v):
        if k % save_every == 0 or k == nstep:
            ts.append(t0 + k * dt)
            ys.append(v.copy())

    if meth == "ars222":
        solve = _lu(L, g * dt)
        for k in range(nstep):
            y = ars(solve, t0 + k * dt, y, dt)
            keep(k + 1, y)
        return IVPResult(np.array(ts), np.array(ys).T, meth, steps=nstep, nfev=nfev, nlu=1)
    order = int(meth[-1])
    hist_y, hist_N = [y.copy()], [Nf(t0, y)]
    if order > 1:           # L-stable sub-stepped ARS222 startup keeps the full order for stiff L
        sub = int(min(4000, max(8, 2 * math.ceil(dt ** (-(order - 1) / 2)))))
        solve_s = _lu(L, g * dt / sub)
        for q in range(order - 1):
            for m in range(sub):
                y = ars(solve_s, t0 + q * dt + m * dt / sub, y, dt / sub)
            hist_y.append(y.copy())
            hist_N.append(Nf(t0 + (q + 1) * dt, y))
            keep(q + 1, y)
    a, b = {1: ([1, -1], [1]), 2: ([1.5, -2, 0.5], [2, -1]), 3: ([11 / 6, -3, 1.5, -1 / 3], [3, -3, 1])}[order]
    solve = _lu(L, dt / a[0])
    for k in range(order - 1, nstep):
        rhs = -sum(a[i] * hist_y[-i] for i in range(1, order + 1)) / dt + sum(b[j] * hist_N[-1 - j] for j in range(order))
        y = solve(rhs * (dt / a[0]))
        hist_y = (hist_y + [y])[-order:]
        hist_N = (hist_N + [Nf(t0 + (k + 1) * dt, y)])[-order:]
        keep(k + 1, y)
    return IVPResult(np.array(ts), np.array(ys).T, meth, steps=nstep, nfev=nfev, nlu=1)


def etdrk4(L, N, t_span, u0, *, dt, save_every=1, contour_points=32):
    """ETDRK4 (Cox-Matthews, Kassam-Trefethen contour) for ``u' = L u + N(t, u)`` with diagonal ``L``."""
    u, L = np.asarray(u0), np.asarray(L)
    if L.shape != u.shape:
        raise ValueError("L must have the shape of u0")
    u = u.astype(np.result_type(u.dtype, L.dtype, float))
    t0, nstep, h = float(t_span[0]), _steps(t_span, dt), dt
    E, E2 = np.exp(h * L), np.exp(h * L / 2)
    z = h * L[..., None] + np.exp(2j * np.pi * (np.arange(1, contour_points + 1) - 0.5) / contour_points)
    Q = h * np.mean((np.exp(z / 2) - 1) / z, axis=-1)
    f1 = h * np.mean((-4 - z + np.exp(z) * (4 - 3 * z + z ** 2)) / z ** 3, axis=-1)
    f2 = h * np.mean((2 + z + np.exp(z) * (-2 + z)) / z ** 3, axis=-1)
    f3 = h * np.mean((-4 - 3 * z - z ** 2 + np.exp(z) * (4 - z)) / z ** 3, axis=-1)
    if not np.iscomplexobj(u):
        Q, f1, f2, f3 = Q.real, f1.real, f2.real, f3.real
    ts, ys = [t0], [u.ravel().copy()]
    for k in range(nstep):
        t = t0 + k * h
        Nu = N(t, u)
        a = E2 * u + Q * Nu
        Na = N(t + h / 2, a)
        Nb = N(t + h / 2, E2 * u + Q * Na)
        Nc = N(t + h, E2 * a + Q * (2 * Nb - Nu))
        u = E * u + Nu * f1 + 2 * (Na + Nb) * f2 + Nc * f3
        if (k + 1) % save_every == 0 or k + 1 == nstep:
            ts.append(t0 + (k + 1) * h)
            ys.append(u.ravel().copy())
    return IVPResult(np.array(ts), np.array(ys).T, "etdrk4", steps=nstep, nfev=4 * nstep, info={"shape": u.shape})


# ============================================================================ 2. finite elements
class Mesh:
    """Simplicial mesh: ``nodes`` (N, d), ``cells`` (E, d+1)."""

    def __init__(self, nodes, cells):
        self.nodes, self.cells = np.asarray(nodes, dtype=float), np.asarray(cells, dtype=int)
        self.dim = d = self.nodes.shape[1]
        if self.cells.shape[1] != d + 1:
            raise ValueError(f"cells need {d + 1} vertices in {d}-D")
        X = self.nodes[self.cells]
        B = np.concatenate([np.ones((len(X), d + 1, 1)), X], axis=2)
        det = np.linalg.det(B)
        if np.any(det == 0):
            raise ValueError("mesh has zero-volume cells")
        self.volumes = np.abs(det) / math.factorial(d)
        self.grads = np.linalg.inv(B)[:, 1:, :].transpose(0, 2, 1)
        self.centroids = X.mean(axis=1)
        self._facets = self._tree = None

    n_nodes = property(lambda self: len(self.nodes))
    n_cells = property(lambda self: len(self.cells))

    def __repr__(self):
        return f"Mesh({self.dim}-D, {self.n_nodes} nodes, {self.n_cells} cells)"

    def _edges(self):
        X = self.nodes[self.cells]
        return np.stack([np.linalg.norm(X[:, i] - X[:, j], axis=1)
                         for i, j in itertools.combinations(range(self.dim + 1), 2)], 1)

    @property
    def h(self):
        return float(self._edges().max())

    def quality(self):
        d, e = self.dim, self._edges()
        reg = {1: 1.0, 2: math.sqrt(3) / 4, 3: math.sqrt(2) / 12}[d]
        q = self.volumes / (reg * np.sqrt((e ** 2).mean(1)) ** d)
        return {"min_quality": float(q.min()), "mean_quality": float(q.mean())}

    @property
    def facets(self):
        """(boundary facets (F, d), measures (F,))."""
        if self._facets is None:
            d = self.dim
            allf = np.concatenate([np.delete(self.cells, k, axis=1) for k in range(d + 1)])
            _, inv, cnt = np.unique(np.sort(allf, 1), axis=0, return_inverse=True, return_counts=True)
            bd = allf[cnt[inv.ravel()] == 1]
            P = self.nodes[bd]
            if d == 1:
                meas = np.ones(len(bd))
            elif d == 2:
                meas = np.linalg.norm(P[:, 1] - P[:, 0], axis=1)
            else:
                meas = 0.5 * np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)
            self._facets = bd, meas
        return self._facets

    boundary_nodes = property(lambda self: np.unique(self.facets[0]))

    def select_nodes(self, where=None):
        idx = self.boundary_nodes
        return idx if where is None else idx[np.asarray(where(self.nodes[idx]), dtype=bool)]

    def select_facets(self, where=None):
        bd = self.facets[0]
        if where is None:
            return np.arange(len(bd))
        return np.where(np.asarray(where(self.nodes[bd].mean(1)), dtype=bool))[0]

    def interpolate(self, u, points, fill=np.nan):
        P = np.atleast_2d(np.asarray(points, dtype=float))
        self._tree = self._tree or cKDTree(self.centroids)
        k = min(24, self.n_cells)
        cand = self._tree.query(P, k=k)[1].reshape(len(P), -1)
        G, X0 = self.grads[cand], self.nodes[self.cells[cand, 0]]
        lam = np.einsum("pkid,pkd->pki", G, P[:, None, :] - X0)
        lam[..., 0] += 1
        inside = lam.min(-1) >= -1e-9
        rows, first = np.arange(len(P)), inside.argmax(1)
        val = np.einsum("pi,pi->p", lam[rows, first], np.asarray(u)[self.cells[cand[rows, first]]])
        return np.where(inside.any(1), val, fill)

    def cell_gradient(self, u):
        return np.einsum("eid,ei->ed", self.grads, np.asarray(u)[self.cells])


def interval_mesh(a, b, n):
    x = np.linspace(a, b, n + 1)
    return Mesh(x[:, None], np.column_stack([np.arange(n), np.arange(1, n + 1)]))


def box_mesh(bounds, n):
    """Kuhn subdivision of a box into simplices."""
    d = len(bounds)
    n = [int(n)] * d if np.isscalar(n) else list(n)
    grid = np.meshgrid(*[np.linspace(lo, hi, m + 1) for (lo, hi), m in zip(bounds, n)], indexing="ij")
    nodes = np.column_stack([g.ravel() for g in grid])
    idx = np.arange(len(nodes)).reshape([m + 1 for m in n])
    base = np.stack(np.meshgrid(*[np.arange(m) for m in n], indexing="ij"), -1).reshape(-1, d)
    cells = []
    for perm in itertools.permutations(range(d)):
        verts = [np.zeros(d, dtype=int)]
        for ax in perm:
            verts.append(verts[-1] + np.eye(d, dtype=int)[ax])
        cells.append(np.stack([idx[tuple((base + v).T)] for v in verts], 1))
    return Mesh(nodes, np.concatenate(cells))


def sdf_mesh(geometry, h, *, fixed_points=None, max_iter=300, density=None, seed=0):
    """distmesh-style mesher (Persson & Strang 2004) for a ``Geometry`` or an ``(sdf, bounds)`` pair."""
    sdf, bounds = geometry if isinstance(geometry, tuple) else (geometry.sdf, geometry.bounds)
    d = len(bounds)
    sd = lambda p: np.asarray(sdf(np.atleast_2d(p)), dtype=float).ravel()
    if d == 1:
        (a, b), = bounds
        return interval_mesh(a, b, max(int(round((b - a) / h)), 1))
    fh = (lambda p: np.ones(len(p))) if density is None else (lambda p: np.asarray(density(p), dtype=float))
    geps, deps = 1e-3 * h, 1.5e-8 * h
    if d == 2:
        ys = np.arange(bounds[1][0], bounds[1][1] + h, h * math.sqrt(3) / 2)
        X, Y = np.meshgrid(np.arange(bounds[0][0], bounds[0][1] + h, h), ys)
        P = np.column_stack([(X + (np.arange(len(ys))[:, None] % 2) * h / 2).ravel(), Y.ravel()])
    else:
        P = np.stack(np.meshgrid(*[np.arange(l, u + h, h) for l, u in bounds], indexing="ij"), -1).reshape(-1, d)
    P = P[sd(P) < geps]
    r0 = fh(P) ** -d
    P = P[np.random.default_rng(seed).uniform(size=len(P)) < r0 / r0.max()]
    nfix = 0
    if fixed_points is not None:
        fp = np.atleast_2d(np.asarray(fixed_points, dtype=float))
        nfix = len(fp)
        P = np.vstack([fp, P[cKDTree(fp).query(P)[0] > 0.3 * h]])
    old = np.full(P.shape, np.inf)
    for _ in range(max_iter):
        if np.max(np.linalg.norm(P - old, axis=1)) > 0.1 * h:
            old = P.copy()
            tri = Delaunay(P).simplices
            tri = tri[sd(P[tri].mean(1)) < -geps]
            bars = np.unique(np.sort(np.concatenate(
                [tri[:, list(ij)] for ij in itertools.combinations(range(d + 1), 2)]), 1), axis=0)
        bv = P[bars[:, 0]] - P[bars[:, 1]]
        L = np.linalg.norm(bv, axis=1)
        hb = fh(P[bars].mean(1))
        L0 = hb * 1.2 * (np.sum(L ** d) / np.sum(hb ** d)) ** (1 / d)
        Fv = (np.maximum(L0 - L, 0) / np.maximum(L, 1e-14))[:, None] * bv
        Ft = np.zeros_like(P)
        np.add.at(Ft, bars[:, 0], Fv)
        np.add.at(Ft, bars[:, 1], -Fv)
        Ft[:nfix] = 0
        P = P + 0.2 * Ft
        dd = sd(P)
        out = dd > 0
        if out.any():
            Q = P[out]
            g = np.stack([(sd(Q + deps * e) - dd[out]) / deps for e in np.eye(d)], 1)
            P[out] = Q - dd[out][:, None] * g / np.maximum((g ** 2).sum(1), 1e-30)[:, None]
        if np.max(np.linalg.norm(0.2 * Ft[dd < -geps], axis=1), initial=0.0) < 1e-3 * h:
            break
    tri = Delaunay(P).simplices
    tri = tri[sd(P[tri].mean(1)) < -geps]
    X = P[tri]
    vol = np.abs(np.linalg.det(np.concatenate([np.ones((len(tri), d + 1, 1)), X], 2))) / math.factorial(d)
    tri = tri[vol > 1e-8 * h ** d]
    used, inv = np.unique(tri, return_inverse=True)
    return Mesh(P[used], inv.reshape(tri.shape))


def _cellwise(mesh, c):
    if callable(c):
        return np.broadcast_to(np.asarray(c(mesh.centroids), dtype=float), (mesh.n_cells,))
    v = np.asarray(c, dtype=float)
    if v.ndim and v.shape == (mesh.n_nodes,):
        return v[mesh.cells].mean(1)
    return np.broadcast_to(v, (mesh.n_cells,))


def _nodal(mesh, f):
    v = f(mesh.nodes) if callable(f) else f
    return np.broadcast_to(np.asarray(v, dtype=float), (mesh.n_nodes,))


def _scatter(cells, Me, n):
    m = cells.shape[1]
    return sparse.coo_matrix((Me.ravel(), (np.repeat(cells, m, 1).ravel(), np.tile(cells, (1, m)).ravel())),
                             shape=(n, n)).tocsc()


def _element_stiffness(mesh):
    return mesh.volumes[:, None, None] * np.einsum("eid,ejd->eij", mesh.grads, mesh.grads)


def assemble_stiffness(mesh, a=1.0):
    return _scatter(mesh.cells, _cellwise(mesh, a)[:, None, None] * _element_stiffness(mesh), mesh.n_nodes)


def assemble_mass(mesh, c=1.0, *, lumped=False):
    d = mesh.dim
    base = (1 + np.eye(d + 1)) / ((d + 1) * (d + 2))
    M = _scatter(mesh.cells, (mesh.volumes * _cellwise(mesh, c))[:, None, None] * base, mesh.n_nodes)
    return sparse.diags(np.asarray(M.sum(1)).ravel(), format="csc") if lumped else M


def assemble_convection(mesh, b):
    bv = np.broadcast_to(np.asarray(b(mesh.centroids) if callable(b) else b, dtype=float), (mesh.n_cells, mesh.dim))
    bg = np.einsum("ed,ejd->ej", bv, mesh.grads)
    Ce = (mesh.volumes / (mesh.dim + 1))[:, None, None] * np.repeat(bg[:, None, :], mesh.dim + 1, 1)
    return _scatter(mesh.cells, Ce, mesh.n_nodes)


def assemble_facet_mass(mesh, facets=None, coef=1.0):
    bd, meas = mesh.facets
    sel = np.arange(len(bd)) if facets is None else np.asarray(facets, dtype=int)
    if not sel.size:
        return sparse.csc_matrix((mesh.n_nodes,) * 2)
    m = mesh.dim
    cv = _nodal(mesh, coef)[bd[sel]].mean(1)
    base = (1 + np.eye(m)) / (m * (m + 1))
    return _scatter(bd[sel], (meas[sel] * cv)[:, None, None] * base, mesh.n_nodes)


@dataclass
class FEMSolution:
    mesh: Mesh
    u: np.ndarray
    info: dict = field(default_factory=dict)

    def __call__(self, points):
        return self.mesh.interpolate(self.u, points)

    def error(self, exact, exact_grad=None):
        e = self.u - _nodal(self.mesh, exact)
        out = {"l2": float(np.sqrt(e @ (assemble_mass(self.mesh) @ e))), "max": float(np.abs(e).max())}
        if exact_grad is not None:
            ge = self.mesh.cell_gradient(self.u) - exact_grad(self.mesh.centroids).reshape(self.mesh.n_cells, -1)
            out["h1_semi"] = float(np.sqrt(np.sum(self.mesh.volumes * (ge ** 2).sum(1))))
        return out


def _bcs(bc):
    if bc is None:
        return []
    return [bc] if isinstance(bc, tuple) and (bc[0] is None or callable(bc[0])) else list(bc)


def _dirichlet(mesh, bc):
    fixed, uD = np.zeros(mesh.n_nodes, dtype=bool), np.zeros(mesh.n_nodes)
    for where, val in _bcs(bc):
        idx = mesh.select_nodes(where)
        fixed[idx] = True
        uD[idx] = _nodal(mesh, val)[idx]
    return fixed, uD


def _reduced_solve(A, rhs, fixed, uD):
    u, free = uD.copy(), np.where(~fixed)[0]
    A = A.tocsr()[free]
    u[free] = spla.spsolve(A[:, free].tocsc(), rhs[free] - A[:, np.where(fixed)[0]] @ uD[fixed])
    return u


def solve_pde(mesh, *, a=1.0, c=0.0, f=0.0, b=None, dirichlet=None, neumann=None, robin=None):
    """``-div(a grad u) + b.grad u + c u = f``. BCs: ``dirichlet=(where, value)``, ``neumann=(where, g)``,
    ``robin=(where, alpha, beta)`` (``a du/dn + alpha u = beta``); ``where=None`` means everywhere."""
    zero_c = np.isscalar(c) and c == 0
    A = assemble_stiffness(mesh, a)
    if not zero_c:
        A = A + assemble_mass(mesh, c)
    if b is not None:
        A = A + assemble_convection(mesh, b)
    rhs = assemble_mass(mesh) @ _nodal(mesh, f)
    for where, g in _bcs(neumann):
        rhs = rhs + assemble_facet_mass(mesh, mesh.select_facets(where)) @ _nodal(mesh, g)
    for where, alpha, beta in _bcs(robin):
        sel = mesh.select_facets(where)
        A = A + assemble_facet_mass(mesh, sel, alpha)
        rhs = rhs + assemble_facet_mass(mesh, sel) @ _nodal(mesh, beta)
    fixed, uD = _dirichlet(mesh, dirichlet)
    if not fixed.any() and zero_c and not _bcs(robin) and b is None:
        raise ValueError("pure Neumann problem is singular")
    return FEMSolution(mesh, _reduced_solve(A, rhs, fixed, uD), {"n_dofs": int((~fixed).sum())})


@dataclass
class EigenModes:
    values: np.ndarray
    vectors: np.ndarray
    mesh: Mesh = None


def eigs(mesh, k=6, *, a=1.0, potential=0.0, weight=1.0, dirichlet=True, method="auto", sigma=None):
    """Lowest modes of ``-div(a grad u) + V u = lambda w u``. ``dirichlet``: True, False or a predicate."""
    K = assemble_stiffness(mesh, a) + assemble_mass(mesh, potential)
    M = assemble_mass(mesh, weight)
    idx = [] if dirichlet is False else mesh.boundary_nodes if dirichlet is True else mesh.select_nodes(dirichlet)
    free = np.setdiff1d(np.arange(mesh.n_nodes), idx)
    w, V = eigen(K[free][:, free], k, M=M[free][:, free], method=method, sigma=sigma)
    U = np.zeros((mesh.n_nodes, len(w)))
    U[free] = V
    return EigenModes(w, U, mesh)


def solve_parabolic(mesh, u0, t_span, *, a=1.0, f=0.0, dirichlet=None, dt=None, rtol=1e-6, method="sdirk3",
                    t_eval=None):
    """``u_t = div(a grad u) + f`` with mass lumping and time-independent Dirichlet data."""
    K = assemble_stiffness(mesh, a)
    fixed, uD = _dirichlet(mesh, dirichlet)
    free = np.where(~fixed)[0]
    Dm = sparse.diags(1 / assemble_mass(mesh, lumped=True).diagonal()[free])
    Kf = K.tocsr()[free]
    J = (-(Dm @ Kf[:, free])).tocsc()
    g = Dm @ ((assemble_mass(mesh) @ _nodal(mesh, f))[free] - Kf[:, np.where(fixed)[0]] @ uD[fixed])
    res = integrate_implicit(lambda t, v: J @ v + g, t_span, _nodal(mesh, u0)[free], method=method, dt=dt,
                             rtol=rtol if dt is None else None, jac=lambda t, v: J, t_eval=t_eval)
    full = np.tile(uD[:, None], (1, res.y.shape[1]))
    full[free] = res.y
    res.y, res.info["mesh"] = full, mesh
    return res


def refine_mesh(mesh, marked):
    """Conforming longest-edge (Rivara) bisection of the ``marked`` triangles (2-D) or intervals (1-D)."""
    nodes = [p for p in mesh.nodes]
    cells = {i: tuple(int(v) for v in c) for i, c in enumerate(mesh.cells)}
    if mesh.dim == 1:
        for i in marked:
            a, b = cells.pop(int(i))
            nodes.append((nodes[a] + nodes[b]) / 2)
            m = len(nodes) - 1
            cells[("l", i)], cells[("r", i)] = (a, m), (m, b)
        return Mesh(np.array(nodes), np.array(list(cells.values())))
    if mesh.dim != 2:
        raise NotImplementedError("adaptive refinement supports 1-D and 2-D")
    edge = lambda a, b: (a, b) if a < b else (b, a)
    owners = {}
    for k, c in cells.items():
        for e in itertools.combinations(c, 2):
            owners.setdefault(edge(*e), set()).add(k)
    nxt = len(cells)

    def longest(k):
        return max((edge(*e) for e in itertools.combinations(cells[k], 2)),
                   key=lambda e: (float(np.sum((nodes[e[0]] - nodes[e[1]]) ** 2)), e))

    def bisect(e):
        nonlocal nxt
        nodes.append((nodes[e[0]] + nodes[e[1]]) / 2)
        m = len(nodes) - 1
        for k in list(owners[e]):
            c = cells.pop(k)
            for f in itertools.combinations(c, 2):
                owners[edge(*f)].discard(k)
            o = next(v for v in c if v not in e)
            for child in ((e[0], m, o), (m, e[1], o)):
                cells[nxt] = child
                for f in itertools.combinations(child, 2):
                    owners.setdefault(edge(*f), set()).add(nxt)
                nxt += 1

    for k0 in (int(i) for i in marked):
        while k0 in cells:
            k = k0
            while True:                          # walk the longest-edge propagation path to a terminal edge
                e = longest(k)
                other = [j for j in owners[e] if j != k]
                if not other or longest(other[0]) == e:
                    break
                k = other[0]
            bisect(e)
    return Mesh(np.array(nodes), np.array(list(cells.values())))


def error_indicators(mesh, u):
    """Kelly-type estimator: jumps of the normal gradient across interior facets, per cell."""
    d, g = mesh.dim, mesh.cell_gradient(u)
    faces = {}
    for e, c in enumerate(mesh.cells):
        for i in range(d + 1):
            faces.setdefault(tuple(sorted(np.delete(c, i))), []).append((e, i))
    eta = np.zeros(mesh.n_cells)
    size = mesh._edges().max(1)
    for owners in faces.values():
        if len(owners) == 2:
            (e1, i), (e2, _) = owners
            G = mesh.grads[e1, i]
            jump = abs((g[e1] - g[e2]) @ G) / np.linalg.norm(G)
            meas = 1.0 if d == 1 else d * mesh.volumes[e1] * np.linalg.norm(G)
            eta[[e1, e2]] += 0.5 * size[[e1, e2]] * meas * jump ** 2
    return np.sqrt(eta)


def adaptive_solve(mesh, *, max_dofs=5000, theta=0.5, max_iter=30, **pde):
    """Solve-estimate-mark-refine with Doerfler marking; ``pde`` is passed to :func:`solve_pde`."""
    history = []
    for _ in range(max_iter):
        sol = solve_pde(mesh, **pde)
        eta = error_indicators(mesh, sol.u)
        history.append((mesh.n_nodes, float(np.linalg.norm(eta))))
        if mesh.n_nodes >= max_dofs:
            break
        order = np.argsort(-eta)
        m = int(np.searchsorted(np.cumsum(eta[order] ** 2), theta * np.sum(eta ** 2))) + 1
        mesh = refine_mesh(mesh, order[:m])
    sol.info["history"] = history
    return sol


# ============================================================================ 3. shock capturing
def _weno5_left(v):
    """WENO5-JS value at the right face of the centre cell from the 5-cell stencil ``v``."""
    a, b, c, d, e = v
    q = ((2 * a - 7 * b + 11 * c) / 6, (-b + 5 * c + 2 * d) / 6, (2 * c + 5 * d - e) / 6)
    s = (13 / 12 * (a - 2 * b + c) ** 2 + 0.25 * (a - 4 * b + 3 * c) ** 2,
         13 / 12 * (b - 2 * c + d) ** 2 + 0.25 * (b - d) ** 2,
         13 / 12 * (c - 2 * d + e) ** 2 + 0.25 * (3 * c - 4 * d + e) ** 2)
    w = [g / (1e-6 + si) ** 2 for g, si in zip((0.1, 0.6, 0.3), s)]
    return sum(wi * qi for wi, qi in zip(w, q)) / sum(w)


@dataclass
class FVSolution:
    x: np.ndarray                  # cell centres
    dx: np.ndarray
    u: np.ndarray                  # (n_vars, n_cells)
    t: float
    steps: int


def solve_conservation(flux, speed, u0, x_range, t_end, *, n=200, scheme="weno5", bc="outflow", cfl=0.4,
                       max_level=0, refine_tol=0.05):
    """``U_t + flux(U)_x = 0`` with Rusanov fluxes and SSP-RK3.

    ``U`` has shape (m, cells), ``speed(U)`` returns the largest wave speed per cell, ``u0(x)`` the initial data.
    ``scheme``: ``"weno5"`` (uniform cells, component-wise) or ``"muscl"``. ``max_level > 0`` switches on
    conservative adaptive cell splitting (MUSCL only, global time step). ``bc``: ``"outflow"`` or ``"periodic"``.
    """
    if max_level and scheme != "muscl":
        raise ValueError("adaptive cells need scheme='muscl'")
    a, b = x_range
    h0 = (b - a) / n
    mode = "wrap" if bc == "periodic" else "edge"
    sample = lambda x: np.atleast_2d(np.asarray(u0(x), dtype=float))

    def centres(dx):
        return a + np.cumsum(dx) - dx / 2

    def rhs(U, dx):
        G = np.pad(U, ((0, 0), (3, 3)), mode=mode)
        H = np.pad(dx, 3, mode=mode)
        N = U.shape[1]
        if scheme == "weno5":
            L = _weno5_left([G[:, k:k + N + 1] for k in range(5)])
            R = _weno5_left([G[:, k:k + N + 1] for k in range(5, 0, -1)])
        else:
            slope = np.zeros_like(G)
            d = (G[:, 1:] - G[:, :-1]) / (0.5 * (H[1:] + H[:-1]))
            p, q = d[:, :-1], d[:, 1:]
            mc = np.minimum(np.minimum(2 * np.abs(p), 2 * np.abs(q)), 0.5 * np.abs(p + q))
            slope[:, 1:-1] = np.where(p * q > 0, np.sign(p) * mc, 0.0)
            L = (G + 0.5 * H * slope)[:, 2:N + 3]
            R = (G - 0.5 * H * slope)[:, 3:N + 4]
        s = np.maximum(speed(L), speed(R))
        F = 0.5 * (flux(L) + flux(R) - s * (R - L))
        return -(F[:, 1:] - F[:, :-1]) / dx

    def adapt(U, dx, level):
        jump = np.abs(np.diff(U, axis=1)).max(0) / max(float(np.ptp(U[0])), 1e-12)
        ind = np.maximum(np.r_[jump, 0], np.r_[0, jump])
        want = ind > refine_tol
        for _ in range(2):                      # buffer around fronts
            want = want | np.r_[want[1:], False] | np.r_[False, want[:-1]]
        out_u, out_dx, out_l, i = [], [], [], 0
        N = len(dx)
        while i < N:
            if want[i] and level[i] < max_level:
                s = np.zeros(len(U))
                if 0 < i < N - 1:
                    p, q = U[:, i] - U[:, i - 1], U[:, i + 1] - U[:, i]
                    s = np.where(p * q > 0, np.sign(p) * np.minimum(np.abs(p), np.abs(q)), 0.0)
                out_u += [U[:, i] - s / 4, U[:, i] + s / 4]
                out_dx += [dx[i] / 2] * 2
                out_l += [level[i] + 1] * 2
                i += 1
            elif (i + 1 < N and level[i] > 0 and level[i] == level[i + 1] and not want[i] and not want[i + 1]
                  and int(round((centres_[i] - dx[i] / 2 - a) / (2 * dx[i]) * 2)) % 2 == 0):
                out_u.append((U[:, i] + U[:, i + 1]) / 2)
                out_dx.append(2 * dx[i])
                out_l.append(level[i] - 1)
                i += 2
            else:
                out_u.append(U[:, i])
                out_dx.append(dx[i])
                out_l.append(level[i])
                i += 1
        return np.array(out_u).T, np.array(out_dx), np.array(out_l)

    dx, level = np.full(n, h0), np.zeros(n, dtype=int)
    U = sample(centres(dx))
    for _ in range(max_level):
        centres_ = centres(dx)
        U, dx, level = adapt(U, dx, level)
        U = sample(centres(dx))
    t, steps = 0.0, 0
    while t < t_end - 1e-13:
        if max_level:
            centres_ = centres(dx)
            U, dx, level = adapt(U, dx, level)
        dt = min(cfl * dx.min() / max(float(np.max(speed(U))), 1e-12), t_end - t)
        U1 = U + dt * rhs(U, dx)
        U2 = 0.75 * U + 0.25 * (U1 + dt * rhs(U1, dx))
        U = U / 3 + 2 / 3 * (U2 + dt * rhs(U2, dx))
        t, steps = t + dt, steps + 1
    return FVSolution(centres(dx), dx, U, t, steps)


# ============================================================================ 4. eigen back-ends
def eigen(A, k=6, *, M=None, method="auto", sigma=None, tol=1e-9, max_iter=500, seed=0):
    """Lowest ``k`` eigenpairs of the symmetric problem ``A x = w M x``.

    ``method``: ``dense``, ``arpack`` (shift-invert) or ``lobpcg`` (incomplete-LU preconditioned).
    """
    n = A.shape[0]
    k = min(k, n)
    if method == "auto":
        method = "dense" if n <= 400 else "arpack"
    if method == "dense":
        D = lambda X: X.toarray() if sparse.issparse(X) else np.asarray(X)
        return linalg.eigh(D(A), None if M is None else D(M), subset_by_index=[0, k - 1])
    A = sparse.csc_matrix(A)
    if method == "arpack":
        if sigma is None:           # strictly below the spectrum (Gershgorin), so singular A is fine too
            diag = A.diagonal()
            low = float((diag - (np.asarray(abs(A).sum(1)).ravel() - np.abs(diag))).min())
            sigma = min(low, 0.0) - 1e-2
        w, V = spla.eigsh(A, k=k, M=M, sigma=sigma, which="LM", tol=tol)
    elif method == "lobpcg":
        ilu = spla.spilu((A + 1e-8 * sparse.identity(n)).tocsc(), drop_tol=1e-4)
        P = spla.LinearOperator((n, n), matvec=ilu.solve, matmat=ilu.solve)
        X = np.random.default_rng(seed).standard_normal((n, k + 2))
        w, V = spla.lobpcg(A, X, B=M, M=P, tol=tol ** 0.5, maxiter=max_iter, largest=False)
    else:
        raise ValueError("method must be auto, dense, arpack or lobpcg")
    o = np.argsort(w)[:k]
    return w[o], V[:, o]


def lobpcg_matfree(matvec, n, k=4, *, precond=None, xp=np, tol=1e-6, max_iter=500, seed=0):
    """Matrix-free LOBPCG. ``matvec`` maps (n, m) arrays of module ``xp`` (NumPy, or CuPy for GPU)."""
    X = xp.asarray(np.random.default_rng(seed).standard_normal((n, k + 2)))
    P, m = None, k + 2
    for it in range(max_iter):
        X = xp.linalg.qr(X)[0]
        AX = matvec(X)
        theta, C = xp.linalg.eigh(X.T @ AX)
        X, AX = X @ C, AX @ C
        R = AX - X * theta
        res = xp.linalg.norm(R[:, :k], axis=0)
        if float(res.max()) < tol:
            break
        W = R if precond is None else precond(R)
        S = xp.linalg.qr(xp.concatenate([X, W] + ([] if P is None else [P]), axis=1))[0]
        w, C = xp.linalg.eigh(S.T @ matvec(S))
        Xn = S @ C[:, :m]
        P = Xn - X @ (X.T @ Xn)
        X = Xn
    else:
        raise RuntimeError("LOBPCG did not converge; add a preconditioner or raise max_iter")
    return theta[:k], X[:, :k]


def laplacian_operator(shape, spacing, potential=None, *, coeff=1.0, xp=np):
    """Matrix-free ``-coeff Laplacian + V`` with Dirichlet walls on a tensor grid, for :func:`lobpcg_matfree`."""
    def matvec(X):
        U = X.reshape(tuple(shape) + (-1,))
        out = xp.zeros_like(U)
        for ax, h in enumerate(spacing):
            lo = [slice(None)] * U.ndim
            hi = [slice(None)] * U.ndim
            lo[ax], hi[ax] = slice(None, -1), slice(1, None)
            out += 2 * U * coeff / h ** 2
            out[tuple(lo)] -= U[tuple(hi)] * coeff / h ** 2
            out[tuple(hi)] -= U[tuple(lo)] * coeff / h ** 2
        if potential is not None:
            out += xp.asarray(potential).reshape(tuple(shape) + (1,)) * U
        return out.reshape(X.shape)
    return matvec


# ============================================================================ 5. adjoint design and control
def adjoint_gradient(assemble, b, objective, theta):
    """``J(u)`` and ``dJ/dtheta`` for ``A(theta) u = b``.

    ``assemble(theta)`` returns ``(A, dA)`` with ``dA(u, lam)`` giving the vector ``lam^T (dA/dtheta_i) u``;
    ``objective(u)`` returns ``(J, dJ/du)``. One forward and one adjoint solve, whatever the size of ``theta``.
    """
    A, dA = assemble(theta)
    A = sparse.csc_matrix(A)
    u = spla.spsolve(A, b)
    J, dJdu = objective(u)
    lam = spla.spsolve(A.T.tocsc(), dJdu)
    return J, -dA(u, lam)


@dataclass
class TopologyResult:
    density: np.ndarray            # per cell
    u: np.ndarray
    history: list


def topology_optimize(mesh, *, f=1.0, dirichlet, volume_fraction=0.4, penalty=3.0, radius=None, kmin=1e-3,
                      max_iter=80, move=0.2, tol=1e-3):
    """SIMP topology optimisation for heat conduction: minimise compliance ``f^T u`` at fixed material volume
    (optimality-criteria update, density filter; homogeneous Dirichlet data on ``dirichlet=predicate``)."""
    Ke = _element_stiffness(mesh)
    rhs = assemble_mass(mesh) @ _nodal(mesh, f)
    fixed = np.zeros(mesh.n_nodes, dtype=bool)
    fixed[mesh.select_nodes(dirichlet)] = True
    r = radius or 1.5 * float(mesh._edges().mean())
    C = mesh.centroids
    D = cKDTree(C).sparse_distance_matrix(cKDTree(C), r, output_type="coo_matrix")
    W = sparse.coo_matrix(((r - D.data) * mesh.volumes[D.col], (D.row, D.col)), shape=D.shape).tocsr()
    W = sparse.diags(1 / np.asarray(W.sum(1)).ravel()) @ W
    V = mesh.volumes
    target = volume_fraction * V.sum()
    x, history = np.full(mesh.n_cells, volume_fraction), []
    for _ in range(max_iter):
        rho = W @ x
        k = kmin + (1 - kmin) * rho ** penalty
        K = _scatter(mesh.cells, k[:, None, None] * Ke, mesh.n_nodes)
        u = _reduced_solve(K, rhs, fixed, np.zeros(mesh.n_nodes))
        history.append(float(rhs @ u))
        ue = u[mesh.cells]
        dJ = W.T @ (-(1 - kmin) * penalty * rho ** (penalty - 1) * np.einsum("ei,eij,ej->e", ue, Ke, ue))
        dV = W.T @ V
        lo, hi = 1e-12, 1e12
        while hi / lo > 1 + 1e-6:
            lam = math.sqrt(lo * hi)
            xn = np.clip(x * np.sqrt(np.maximum(-dJ, 0) / (lam * dV)), np.maximum(x - move, 0),
                         np.minimum(x + move, 1))
            lo, hi = (lam, hi) if V @ (W @ xn) > target else (lo, lam)
        change, x = float(np.abs(xn - x).max()), xn
        if change < tol:
            break
    return TopologyResult(W @ x, u, history)


def optimal_control(f, dfdx, dfdu, running, terminal, x0, t_span, n_steps, *, n_controls=1, u_guess=None,
                    bounds=None, max_iter=500, tol=1e-9):
    """Minimise ``terminal(x(T)) + integral running(x, u) dt`` for ``x' = f(x, u)``, controls constant per step.

    ``running(x, u) -> (L, dL/dx, dL/du)``, ``terminal(x) -> (phi, dphi/dx)``. RK4 with its exact discrete adjoint,
    then L-BFGS-B (``bounds=(lo, hi)`` applies to every control).
    """
    x0 = np.asarray(x0, dtype=float)
    h = (t_span[1] - t_span[0]) / n_steps
    nx = x0.size

    def stage(x, u):
        L, Lx, Lu = running(x, u)
        return (np.append(f(x, u), L), np.vstack([dfdx(x, u), Lx]), np.vstack([dfdu(x, u), Lu]))

    def cost(z):
        U = z.reshape(n_steps, n_controls)
        x, J, tape = x0, 0.0, []
        for u in U:
            k, jacs, xs = [], [], x
            for c in (0.0, 0.5, 0.5, 1.0):
                xs = x if not k else x + c * h * k[-1][:nx]
                ki, Ax, Bu = stage(xs, u)
                k.append(ki)
                jacs.append((Ax, Bu))
            inc = h / 6 * (k[0] + 2 * k[1] + 2 * k[2] + k[3])
            tape.append(jacs)
            x, J = x + inc[:nx], J + inc[nx]
        phi, p = terminal(x)
        G = np.zeros_like(U)
        p = np.asarray(p, dtype=float)
        for n in range(n_steps - 1, -1, -1):
            kbar = [np.append(h / 6 * w * p, h / 6 * w) for w in (1, 2, 2, 1)]
            xbar = p.copy()
            for i in (3, 2, 1, 0):
                Ax, Bu = tape[n][i]
                sbar = Ax.T @ kbar[i]
                G[n] += Bu.T @ kbar[i]
                xbar += sbar
                if i:
                    kbar[i - 1][:nx] += (0.5, 0.5, 1.0)[i - 1] * h * sbar
            p = xbar
        return J + phi, G.ravel()

    z0 = np.zeros(n_steps * n_controls) if u_guess is None else np.ravel(u_guess)
    res = optimize.minimize(cost, z0, jac=True, method="L-BFGS-B", tol=tol,
                            bounds=None if bounds is None else [bounds] * z0.size, options={"maxiter": max_iter})
    res.u = res.x.reshape(n_steps, n_controls)
    res.cost_and_gradient = cost
    return res