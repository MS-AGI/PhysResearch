"""Symmetry detection and enforcement.

Three tools:

* :func:`find_lie_symmetries` finds the point symmetries of a PDE or system
  (translations, rotations, boosts, scalings, ...) inside a polynomial family
  of candidate generators. It needs SymPy (``pip install sympy``).
* :func:`check_equivariance` tests whether a *computed* field (a solver's
  ``model_fn``, or any callable) obeys a symmetry: ``f(g x) = rho(g) f(x)``.
  Group actions for rotations, translations, Lorentz boosts and U(1) phase
  are provided.
* :func:`invariant_features` and :class:`InvariantModel` enforce a symmetry by
  construction: the network only sees quantities that do not change under
  the group (``|x|`` for rotations, the interval for Lorentz), so the
  symmetry holds exactly rather than approximately. They use only generic
  backend operations, so they work with any PhysResearch backend.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

__all__ = [
    "LieSymmetry", "find_lie_symmetries",
    "rotation_2d", "rotation_3d", "translation", "lorentz_boost", "GroupAction",
    "EquivarianceResult", "check_equivariance", "check_gauge_invariance",
    "invariant_features", "InvariantModel",
]


# =============================================================================
# 1. Lie point symmetries
# =============================================================================
@dataclass
class LieSymmetry:
    """One infinitesimal generator ``v = sum_i xi_i d/dx_i + sum_a phi_a d/du_a``."""

    xi: Dict[str, Any]       # independent variable -> coefficient expression
    phi: Dict[str, Any]      # dependent variable -> coefficient expression
    label: str = ""

    def __str__(self) -> str:
        parts = []
        for k, v in list(self.xi.items()) + list(self.phi.items()):
            if v != 0:
                parts.append(f"({v}) d/d{k}")
        return " + ".join(parts) if parts else "0"


def _require_sympy():
    try:
        import sympy as sp
        return sp
    except ImportError as exc:  # pragma: no cover
        raise ImportError("find_lie_symmetries needs SymPy: pip install sympy") from exc


def find_lie_symmetries(
    equations: Sequence[str],
    independent: Sequence[str],
    dependent: Sequence[str],
    parameters: Optional[Mapping[str, float]] = None,
    *,
    degree: int = 2,
    max_order: Optional[int] = None,
    samples_factor: float = 4.0,
    tol: float = 1e-8,
    seed: int = 0,
) -> List[LieSymmetry]:
    """Point symmetries of a PDE system within a polynomial ansatz.

    Parameters
    ----------
    equations : strings written with ``Derivative(u, x, 2)``-style SymPy syntax or
        the shorthand ``u_x``, ``u_xx``, ``u_xt`` (a letter, an underscore, then the
        variable letters; repeat a letter for a repeated derivative). Each equation
        is set equal to zero; write ``lhs - rhs`` for ``lhs = rhs``.
    independent, dependent : variable names (single symbols).
    parameters : numeric values of the constants appearing in the equations.
    degree : maximum total polynomial degree of the generator coefficients in the
        independent and dependent variables. Degree 2 captures translations,
        rotations, boosts, scalings, Galilean boosts and projective-type maps.
    samples_factor : number of random jets tested, per unknown coefficient.

    Method
    ------
    Every candidate generator is a monomial times one coordinate vector field.
    For each, the prolongation is built symbolically, then evaluated at random
    jets that satisfy the equations. The symmetry condition
    ``pr(v)(Delta) = 0 on Delta = 0`` is linear in the unknown coefficients, so
    the symmetries are the null space of the resulting matrix (found by SVD).
    The result is exact within the ansatz and reports an independent basis.

    Returns a list of generators; the dimension of the symmetry algebra within
    the ansatz is its length.
    """
    sp = _require_sympy()
    params = dict(parameters or {})
    xs = [sp.Symbol(n, real=True) for n in independent]
    us = [sp.Symbol(n, real=True) for n in dependent]
    nx, nu = len(xs), len(us)

    # ---- jet variables -------------------------------------------------------
    jet: Dict[Tuple[int, Tuple[int, ...]], Any] = {}

    def J(a: int, idx: Tuple[int, ...]):
        idx = tuple(sorted(idx))
        if idx == ():
            return us[a]
        key = (a, idx)
        if key not in jet:
            jet[key] = sp.Symbol(f"{dependent[a]}__{'_'.join(independent[i] for i in idx)}", real=True)
        return jet[key]

    ns: Dict[str, Any] = {n: s for n, s in zip(independent, xs)}
    ns.update({n: s for n, s in zip(dependent, us)})
    ns.update({k: sp.Float(v) for k, v in params.items()})
    ns.update({"sin": sp.sin, "cos": sp.cos, "exp": sp.exp, "log": sp.log, "sqrt": sp.sqrt,
               "tan": sp.tan, "tanh": sp.tanh, "pi": sp.pi})

    def parse(eq: str):
        import re
        text = eq
        # shorthand u_xx -> jet symbol
        def sub(m):
            name, tail = m.group(1), m.group(2)
            if name not in dependent:
                return m.group(0)
            idx = []
            for ch in tail:
                if ch not in independent:
                    raise ValueError(f"unknown variable '{ch}' in '{m.group(0)}'")
                idx.append(independent.index(ch))
            return f"__J{dependent.index(name)}_{'_'.join(map(str, sorted(idx)))}"
        text = re.sub(r"\b([A-Za-z]\w*?)_([A-Za-z]+)\b", sub, text)
        local = dict(ns)
        for tok in set(re.findall(r"__J\d+_[\d_]+", text)):
            a, rest = tok[3:].split("_", 1)
            local[tok] = J(int(a), tuple(int(v) for v in rest.split("_")))
        return sp.sympify(text, locals=local)

    deltas = [parse(e) for e in equations]
    jets_used = [s for d in deltas for s in d.free_symbols if s in jet.values()]
    orders: Dict[Any, Tuple[int, Tuple[int, ...]]] = {v: k for k, v in jet.items()}
    order_of = lambda sym: len(orders[sym][1])
    top = max((order_of(s) for s in jets_used), default=1)
    if max_order is not None:
        top = max(top, max_order)

    # make sure every derivative up to the top order exists as a symbol
    for a in range(nu):
        for k in range(1, top + 2):
            for idx in itertools.combinations_with_replacement(range(nx), k):
                J(a, idx)

    def total_derivative(expr, i: int):
        out = sp.diff(expr, xs[i])
        for a in range(nu):
            out += sp.diff(expr, us[a]) * J(a, (i,))
        for (a, idx), sym in list(jet.items()):
            d = sp.diff(expr, sym)
            if d != 0:
                out += d * J(a, idx + (i,))
        return out

    # ---- candidate generators --------------------------------------------------
    base_vars = list(xs) + list(us)
    monos = [sp.Integer(1)]
    for d in range(1, degree + 1):
        for combo in itertools.combinations_with_replacement(range(len(base_vars)), d):
            m = sp.Integer(1)
            for c in combo:
                m *= base_vars[c]
            monos.append(m)
    candidates: List[Tuple[str, int, Any]] = []     # (kind, index, monomial)
    for i in range(nx):
        for m in monos:
            candidates.append(("x", i, m))
    for a in range(nu):
        for m in monos:
            candidates.append(("u", a, m))

    # ---- prolongation of each candidate, applied to each equation -----------------
    D_cache: Dict[Tuple[int, Tuple[int, ...]], Any] = {}

    def phi_J(kind, idx_v, mono, a, idx):
        """Prolonged coefficient phi^a_J for generator with the given single component."""
        xi = [mono if (kind == "x" and idx_v == i) else sp.Integer(0) for i in range(nx)]
        ph = [mono if (kind == "u" and idx_v == b) else sp.Integer(0) for b in range(nu)]
        base = ph[a] - sum(xi[i] * J(a, (i,)) for i in range(nx))
        expr = base
        for i in idx:
            expr = total_derivative(expr, i)
        return expr + sum(xi[i] * J(a, tuple(sorted(idx + (i,)))) for i in range(nx))

    def prolong_on(delta, kind, idx_v, mono):
        total = 0
        total += sum((mono if (kind == "x" and idx_v == i) else 0) * sp.diff(delta, xs[i]) for i in range(nx))
        total += sum((mono if (kind == "u" and idx_v == b) else 0) * sp.diff(delta, us[b]) for b in range(nu))
        for (a, idx), sym in jet.items():
            d = sp.diff(delta, sym)
            if d != 0:
                total += d * phi_J(kind, idx_v, mono, a, idx)
        return total

    rows_exprs: List[List[Any]] = []        # [equation][candidate]
    for delta in deltas:
        rows_exprs.append([prolong_on(delta, k, i, m) for (k, i, m) in candidates])

    all_syms = sorted(set().union(*[e.free_symbols for row in rows_exprs for e in row],
                                  *[d.free_symbols for d in deltas]), key=str)
    funcs = [[sp.lambdify(all_syms, e, "numpy") for e in row] for row in rows_exprs]
    delta_f = [sp.lambdify(all_syms, d, "numpy") for d in deltas]

    # ---- sample jets on the solution manifold -----------------------------------
    from scipy.optimize import least_squares
    rng = np.random.default_rng(seed)
    n_unknown = len(candidates)
    n_samples = int(max(samples_factor * n_unknown / max(len(deltas), 1), 40))
    sym_index = {s: i for i, s in enumerate(all_syms)}
    # eliminate the highest-order jet variables that the equations contain
    free_elim: List[Any] = []
    for d in deltas:
        cand = [s for s in d.free_symbols if s in orders]
        if not cand:
            raise ValueError("an equation contains no derivative; nothing to solve for")
        cand.sort(key=lambda s: (-order_of(s), str(s)))
        pick = next((s for s in cand if s not in free_elim), cand[0])
        free_elim.append(pick)
    elim_idx = [sym_index[s] for s in free_elim]

    A_rows: List[np.ndarray] = []
    attempts = 0
    while len(A_rows) < n_samples * len(deltas) and attempts < n_samples * 20:
        attempts += 1
        z = rng.uniform(-1.0, 1.0, size=len(all_syms))

        def resid(e):
            zz = z.copy()
            zz[elim_idx] = e
            return np.array([float(f(*zz)) for f in delta_f])

        sol = least_squares(resid, z[elim_idx], xtol=1e-14, ftol=1e-14, gtol=1e-14)
        if np.max(np.abs(sol.fun)) > 1e-10:
            continue
        zz = z.copy()
        zz[elim_idx] = sol.x
        for row in funcs:
            A_rows.append(np.array([float(f(*zz)) for f in row]))
    if len(A_rows) < n_unknown:
        raise RuntimeError("could not sample enough jets on the solution manifold; "
                           "check that the equations can be solved for a top-order derivative")
    A = np.array(A_rows)
    A /= np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-300)
    colscale = np.maximum(np.linalg.norm(A, axis=0), 1e-300)
    _, s, vt = np.linalg.svd(A / colscale, full_matrices=True)
    rank = int(np.sum(s > tol * max(s[0], 1e-300)))
    null = vt[rank:] / colscale[None, :]

    # ---- turn the null space into clean generators --------------------------------
    clean = _rref_rows(null)
    out: List[LieSymmetry] = []
    for vec in clean:
        xi = {independent[i]: sp.Integer(0) for i in range(nx)}
        phi = {dependent[a]: sp.Integer(0) for a in range(nu)}
        for coef, (kind, i, m) in zip(vec, candidates):
            if abs(coef) < 1e-9:
                continue
            c = sp.nsimplify(round(float(coef), 9), rational=True, tolerance=1e-7)
            if kind == "x":
                xi[independent[i]] += c * m
            else:
                phi[dependent[i]] += c * m
        out.append(LieSymmetry({k: sp.expand(v) for k, v in xi.items()},
                               {k: sp.expand(v) for k, v in phi.items()}))
    return out


def _rref_rows(M: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """Reduced row-echelon form of the rows of M (clean, sparse basis of a null space)."""
    A = np.array(M, dtype=float)
    if A.size == 0:
        return A
    r = 0
    for c in range(A.shape[1]):
        if r >= A.shape[0]:
            break
        p = r + int(np.argmax(np.abs(A[r:, c])))
        if abs(A[p, c]) < tol:
            continue
        A[[r, p]] = A[[p, r]]
        A[r] /= A[r, c]
        for i in range(A.shape[0]):
            if i != r:
                A[i] -= A[i, c] * A[r]
        r += 1
    A[np.abs(A) < tol] = 0.0
    return A[:r]


# =============================================================================
# 2. Equivariance checks on computed fields
# =============================================================================
@dataclass
class GroupAction:
    """A group element acting on points and on field values.

    ``point_map(points)`` maps (N, d) points; ``value_map(values)`` maps the
    (N, k) field values (identity for scalars). Equivariance means
    ``field(point_map(x)) == value_map(field(x))``.
    """

    name: str
    point_map: Callable[[np.ndarray], np.ndarray]
    value_map: Callable[[np.ndarray], np.ndarray] = lambda v: v


def rotation_2d(theta: float, axes: Tuple[int, int] = (0, 1), vector_fields: Sequence[Tuple[int, int]] = ()
                ) -> GroupAction:
    """Rotation by ``theta`` in the plane of two coordinate columns.

    ``vector_fields`` lists pairs of output columns that transform as a 2-vector
    (for example a velocity field); other columns are treated as scalars.
    """
    c, s = np.cos(theta), np.sin(theta)

    def pm(p: np.ndarray) -> np.ndarray:
        q = p.copy()
        i, j = axes
        q[:, i] = c * p[:, i] - s * p[:, j]
        q[:, j] = s * p[:, i] + c * p[:, j]
        return q

    def vm(v: np.ndarray) -> np.ndarray:
        w = v.copy()
        for i, j in vector_fields:
            w[:, i] = c * v[:, i] - s * v[:, j]
            w[:, j] = s * v[:, i] + c * v[:, j]
        return w

    return GroupAction(f"rotation({theta:.3g})", pm, vm)


def rotation_3d(axis: Sequence[float], theta: float, vector_fields: Sequence[Tuple[int, int, int]] = (),
                coord_cols: Tuple[int, int, int] = (0, 1, 2)) -> GroupAction:
    """Rotation by ``theta`` about ``axis``; ``vector_fields`` lists triples of output columns."""
    n = np.asarray(axis, float)
    n = n / np.linalg.norm(n)
    K = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
    R = np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)
    cols = list(coord_cols)

    def pm(p: np.ndarray) -> np.ndarray:
        q = p.copy()
        q[:, cols] = p[:, cols] @ R.T
        return q

    def vm(v: np.ndarray) -> np.ndarray:
        w = v.copy()
        for tri in vector_fields:
            w[:, list(tri)] = v[:, list(tri)] @ R.T
        return w

    return GroupAction(f"rotation3d({theta:.3g})", pm, vm)


def translation(shift: Sequence[float]) -> GroupAction:
    """Translation of the point coordinates by a constant vector."""
    sh = np.asarray(shift, float)
    return GroupAction("translation", lambda p: p + sh)


def lorentz_boost(beta: float, direction: int = 1, time_col: int = 0, vector_fields: Sequence[Tuple[int, ...]] = (),
                  covariant: bool = False) -> GroupAction:
    """Lorentz boost with speed ``beta`` (c = 1) along spatial column ``direction``.

    Points transform as ``(t, x) -> (gamma (t + beta x), gamma (x + beta t))``
    in the boosted pair. ``vector_fields`` lists tuples of output columns that
    form a 4-vector ``(V^t, V^x, V^y, V^z)`` (columns given in that order
    with the boost direction at position ``direction``).
    """
    if abs(beta) >= 1:
        raise ValueError("|beta| must be < 1")
    g = 1.0 / np.sqrt(1 - beta ** 2)

    def boost(arr: np.ndarray, tc: int, xc: int) -> np.ndarray:
        q = arr.copy()
        q[:, tc] = g * (arr[:, tc] + beta * arr[:, xc])
        q[:, xc] = g * (arr[:, xc] + beta * arr[:, tc])
        return q

    def pm(p: np.ndarray) -> np.ndarray:
        return boost(p, time_col, direction)

    def vm(v: np.ndarray) -> np.ndarray:
        w = v.copy()
        for cols in vector_fields:
            sub = v[:, list(cols)]
            # beta -> -beta for covariant components
            b = -beta if covariant else beta
            t0, x0 = sub[:, 0].copy(), sub[:, direction].copy()
            w[:, cols[0]] = g * (t0 + b * x0)
            w[:, cols[direction]] = g * (x0 + b * t0)
        return w

    return GroupAction(f"boost({beta:.3g})", pm, vm)


@dataclass
class EquivarianceResult:
    action: str
    max_abs: float
    relative: float
    tolerance: float
    passed: bool

    def summary(self) -> str:
        flag = "PASS" if self.passed else "FAIL"
        return (f"{flag}  equivariance under {self.action}: max |f(gx) - rho(g) f(x)| = {self.max_abs:.3e}  "
                f"(relative {self.relative:.3e}, tol {self.tolerance:.1e})")

    def __str__(self) -> str:
        return self.summary()


def check_equivariance(field_fn: Callable[[np.ndarray], Any], points: np.ndarray,
                       action: Union[GroupAction, Sequence[GroupAction]], *, tol: float = 1e-6,
                       to_numpy: Optional[Callable[[Any], np.ndarray]] = None) -> List[EquivarianceResult]:
    """Test ``field(g x) = rho(g) field(x)`` for one or several group elements.

    ``field_fn`` maps an (N, d) array to (N,) or (N, k). For a symmetry of the
    *equation* that the solution itself does not share (a rotated initial
    condition), the check will correctly fail: it tests the solution, not the
    equation.
    """
    pts = np.atleast_2d(np.asarray(points, float))
    actions = [action] if isinstance(action, GroupAction) else list(action)

    def ev(p: np.ndarray) -> np.ndarray:
        out = field_fn(p)
        out = to_numpy(out) if to_numpy is not None else np.asarray(out)
        return out.reshape(len(p), -1)

    base = ev(pts)
    results = []
    for act in actions:
        lhs = ev(act.point_map(pts))
        rhs = act.value_map(base)
        diff = np.abs(lhs - rhs)
        scale = max(float(np.abs(base).max()), 1e-300)
        results.append(EquivarianceResult(act.name, float(diff.max()), float(diff.max() / scale), tol,
                                          bool(diff.max() / scale <= tol)))
    return results


def check_gauge_invariance(observable_fn: Callable[[np.ndarray, np.ndarray], np.ndarray], points: np.ndarray,
                           gauge_functions: Sequence[Callable[[np.ndarray], np.ndarray]],
                           transform: Callable[[np.ndarray, np.ndarray, np.ndarray], Tuple[np.ndarray, ...]],
                           *, tol: float = 1e-8) -> List[EquivarianceResult]:
    """Test that an observable does not change under local gauge transformations.

    ``transform(points, lam, fields)`` applies a gauge function ``lam(points)``
    to the potentials and returns the transformed potentials; ``observable_fn(points, potentials)``
    returns the quantity that must stay fixed (for example ``E`` and ``B``
    built from ``(phi, A)``). A pure-gauge change must leave it unchanged.
    """
    pts = np.atleast_2d(np.asarray(points, float))
    out = []
    for i, lam in enumerate(gauge_functions):
        before = np.asarray(observable_fn(pts, None))
        lam_v = np.asarray(lam(pts))
        after = np.asarray(observable_fn(pts, transform(pts, lam_v, before)))
        diff = float(np.abs(after - before).max())
        scale = max(float(np.abs(before).max()), 1e-300)
        out.append(EquivarianceResult(f"gauge function {i}", diff, diff / scale, tol, bool(diff / scale <= tol)))
    return out


# =============================================================================
# 3. Invariance by construction
# =============================================================================
def invariant_features(backend: Any, x: Any, group: str, *, coords: Optional[Sequence[int]] = None,
                       time_col: int = 0, signature: float = -1.0) -> Any:
    """Group-invariant features of a coordinate tensor ``x`` of shape (N, d).

    ``group``:

    * ``"rotation"``: replaces the selected spatial columns by their norm
      ``r``; other columns (time, parameters) are kept. Any function of the
      result is invariant under rotations of those columns.
    * ``"lorentz"``: replaces ``(t, x_1..x_n)`` by the interval
      ``s^2 = signature * t^2 + |x|^2`` (signature -1 is ``-t^2 + |x|^2``);
      other columns are kept.
    * ``"translation"``: no change to the selected columns (they are removed),
      so the model cannot depend on them.

    Only ``backend.concatenate``, ``backend.sum``, ``backend.sqrt`` and the
    operators ``*``, ``+`` and slicing are used.
    """
    d = int(x.shape[-1])
    sel = list(range(d)) if coords is None else list(coords)
    rest = [i for i in range(d) if i not in sel]
    pick = lambda idx: backend.concatenate([x[:, i:i + 1] for i in idx], axis=1)
    keep = [pick([i]) for i in rest]
    if group == "rotation":
        r = backend.sqrt(backend.sum(pick(sel) * pick(sel), axis=1) + 1e-30)
        feats = [backend.reshape(r, (-1, 1))] + keep
    elif group == "lorentz":
        spatial = [i for i in sel if i != time_col]
        t = x[:, time_col:time_col + 1]
        s2 = signature * t * t + backend.reshape(backend.sum(pick(spatial) * pick(spatial), axis=1), (-1, 1))
        feats = [s2] + keep
    elif group == "translation":
        feats = keep
        if not feats:
            raise ValueError("translation invariance in every coordinate leaves no features")
    else:
        raise ValueError("group must be 'rotation', 'lorentz' or 'translation'")
    return backend.concatenate(feats, axis=1) if len(feats) > 1 else feats[0]


class InvariantModel:
    """Wrap a model so that it is invariant under a coordinate group by construction.

    ``model_fn`` must accept the invariant feature tensor (its input width is
    the number of features, not ``d``). ``model_fn`` stays differentiable with
    respect to ``x`` because the features are built with backend operations,
    so PDE residuals can differentiate through the wrapper as usual.
    """

    def __init__(self, backend: Any, model_fn: Callable[[Any], Any], group: str, *,
                 coords: Optional[Sequence[int]] = None, time_col: int = 0, signature: float = -1.0) -> None:
        self.backend, self.model_fn, self.group = backend, model_fn, group
        self.coords, self.time_col, self.signature = coords, time_col, signature

    def __call__(self, x: Any) -> Any:
        f = invariant_features(self.backend, x, self.group, coords=self.coords,
                               time_col=self.time_col, signature=self.signature)
        return self.model_fn(f)