"""Continuation, bifurcations and asymptotics (NumPy/SciPy; SymPy imported only by the asymptotic algebra).

* :func:`continue_branch` pseudo-arclength continuation of ``F(u, p) = 0`` with folds, branch points, Hopf points and
  user tests; :func:`switch_branch`.
* :func:`periodic_orbit`, :func:`hopf_to_orbit`, :func:`continue_periodic`: cycles, Floquet multipliers, period
  doubling and Neimark-Sacker points.
* :func:`perturb_algebraic`, :func:`dominant_balances`, :func:`perturb_ode`, :func:`wkb_series`, :func:`wkb_eval`,
  :func:`bohr_sommerfeld`, :func:`multiple_scales_oscillator`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import integrate, optimize, sparse
from scipy.integrate import solve_ivp
from scipy.sparse import linalg as spla


def _sympy():
    import sympy
    return sympy


# ============================================================================ continuation
@dataclass
class SpecialPoint:
    kind: str
    u: np.ndarray
    p: float
    index: int
    info: dict = field(default_factory=dict)

    def __repr__(self):
        return f"SpecialPoint({self.kind}: p={self.p:.8g})"


@dataclass
class Branch:
    u: np.ndarray
    p: np.ndarray
    s: np.ndarray
    special: list
    n_unstable: np.ndarray = None
    success: bool = True
    message: str = "ok"
    info: dict = field(default_factory=dict)

    @property
    def stable(self):
        return None if self.n_unstable is None else self.n_unstable == 0

    def points(self, kind):
        return [q for q in self.special if q.kind == kind]

    def __repr__(self):
        kinds = ", ".join(f"{q.kind}@{q.p:.5g}" for q in self.special)
        return f"Branch({len(self.p)} points; {kinds or 'no special points'})"


def _num_jac(F, u, p):
    cols = []
    for k in range(u.size):
        e = np.zeros(u.size)
        e[k] = h = 1e-6 * max(abs(u[k]), 1.0)
        cols.append((np.asarray(F(u + e, p)) - np.asarray(F(u - e, p))) / (2 * h))
    return np.array(cols).T


class _System:
    def __init__(self, F, jac, dFdp):
        self.F, self.jac, self.dFdp = F, jac, dFdp

    def f(self, u, p):
        return np.asarray(self.F(u, p), dtype=float).ravel()

    def Fu(self, u, p):
        J = _num_jac(self.F, u, p) if self.jac is None else self.jac(u, p)
        return J.tocsc() if sparse.issparse(J) else np.atleast_2d(np.asarray(J, dtype=float))

    def Fp(self, u, p):
        if self.dFdp is not None:
            return np.asarray(self.dFdp(u, p), dtype=float).ravel()
        h = 1e-6 * max(abs(p), 1.0)
        return (self.f(u, p + h) - self.f(u, p - h)) / (2 * h)


def _dense(A):
    return A.toarray() if sparse.issparse(A) else np.asarray(A)


def _bsolve(Fu, Fp, row, rhs):
    """Solve the bordered system ``[[Fu, Fp], [row]] x = rhs``."""
    if sparse.issparse(Fu):
        A = sparse.bmat([[Fu, sparse.csc_matrix(Fp[:, None])], [sparse.csc_matrix(row[None, :-1]), row[-1:][None]]], format="csc")
        return spla.spsolve(A, rhs)
    return np.linalg.solve(np.vstack([np.column_stack([Fu, Fp]), row]), rhs)


def _corrector(sys, x_pred, x_ref, tau, s, tol, max_iter=10):
    n, x = x_pred.size - 1, x_pred.copy()
    for it in range(max_iter):
        r = np.append(sys.f(x[:n], x[n]), (x - x_ref) @ tau - s)
        if not np.all(np.isfinite(r)):
            break
        if it and np.abs(r[:n]).max() < tol and abs(r[n]) < 10 * tol:
            return x, it
        try:
            x = x + _bsolve(sys.Fu(x[:n], x[n]), sys.Fp(x[:n], x[n]), tau, -r)
        except (np.linalg.LinAlgError, RuntimeError):
            break
    return None, max_iter


def continue_branch(F, u0, p0, *, p_range=(-np.inf, np.inf), ds=0.05, n_steps=500, direction=1, jac=None, dFdp=None,
                    ds_min=1e-8, ds_max=0.5, tol=1e-9, detect=True, stability=True, tests=None, on_accept=None,
                    initial_tangent=None, locate_tol=1e-10):
    """Follow ``F(u, p) = 0`` from ``(u0, p0)`` around folds; stability assumes ``u' = F(u, p)``."""
    sys = _System(F, jac, dFdp)
    u0 = np.atleast_1d(np.asarray(u0, dtype=float)).ravel().copy()
    n = u0.size
    for _ in range(30):
        r = sys.f(u0, p0)
        if np.abs(r).max() < tol:
            break
        Fu = sys.Fu(u0, p0)
        u0 = u0 - (spla.spsolve(Fu, r) if sparse.issparse(Fu) else np.linalg.solve(Fu, r))
    else:
        raise RuntimeError("could not converge the starting point")
    x = np.append(u0, float(p0))
    unit = np.eye(n + 1)[n]

    def tangent(x_, row):
        t = _bsolve(sys.Fu(x_[:n], x_[n]), sys.Fp(x_[:n], x_[n]), row, unit)
        return t / np.linalg.norm(t)

    if initial_tangent is None:
        tau = tangent(x, np.random.default_rng(0).standard_normal(n + 1))
        tau = -tau if tau[n] * direction < 0 else tau
    else:
        tau = np.asarray(initial_tangent, dtype=float) / np.linalg.norm(initial_tangent)

    spectrum = lambda x_: np.linalg.eigvals(_dense(sys.Fu(x_[:n], x_[n]))) if stability and n <= 600 else None
    n_pos = lambda ev: None if ev is None else int((ev.real > 0).sum())
    user = dict(tests or {})
    names = []
    if detect:
        names = ["fold"] + (["branch"] + (["hopf"] if stability else []) if n <= 600 else [])
    names += list(user)

    def state(name, x_, t_):
        if name == "fold":
            return int(np.sign(t_[n]))
        if name == "branch":
            return int(np.linalg.slogdet(_dense(sys.Fu(x_[:n], x_[n])))[0])
        if name == "hopf":
            ev = spectrum(x_)
            return int(((ev.real > 0) & (np.abs(ev.imag) > 1e-7)).sum() // 2)
        return int(np.sign(user[name](x_[:n], x_[n])))

    def advance(s):
        xn, its = _corrector(sys, x + s * tau, x, tau, s, tol)
        return (None, None, its) if xn is None else (xn, tangent(xn, tau), its)

    U, P, S, nun = [u0.copy()], [float(p0)], [0.0], [n_pos(spectrum(x))]
    states = {m: state(m, x, tau) for m in names}
    specials, msg, ok, h, s_tot = [], "n_steps reached", True, ds, 0.0
    lo, hi = p_range
    if on_accept:
        on_accept(u0, float(p0))
    for _ in range(n_steps):
        xn, tn, its = advance(h)
        while xn is None and h >= ds_min:
            h /= 2
            xn, tn, its = advance(h)
        if xn is None:
            ok, msg = False, "step size fell below ds_min"
            break
        last = not lo <= xn[n] <= hi
        if last:                                  # cut the step so the branch ends on the window boundary
            a, b = 0.0, h
            for _ in range(60):
                m = (a + b) / 2
                xm, tm, _ = advance(m)
                if xm is None or not lo <= xm[n] <= hi:
                    b = m
                    if xm is not None:
                        xn, tn = xm, tm
                else:
                    a = m
                if b - a < 1e-12:
                    break
            h, msg = b, "reached the end of p_range"
        new = {m: state(m, xn, tn) for m in names}
        events = [m for m in names if new[m] != states[m] and not (m == "fold" and 0 in (new[m], states[m]))]
        if "fold" in events and "branch" in events:
            events.remove("branch")
        for name in events:
            a, b, xe = 0.0, h, xn
            for _ in range(80):
                m = (a + b) / 2
                xm, tm, _ = advance(m)
                if xm is None:
                    break
                if state(name, xm, tm) == states[name]:
                    a = m
                else:
                    b, xe = m, xm
                if b - a < locate_tol * max(1.0, h):
                    break
            info = {}
            if name == "hopf":
                ev = spectrum(xe)
                ev = ev[np.abs(ev.imag) > 1e-7]
                crit = ev[np.argmin(np.abs(ev.real))]
                info = {"omega": float(abs(crit.imag)), "eigenvalue": complex(crit)}
            if name == "branch":
                _, sv, vt = np.linalg.svd(_dense(sys.Fu(xe[:n], xe[n])))
                info = {"null_vector": vt[-1], "min_singular_value": float(sv[-1])}
            specials.append(SpecialPoint(name, xe[:n].copy(), float(xe[n]), len(P), info))
        states, x, tau, s_tot = new, xn, tn, s_tot + h
        U.append(x[:n].copy())
        P.append(float(x[n]))
        S.append(s_tot)
        nun.append(n_pos(spectrum(x)))
        if on_accept:
            on_accept(x[:n].copy(), float(x[n]))
        if last:
            break
        h = min(ds_max, h * 1.4) if its <= 3 else h * 0.7 if its >= 7 else h
    unst = None if any(v is None for v in nun) else np.array(nun)
    return Branch(np.array(U), np.array(P), np.array(S), specials, unst, ok, msg)


def switch_branch(F, bp, *, delta=1e-2, jac=None, dFdp=None, tol=1e-10, **continue_kw):
    """Follow the other branch through a simple branch point found by :func:`continue_branch`."""
    sys = _System(F, jac, dFdp)
    phi = np.asarray(bp.info["null_vector"], dtype=float)
    n, row = phi.size, np.append(phi, 0.0)
    x_ref = np.append(bp.u, bp.p)
    x = x_ref + delta * row
    for _ in range(50):
        r = np.append(sys.f(x[:n], x[n]), (x - x_ref) @ row - delta)
        if np.abs(r).max() < tol:
            break
        x = x + _bsolve(sys.Fu(x[:n], x[n]), sys.Fp(x[:n], x[n]), row, -r)
    else:
        raise RuntimeError("branch switching did not converge; reduce delta")
    return continue_branch(F, x[:n], x[n], jac=jac, dFdp=dFdp, initial_tangent=x - x_ref, **continue_kw)


# ---------------------------------------------------------------------------- periodic orbits
@dataclass
class PeriodicOrbit:
    y0: np.ndarray
    period: float
    p: float
    monodromy: np.ndarray
    multipliers: np.ndarray
    residual: float = 0.0

    def trajectory(self, f, n=200):
        t = np.linspace(0, self.period, n)
        sol = solve_ivp(lambda _, y: np.asarray(f(y, self.p)), (0, self.period), self.y0, t_eval=t,
                        method="DOP853", rtol=1e-10, atol=1e-12)
        return t, sol.y.T


def _flow(f, jac, y0, p, T, rtol=1e-11, atol=1e-13):
    n = y0.size

    def rhs(_, z):
        y = z[:n]
        J = _dense(jac(y, p) if jac is not None else _num_jac(f, y, p))
        return np.concatenate([np.asarray(f(y, p), dtype=float), (J @ z[n:].reshape(n, n)).ravel()])

    sol = solve_ivp(rhs, (0.0, T), np.concatenate([y0, np.eye(n).ravel()]), method="DOP853", rtol=rtol, atol=atol)
    if not sol.success:
        raise RuntimeError("integration along the orbit failed")
    return sol.y[:n, -1], sol.y[n:, -1].reshape(n, n)


def floquet_multipliers_of(M):
    mu = np.linalg.eigvals(M)
    return mu[np.argsort(-np.abs(mu))]


def _nontrivial(mu):
    return np.delete(mu, int(np.argmin(np.abs(mu - 1))))


def periodic_orbit(f, y_guess, T_guess, p, *, jac=None, tol=1e-9, max_iter=30):
    """Single-shooting limit cycle of ``y' = f(y, p)`` with monodromy matrix and Floquet multipliers."""
    y0, T = np.asarray(y_guess, dtype=float).copy(), float(T_guess)
    ref, fref, n = y0.copy(), np.asarray(f(y0, p), dtype=float), y0.size
    for _ in range(max_iter):
        yT, M = _flow(f, jac, y0, p, T)
        res = np.append(yT - y0, (y0 - ref) @ fref)
        if np.abs(res).max() < tol:
            break
        A = np.zeros((n + 1, n + 1))
        A[:n, :n], A[:n, n], A[n, :n] = M - np.eye(n), f(yT, p), fref
        dz = np.linalg.solve(A, -res)
        y0, T = y0 + dz[:n], T + dz[n]
    else:
        raise RuntimeError("shooting did not converge; improve the guess")
    return PeriodicOrbit(y0, T, float(p), M, floquet_multipliers_of(M), float(np.abs(res).max()))


def hopf_to_orbit(f, hopf, *, dp, amplitude=None, jac=None):
    """Cycle at ``p = hopf.p + dp`` started from the critical eigenvector of a Hopf point."""
    J = _dense(jac(hopf.u, hopf.p) if jac is not None else _num_jac(f, hopf.u, hopf.p))
    w, V = np.linalg.eig(J)
    k = int(np.argmin(np.abs(w.real) + (np.abs(w.imag) < 1e-8) * 1e9))
    v = V[:, k].real / np.linalg.norm(V[:, k].real)
    a = math.sqrt(abs(dp)) if amplitude is None else amplitude
    return periodic_orbit(f, hopf.u + a * v, 2 * math.pi / abs(w[k].imag), hopf.p + dp, jac=jac)


def continue_periodic(f, orbit, *, p_range=(-np.inf, np.inf), ds=0.05, n_steps=200, direction=1, jac=None, **kw):
    """Continue a cycle in ``p``; ``Branch.u`` holds ``[y0, T]``, ``info['multipliers']`` the Floquet multipliers."""
    n = orbit.y0.size
    ref = {"y": orbit.y0.copy(), "p": orbit.p}
    cache = {}

    def flow(w, p):
        key = (np.asarray(w).tobytes(), float(p))
        if key not in cache:
            cache[key] = _flow(f, jac, w[:n], p, w[n], rtol=1e-10, atol=1e-12)
            if len(cache) > 64:
                cache.pop(next(iter(cache)))
        return cache[key]

    phase = lambda: np.asarray(f(ref["y"], ref["p"]), dtype=float)

    def Fper(w, p):
        return np.append(flow(w, p)[0] - w[:n], (w[:n] - ref["y"]) @ phase())

    def Jper(w, p):
        yT, M = flow(w, p)
        A = np.zeros((n + 1, n + 1))
        A[:n, :n], A[:n, n], A[n, :n] = M - np.eye(n), f(yT, p), phase()
        return A

    mult = lambda w, p: floquet_multipliers_of(flow(w, p)[1])

    def t_ns(w, p):
        nt = _nontrivial(mult(w, p))
        cx = nt[np.abs(nt.imag) > 1e-6]
        return float(np.abs(cx).max() - 1) if cx.size else -1.0

    extra = dict(kw.pop("tests", None) or {})
    tests = {"period_doubling": lambda w, p: float(np.real(np.prod(_nontrivial(mult(w, p)) + 1))),
             "neimark_sacker": t_ns, **extra}
    br = continue_branch(Fper, np.append(orbit.y0, orbit.period), orbit.p, p_range=p_range, ds=ds, n_steps=n_steps,
                         direction=direction, tests=tests, jac=Jper, stability=False,
                         on_accept=lambda w, p: ref.update(y=w[:n].copy(), p=p), **kw)
    br.special = [q for q in br.special if q.kind == "fold" or q.kind in tests]
    mus = [mult(w, p) for w, p in zip(br.u, br.p)]
    br.info = {"multipliers": np.array(mus), "period": br.u[:, n]}
    br.n_unstable = np.array([int(np.sum(np.abs(_nontrivial(m)) > 1 + 1e-8)) for m in mus])
    return br


# ============================================================================ asymptotics
def perturb_algebraic(F, x, eps, x0, order=3, *, as_series=True):
    """Series in ``eps`` of a simple root of ``F(x, eps) = 0`` starting at ``x0``."""
    sp = _sympy()
    F = F.lhs - F.rhs if isinstance(F, sp.Equality) else sp.sympify(F)
    x0 = x0 if isinstance(x0, sp.Basic) else sp.nsimplify(x0)
    if sp.simplify(F.subs({x: x0, eps: 0})) != 0:
        raise ValueError("x0 is not a root of F(x, 0) = 0")
    Fx0 = sp.simplify(sp.diff(F, x).subs({x: x0, eps: 0}))
    if Fx0 == 0:
        raise ValueError("multiple root: use dominant_balances")
    c = [x0]
    for k in range(1, order + 1):
        r = sp.series(F.subs(x, sum(cj * eps ** j for j, cj in enumerate(c))), eps, 0, k + 1).removeO()
        c.append(sp.simplify(-sp.expand(r).coeff(eps, k) / Fx0))
    return sp.simplify(sum(cj * eps ** j for j, cj in enumerate(c))) if as_series else c


@dataclass
class Balance:
    exponent: Any
    coeff: Any
    series: Any
    multiplicity: int = 1


def dominant_balances(P, x, eps, order=3):
    """All root families of a polynomial ``P(x, eps) = 0`` for small ``eps`` (Newton polygon). Roots of the edge
    polynomial with multiplicity > 1 are returned with the leading term only."""
    sp = _sympy()
    P = P.lhs - P.rhs if isinstance(P, sp.Equality) else sp.sympify(P)
    poly = sp.Poly(sp.expand(P), x)
    terms = {}
    for (i,), c in poly.terms():
        (v,), lead = min(sp.Poly(c, eps).terms())
        terms[i] = (sp.Integer(v), lead)
    hull = []
    for i in sorted(terms):
        while len(hull) >= 2:
            a, b = hull[-2], hull[-1]
            if (terms[b][0] - terms[a][0]) * (i - a) < (terms[i][0] - terms[a][0]) * (b - a):
                break
            hull.pop()
        hull.append(i)
    out = []
    C, X, delta = sp.Symbol("C"), sp.Symbol("X"), sp.Symbol("delta", positive=True)
    for i1, i2 in zip(hull[:-1], hull[1:]):
        a = sp.Rational(terms[i1][0] - terms[i2][0], i2 - i1)
        const = terms[i1][0] + a * i1
        edge = sum(lead * C ** i for i, (v, lead) in terms.items() if i1 <= i <= i2 and v + a * i == const)
        for c0, mult in sp.roots(sp.Poly(edge, C)).items():
            if c0 == 0:
                continue
            q = int(sp.denom(a))
            series = c0 * eps ** a
            if mult == 1:
                sub = sp.expand(P.subs(x, delta ** int(a * q) * X).subs(eps, delta ** q) * delta ** int(-const * q))
                coeffs = perturb_algebraic(sub, X, delta, c0, order=order, as_series=False)
                series = sum(cj * eps ** (a + sp.Rational(j, q)) for j, cj in enumerate(coeffs))
            out.append(Balance(a, c0, series, mult))
    return out


def perturb_ode(rhs, y, t, eps, order, ics, *, second_order=False):
    """Regular perturbation of ``y' = rhs`` (``y'' = rhs`` if ``second_order``); ``y`` is a function or list."""
    sp = _sympy()
    ys = list(y) if isinstance(y, (list, tuple)) else [y]
    rhs = list(rhs) if isinstance(rhs, (list, tuple)) else [rhs]
    ser = [[sp.Function(f"{f.func.__name__}{k}")(t) for k in range(order + 1)] for f in ys]
    full = {f: sum(ser[i][k] * eps ** k for k in range(order + 1)) for i, f in enumerate(ys)}
    nth = lambda e, k: sp.expand(sp.series(sp.sympify(e), eps, 0, k + 1).removeO()).coeff(eps, k)
    done = {}
    for k in range(order + 1):
        eqs, cond = [], {}
        for i, f in enumerate(ys):
            r = nth(rhs[i].subs(full, simultaneous=True).doit(), k).subs(done).doit()
            eqs.append(sp.Eq(sp.diff(ser[i][k], t, 2 if second_order else 1), r))
            for key, val in ics.items():
                if key == f.subs(t, 0):
                    cond[ser[i][k].subs(t, 0)] = nth(val, k)
                elif key == sp.diff(f, t).subs(t, 0):
                    cond[sp.diff(ser[i][k], t).subs(t, 0)] = nth(val, k)
        for i in range(len(ys)):
            sol = sp.dsolve(eqs[i], ser[i][k], ics={c: v for c, v in cond.items() if c.has(ser[i][k].func)})
            done[ser[i][k]] = sp.simplify(sol.rhs)
    out = [sum(done[ser[i][k]] * eps ** k for k in range(order + 1)) for i in range(len(ys))]
    return out if len(out) > 1 else out[0]


def wkb_series(Q, x, eps, order=2, sign=1):
    """WKB expansion ``y = exp((1/eps) sum eps^n S_n)`` of ``eps^2 y'' = Q(x) y``; returns the derivatives ``S_n'``."""
    sp = _sympy()
    Q = sp.sympify(Q)
    dS = [sign * sp.sqrt(Q)]
    dS.append(sp.simplify(-sp.diff(dS[0], x) / (2 * dS[0])))
    for n in range(2, order + 1):
        dS.append(sp.simplify(-(sp.diff(dS[n - 1], x) + sum(dS[j] * dS[n - j] for j in range(1, n))) / (2 * dS[0])))
    phase, amp = sp.integrate(dS[0], x), Q ** sp.Rational(-1, 4)
    return {"dS": dS, "phase": phase, "amplitude": amp, "solution": amp * sp.exp(phase / eps)}


def wkb_eval(Q, x, eps, *, x0=None, y0=1.0, sign=1):
    """Leading Liouville-Green solution ``Q^(-1/4) exp(+-(1/eps) int sqrt(Q))`` with ``y(x0) = y0``."""
    x = np.asarray(x, dtype=float)
    x0 = x[0] if x0 is None else x0
    root = lambda s: np.sqrt(complex(np.asarray(Q(np.atleast_1d(s)))[0]))
    phase = np.array([integrate.quad(lambda s: root(s).real, x0, xi)[0]
                      + 1j * integrate.quad(lambda s: root(s).imag, x0, xi)[0] for xi in x])
    amp = (np.asarray(Q(x), dtype=complex) / complex(np.asarray(Q(np.array([x0])))[0])) ** -0.25
    return y0 * amp * np.exp(sign * phase / eps)


def bohr_sommerfeld(V, x_range, n_levels=5, *, mass=1.0, hbar=1.0, walls=(False, False), n_grid=4001):
    """WKB levels ``int sqrt(2m(E - V)) dx = pi hbar (n + mu/4)`` for a single-well potential; ``walls`` marks
    hard-wall ends of ``x_range`` (Maslov index ``mu`` = 2, 3 or 4)."""
    xs = np.linspace(*x_range, n_grid)
    Vx = np.asarray(V(xs), dtype=float)
    mu, i0 = 2 + int(sum(walls)), int(np.argmin(Vx))
    value = lambda s: float(V(np.array([s]))[0])

    def action(E):
        inside = Vx < E
        if not inside[i0]:
            return 0.0
        left = np.where(~inside[:i0])[0]
        right = np.where(~inside[i0:])[0]
        xl = x_range[0] if not left.size else optimize.brentq(lambda s: value(s) - E, xs[left[-1]], xs[left[-1] + 1])
        xr = x_range[1] if not right.size else optimize.brentq(lambda s: value(s) - E, xs[i0 + right[0] - 1], xs[i0 + right[0]])
        return integrate.quad(lambda s: math.sqrt(max(2 * mass * (E - value(s)), 0)), xl, xr, limit=400)[0]

    levels, E_lo = [], float(Vx[i0]) + 1e-12
    for n in range(n_levels):
        target, hi = math.pi * hbar * (n + mu / 4), E_lo + 1
        while action(hi) < target:
            hi = E_lo + 2 * (hi - E_lo)
            if hi - E_lo > 1e12:
                raise ValueError("no bound level found")
        levels.append(optimize.brentq(lambda E: action(E) - target, E_lo, hi, xtol=1e-12))
    return np.array(levels)


@dataclass
class OscillatorAveraging:
    """Slow flow ``a' = eps amplitude_rate``, ``phi' = eps phase_rate``."""
    a: Any
    eps: Any
    omega0: Any
    amplitude_rate: Any
    phase_rate: Any

    def limit_cycles(self):
        return [s for s in _sympy().solve(self.amplitude_rate, self.a) if s.is_positive is not False]

    def frequency(self):
        return _sympy().simplify(self.omega0 + self.eps * self.phase_rate)

    def stability(self, a_star):
        """``dA/da`` at an equilibrium amplitude (negative: stable)."""
        sp = _sympy()
        return sp.simplify(sp.diff(self.amplitude_rate, self.a).subs(self.a, a_star))


def multiple_scales_oscillator(g, y, ydot, eps=None, *, omega0=1, a=None):
    """First-order multiple scales for ``y'' + omega0^2 y + eps g(y, y') = 0`` with polynomial ``g``."""
    sp = _sympy()
    eps = sp.Symbol("epsilon", positive=True) if eps is None else eps
    a = sp.Symbol("a", positive=True) if a is None else a
    th, w0 = sp.Symbol("theta", real=True), sp.sympify(omega0)
    gg = sp.sympify(g).subs({y: a * sp.cos(th), ydot: -w0 * a * sp.sin(th)}, simultaneous=True)
    avg = lambda e: sp.simplify(sp.integrate(sp.expand(e), (th, 0, 2 * sp.pi)) / (2 * sp.pi))
    return OscillatorAveraging(a, eps, w0, sp.simplify(avg(gg * sp.sin(th)) / w0),
                               sp.simplify(avg(gg * sp.cos(th)) / (w0 * a)))