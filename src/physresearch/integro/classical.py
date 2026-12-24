"""Classical (non-neural) integro-differential solvers, NumPy/SciPy only.

* :func:`solve_fredholm`      u(x) = g(x) + λ ∫_a^b K(x, y, u(y)) dy       (Nyström + Newton)
* :func:`solve_volterra_ide`  u'(t) = F(t, u, I),  I = ∫_{t0}^{t} K(t, s, u(s)) ds   (implicit trapezoid, order 2)
* :func:`solve_pide`          u_t = ν u_xx + r(u) + λ ∫ K(x, y, u(y,t)) dy + f(x,t)   (method of lines)
* :func:`solve_ide`           dispatcher; registered as ``Solver.solve(method="ide", kind=...)``.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Sequence, Union

import numpy as np

from .quadrature import cumulative_trapezoid_matrix, gauss_legendre, trapezoid_weights

__all__ = ["solve_fredholm", "solve_volterra_ide", "solve_pide", "solve_ide", "register_ide_solver"]


def _newton(residual, jac, x0, tol, max_iter, what):
    x = np.array(x0, dtype=float)
    for _ in range(max_iter):
        r = residual(x)
        if np.linalg.norm(r, np.inf) <= tol * (1.0 + np.linalg.norm(x, np.inf)):
            return x
        dx = np.linalg.solve(jac(x), -r)
        x = x + dx
        if np.linalg.norm(dx, np.inf) <= tol * (1.0 + np.linalg.norm(x, np.inf)):
            return x
    if np.linalg.norm(residual(x), np.inf) > 1e-6 * (1.0 + np.linalg.norm(x, np.inf)):
        raise RuntimeError(f"Newton iteration for {what} did not converge in {max_iter} iterations.")
    return x


def _fd_jacobian(fun, x, rel=1e-7):
    f0 = fun(x)
    J = np.empty((f0.size, x.size))
    for k in range(x.size):
        h = rel * max(1.0, abs(x[k]))
        xp, xm = x.copy(), x.copy()
        xp[k] += h
        xm[k] -= h
        J[:, k] = (fun(xp) - fun(xm)) / (2 * h)
    return J


def solve_fredholm(
    kernel: Callable, g: Callable, a: float, b: float, *, lam: float = 1.0, n: int = 64,
    tol: float = 1e-12, max_iter: int = 50, u_guess: Optional[np.ndarray] = None, **_: Any,
) -> Dict[str, Any]:
    """Solve ``u(x) = g(x) + lam ∫_a^b K(x, y, u(y)) dy`` by Nyström + Newton.

    ``kernel(x, y, u)`` is called with ``x`` shape ``[n, 1]``, ``y`` and ``u`` shape ``[1, n]``
    and must broadcast to ``[n, n]``. Linear problems converge in one Newton step.
    The result carries ``interp(xq)``, the Nyström interpolant.
    """
    x, w = gauss_legendre(n, a, b)
    X, Y = x[:, None], x[None, :]
    gx = np.asarray(g(x), dtype=float)

    def integral(u):
        return (np.broadcast_to(kernel(X, Y, u[None, :]), (n, n)) * w[None, :]).sum(1)

    def res(u):
        return u - gx - lam * integral(u)

    def jac(u):
        eps = 1e-6 * np.maximum(1.0, np.abs(u))[None, :]
        Ku = (np.broadcast_to(kernel(X, Y, u[None, :] + eps), (n, n))
              - np.broadcast_to(kernel(X, Y, u[None, :] - eps), (n, n))) / (2 * eps)
        return np.eye(n) - lam * Ku * w[None, :]

    u = _newton(res, jac, gx if u_guess is None else u_guess, tol, max_iter, "the Fredholm system")

    def interp(xq):
        xq = np.atleast_1d(np.asarray(xq, dtype=float))
        K = np.broadcast_to(kernel(xq[:, None], Y, u[None, :]), (xq.size, n))
        return np.asarray(g(xq), dtype=float) + lam * (K * w[None, :]).sum(1)

    return {"x": x, "u": u, "weights": w, "interp": interp, "kind": "fredholm"}


def solve_volterra_ide(
    F: Callable, K: Callable, t_span: Sequence[float], u0: Union[float, Sequence[float]], *,
    n_steps: int = 200, times: Optional[np.ndarray] = None, tol: float = 1e-12, max_iter: int = 30, **_: Any,
) -> Dict[str, Any]:
    """Solve ``u'(t) = F(t, u, I(t))``, ``I(t) = ∫_{t0}^{t} K(t, s, u(s)) ds``, ``u(t0)=u0``.

    ``F(t, u, I)`` takes scalar ``t`` and ``[m]`` arrays; ``K(t, s, u)`` takes scalar ``t``,
    ``s`` of shape ``[k]``, ``u`` of shape ``[k, m]`` and returns ``[k, m]`` (or ``[k]`` if m=1).
    Implicit trapezoid in time + trapezoid memory integral (2nd order). Non-uniform ``times`` ok.
    """
    t = np.linspace(t_span[0], t_span[1], n_steps + 1) if times is None else np.asarray(times, float)
    u0 = np.atleast_1d(np.asarray(u0, dtype=float))
    m, N = u0.size, t.size
    W = cumulative_trapezoid_matrix(t)
    U = np.zeros((N, m)); U[0] = u0
    Iv = np.zeros((N, m))
    Fv = np.zeros((N, m)); Fv[0] = np.atleast_1d(F(t[0], u0, Iv[0]))

    def kern(tn, s, u):
        return np.asarray(K(tn, s, u), dtype=float).reshape(s.size, m)

    for n in range(N - 1):
        tn1, h = t[n + 1], t[n + 1] - t[n]
        hist = (W[n + 1, : n + 1, None] * kern(tn1, t[: n + 1], U[: n + 1])).sum(0)
        wl = W[n + 1, n + 1]

        def integral(u):
            return hist + wl * kern(tn1, np.array([tn1]), u[None, :])[0]

        def res(u):
            return u - U[n] - 0.5 * h * (Fv[n] + np.atleast_1d(F(tn1, u, integral(u))))

        U[n + 1] = _newton(res, lambda u: _fd_jacobian(res, u), U[n] + h * Fv[n], tol, max_iter,
                           f"Volterra step {n + 1}")
        Iv[n + 1] = integral(U[n + 1])
        Fv[n + 1] = np.atleast_1d(F(tn1, U[n + 1], Iv[n + 1]))

    return {"t": t, "u": U[:, 0] if m == 1 else U, "integral": Iv[:, 0] if m == 1 else Iv, "kind": "volterra"}


def solve_pide(
    kernel: Callable, u0: Callable, bounds: Sequence[float], t_span: Sequence[float], *,
    nu: float = 0.0, lam: float = 1.0, reaction: Optional[Callable] = None, source: Optional[Callable] = None,
    bc: Union[str, Sequence[Union[float, Callable]]] = (0.0, 0.0), nx: int = 129, nt: int = 101,
    rtol: float = 1e-8, atol: float = 1e-10, **_: Any,
) -> Dict[str, Any]:
    """Solve ``u_t = ν u_xx + r(u) + λ ∫_a^b K(x, y, u(y, t)) dy + f(x, t)``.

    2nd-order finite differences in space, Dirichlet ``bc=(left, right)`` (floats or callables of
    ``t``) or ``bc="periodic"``; trapezoid weights for the integral. Time stepping: SciPy Radau,
    else RK4. ``kernel(x, y, u)`` gets ``[nx,1]``, ``[1,nx]``, ``[1,nx]``. Returns ``x``, ``t``, ``u [nt, nx]``.
    """
    a, b = float(bounds[0]), float(bounds[1])
    periodic = isinstance(bc, str)
    if periodic and bc != "periodic":
        raise ValueError("bc must be 'periodic' or a (left, right) pair.")
    x = np.linspace(a, b, nx, endpoint=not periodic)
    h = x[1] - x[0]
    w = np.full(nx, h) if periodic else trapezoid_weights(x)
    X, Y = x[:, None], x[None, :]
    reaction = reaction or (lambda u: np.zeros_like(u))
    source = source or (lambda xx, tt: np.zeros_like(xx))
    t_eval = np.linspace(t_span[0], t_span[1], nt)
    bcv = None if periodic else [(c if callable(c) else (lambda t, c=c: c)) for c in bc]

    def full(t, v):
        if periodic:
            return v
        return np.concatenate([[bcv[0](t)], v, [bcv[1](t)]])

    def rhs(t, v):
        u = full(t, v)
        I = (np.broadcast_to(kernel(X, Y, u[None, :]), (nx, nx)) * w[None, :]).sum(1)
        if periodic:
            uxx = (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / h**2
        else:
            uxx = np.zeros_like(u)
            uxx[1:-1] = (u[2:] - 2 * u[1:-1] + u[:-2]) / h**2
        out = nu * uxx + reaction(u) + lam * I + source(x, t)
        return out if periodic else out[1:-1]

    v0 = np.asarray(u0(x), dtype=float)
    v0 = v0 if periodic else v0[1:-1]
    try:
        from scipy.integrate import solve_ivp
        sol = solve_ivp(rhs, (t_span[0], t_span[1]), v0, t_eval=t_eval, method="Radau", rtol=rtol, atol=atol)
        if not sol.success:
            raise RuntimeError(f"PIDE time integration failed: {sol.message}")
        V = sol.y.T
    except ImportError:
        V = [v0]
        for k in range(nt - 1):
            t0_, dt = t_eval[k], t_eval[k + 1] - t_eval[k]
            sub = max(1, int(np.ceil(dt * max(nu, 1e-12) / (0.25 * h * h))))
            v, ds = V[-1], dt / sub
            for s in range(sub):
                tt = t0_ + s * ds
                k1 = rhs(tt, v); k2 = rhs(tt + ds / 2, v + ds / 2 * k1)
                k3 = rhs(tt + ds / 2, v + ds / 2 * k2); k4 = rhs(tt + ds, v + ds * k3)
                v = v + ds / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            V.append(v)
        V = np.array(V)
    U = np.array([full(t, v) for t, v in zip(t_eval, V)])
    return {"x": x, "t": t_eval, "u": U, "kind": "pide"}


def solve_ide(kind: str = "volterra", **kwargs: Any) -> Dict[str, Any]:
    """Dispatch to the Fredholm, Volterra or PIDE solver by ``kind``."""
    table = {"fredholm": solve_fredholm, "volterra": solve_volterra_ide, "pide": solve_pide}
    key = str(kind).lower()
    if key not in table:
        raise ValueError(f"Unknown integro-differential kind {kind!r}; choose from {sorted(table)}.")
    return table[key](**kwargs)


def register_ide_solver() -> None:
    """Make ``Solver.solve(method='ide', kind=...)`` available (idempotent)."""
    from physresearch.solvers.solver import register_solver
    register_solver("ide", solve_ide, aliases=("integro", "integro_differential"), overwrite=True)