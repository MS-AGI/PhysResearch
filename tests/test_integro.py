"""tests/test_integro.py -- integro-differential support (quadrature, classical solvers, registry,
and neural pieces on every installed backend; backend tests skip if the framework is missing)."""
import numpy as np
import pytest

from physresearch.core.pde_residual import PDE_REGISTRY, build_residual
from physresearch.integro import (
    GridIDEResidual, GridIntegralOperator, IDEResidual, IntegralOperator, IntegroDifferentialResidual,
    MemoryTerm, cumulative_trapezoid_matrix, gauss_legendre, make_nonlocal_energy_density,
    memory_sympnet_loss, rollout_sympnet_with_memory, solve_fredholm, solve_ide, solve_pide,
    solve_volterra_ide, spectral_cumulative_matrix, spectral_weights, tensor_gauss_legendre,
    trapezoid_weights,
)


# ----------------------------------------------------------------------------- quadrature
def test_gauss_legendre_exact_polynomial():
    x, w = gauss_legendre(5, 0.0, 2.0)
    assert np.isclose((w * x**8).sum(), 2.0**9 / 9)
    with pytest.raises(ValueError):
        gauss_legendre(0)


def test_tensor_gauss_legendre_box():
    pts, w = tensor_gauss_legendre([(0, 1), (0, 2)], 6)
    assert pts.shape == (36, 2)
    assert np.isclose((w * pts[:, 0] * pts[:, 1]).sum(), 0.5 * 2.0)


def test_trapezoid_and_cumulative_nonuniform():
    t = np.array([0.0, 0.1, 0.4, 0.5, 1.0])
    assert np.isclose(trapezoid_weights(t).sum(), 1.0)
    W = cumulative_trapezoid_matrix(t)
    assert np.allclose(W @ np.ones_like(t), t - t[0])
    assert np.allclose(np.triu(W, 1), 0.0)
    with pytest.raises(ValueError):
        trapezoid_weights(np.array([0.0, 0.0, 1.0]))


def test_spectral_rules_are_spectrally_accurate():
    x = np.cos(np.pi * np.arange(12) / 11)[::-1]
    assert np.isclose(spectral_weights(x).sum(), 2.0)
    assert np.abs(spectral_cumulative_matrix(x) @ np.exp(x) - (np.exp(x) - np.exp(-1))).max() < 1e-10
    with pytest.raises(ValueError):
        spectral_cumulative_matrix(np.array([0.0, 0.0, 1.0]))


# ----------------------------------------------------------------------------- classical
def test_fredholm_linear_and_interp():
    r = solve_fredholm(lambda x, y, u: x * y * u, lambda x: x, 0, 1, lam=0.5, n=16)
    exact = r["x"] / (1 - 0.5 / 3)
    assert np.abs(r["u"] - exact).max() < 1e-10
    assert abs(r["interp"](np.array([0.3]))[0] - 0.3 / (1 - 1 / 6)) < 1e-10


def test_fredholm_nonlinear_satisfies_equation():
    k = lambda x, y, u: np.sin(x * y) * u**2
    g = lambda x: np.cos(x)
    r = solve_fredholm(k, g, 0, 1, lam=0.1, n=24)
    x, w, u = r["x"], r["weights"], r["u"]
    res = u - g(x) - 0.1 * (np.sin(x[:, None] * x[None, :]) * u[None, :] ** 2 * w[None, :]).sum(1)
    assert np.abs(res).max() < 1e-9


def test_volterra_ide_cosine_and_second_order():
    errs = []
    for n in (100, 200):
        r = solve_volterra_ide(lambda t, u, I: -I, lambda t, s, u: u, (0, 2), 1.0, n_steps=n)
        errs.append(np.abs(r["u"] - np.cos(r["t"])).max())
    assert errs[1] < 1e-4 and errs[0] / errs[1] > 3.0


def test_volterra_ide_system():
    # u1' = u2, u2' = -∫u1  ->  u1''' = -u1, u1(0)=1, u1'(0)=u1''(0)=0
    F = lambda t, u, I: np.array([u[1], -I[0]])
    K = lambda t, s, u: np.stack([u[:, 0], 0 * u[:, 1]], axis=1)
    r = solve_volterra_ide(F, K, (0, 1), [1.0, 0.0], n_steps=200)
    t = r["t"]
    exact = np.exp(-t) / 3 + 2 / 3 * np.exp(t / 2) * np.cos(np.sqrt(3) * t / 2)
    assert np.abs(r["u"][:, 0] - exact).max() < 1e-4


def test_pide_periodic_and_dirichlet():
    r = solve_pide(lambda x, y, u: 0 * x * u, lambda x: np.sin(x), (0, 2 * np.pi), (0, 1),
                   nu=1.0, bc="periodic", nx=64, nt=5)
    assert np.abs(r["u"][-1] - np.exp(-1) * np.sin(r["x"])).max() < 1e-3
    r = solve_pide(lambda x, y, u: u, lambda x: np.sin(np.pi * x), (0, 1), (0, 0.1),
                   nu=1.0, lam=0.0, nx=101, nt=3)
    assert np.abs(r["u"][-1] - np.exp(-np.pi**2 * 0.1) * np.sin(np.pi * r["x"])).max() < 1e-3
    with pytest.raises(ValueError):
        solve_pide(lambda x, y, u: u, lambda x: x, (0, 1), (0, 1), bc="bogus")


def test_solve_ide_dispatch_and_errors():
    r = solve_ide(kind="fredholm", kernel=lambda x, y, u: 0 * x * u, g=lambda x: x, a=0, b=1, n=8)
    assert r["kind"] == "fredholm"
    with pytest.raises(ValueError):
        solve_ide(kind="nope")


# ----------------------------------------------------------------------------- registry / wiring
def test_registered_and_solver_method():
    assert "integro_differential" in PDE_REGISTRY and "ide" in PDE_REGISTRY
    from physresearch.solvers.solver import _SOLVER_BACKENDS
    assert "ide" in _SOLVER_BACKENDS


def test_residual_requires_kernel_and_valid_kind():
    with pytest.raises(ValueError):
        IntegroDifferentialResidual(object())
    with pytest.raises(ValueError):
        IntegroDifferentialResidual(object(), lambda z, s, u: u, kind="bad")
    with pytest.raises(ValueError):
        IDEResidual(object())


# ----------------------------------------------------------------------------- backend tests
@pytest.fixture(params=["torch", "jax", "tensorflow"])
def b(request):
    pytest.importorskip(request.param)
    from physresearch.backends import get_backend
    try:
        return get_backend(request.param)
    except Exception as exc:  # backend present but not usable here
        pytest.skip(f"backend {request.param} unavailable: {exc}")


def _np(x):
    if hasattr(x, "detach"):
        x = x.detach().cpu()
    return np.asarray(x)


def _pts(b, arr):
    return b.tensor(np.asarray(arr, dtype=float))


def test_integral_operator_volterra_and_fredholm(b):
    model = lambda z: z[:, 0:1] * z[:, 1:2]                      # u = x t
    z = _pts(b, [[0.5, 0.8], [1.0, 0.4]])
    vol = IntegralOperator.volterra(b, lambda z, s, u: u, n_quad=8)(model, z)     # ∫_0^t x s ds = x t²/2
    assert np.allclose(_np(vol)[:, 0], [0.5 * 0.64 / 2, 1.0 * 0.16 / 2], atol=1e-6)
    fre = IntegralOperator.fredholm(b, lambda z, s, u: s * u, axis=0, n_quad=8)(model, z)  # ∫_0^1 s·(s t) ds = t/3
    assert np.allclose(_np(fre)[:, 0], [0.8 / 3, 0.4 / 3], atol=1e-6)


def test_ide_residual_volterra(b):
    model = lambda z: z[:, 0:1]                                   # u = t, points [t]
    res = IntegroDifferentialResidual(b, lambda z, s, u: u, kind="volterra", n_quad=8)
    r = _np(res(model, _pts(b, [[0.5], [1.0]])))
    assert np.allclose(r[:, 0], [1 - 0.125, 1 - 0.5], atol=1e-5)  # u_t - ∫_0^t s ds = 1 - t²/2


def test_ide_residual_general_and_fredholm_equation(b):
    model = lambda z: 0.0 * z[:, 0:1] + 1.0                       # u ≡ 1
    fred = IntegroDifferentialResidual(b, lambda z, s, u: u, kind="fredholm", axis=0, lam=0.5,
                                       time_derivative=False, mass=1.0, source=lambda z: 0.5 + 0.0 * z[:, 0:1])
    r = _np(fred(model, _pts(b, [[0.3], [0.9]])))                 # u - 0.5∫1 - 0.5 = 0
    assert np.allclose(r, 0.0, atol=1e-6)
    gen = IDEResidual(b, lambda f, z, I: I["a"] - I["b"],
                      {"a": IntegralOperator.fredholm(b, lambda z, s, u: u, axis=0),
                       "b": IntegralOperator.fredholm(b, lambda z, s, u: u, axis=0)})
    assert np.allclose(_np(gen(model, _pts(b, [[0.2]]))), 0.0)


def test_grid_integral_and_residual(b):
    g = np.linspace(0, 1, 41)
    u = b.tensor(np.ones((2, 1, g.size)))
    vol = GridIntegralOperator(b, g, lambda T, S, U: U, kind="volterra")(u)
    assert np.allclose(_np(vol)[0, 0], g, atol=1e-6)
    fre = GridIntegralOperator(b, g, lambda T, S, U: U, kind="fredholm")(u)
    assert np.allclose(_np(fre), 1.0, atol=1e-6)
    # u' = -∫u with u=cos t : residual ~ discretisation error only
    c = b.tensor(np.cos(g)[None, None, :])
    res = GridIDEResidual(b, g, lambda T, S, U: U, kind="volterra", lam=-1.0)
    assert float(_np(res.loss(c))) < 1e-4
    with pytest.raises(ValueError):
        GridIDEResidual(b, np.array([0, 0.1, 0.3]), lambda T, S, U: U)
    with pytest.raises(ValueError):
        GridIDEResidual(b, g, lambda T, S, U: U, nu=1.0, time_derivative=True)


def test_grid_fredholm_second_kind_spatial(b):
    g = np.linspace(0, 1, 33)
    # u - 0.5∫u = 0.5 with u≡1  (mass=1, source 0.5)
    res = GridIDEResidual(b, g, lambda T, S, U: U, kind="fredholm", lam=0.5, mass=1.0,
                          source=0.5, time_derivative=False)
    assert float(_np(res.loss(b.tensor(np.ones((1, 1, g.size)))))) < 1e-10


def test_memory_term_and_losses(b):
    t = np.linspace(0, 1, 17); dt = t[1] - t[0]
    mem = MemoryTerm(b, lambda tau: 0.0 * tau + 1.0, t)
    z = b.tensor(np.ones((t.size, 2)))
    assert np.allclose(_np(mem(z))[:, 0], t, atol=1e-9)           # ∫_0^t 1
    with pytest.raises(ValueError):
        mem(b.tensor(np.ones((5, 2))))

    class Shift:                                                   # z_{k+1} = z_k + dt (stand-in symplectic map)
        def forward(self, x):
            return x + dt
    zt = b.tensor(np.stack([t, t], axis=1))
    assert float(_np(memory_sympnet_loss(b, Shift(), MemoryTerm(b, lambda tau: 0.0 * tau, t), zt, dt))) < 1e-20


def test_rollout_matches_training_discretisation(b):
    """Rollout with memory must reproduce the one-step loss construction exactly on the same history."""
    t = np.linspace(0, 1, 11); dt = t[1] - t[0]
    gam = lambda tau: 0.0 * tau + 0.7

    class Id:
        def forward(self, x):
            return x
    z0 = b.tensor(np.array([[1.0, 2.0]]))
    traj = _np(rollout_sympnet_with_memory(b, Id(), gam, z0, 10, dt))
    assert traj.shape == (11, 2)
    # replay: z_{k+1} = z_k - dt * M_k computed with MemoryTerm on the predicted history
    mem = MemoryTerm(b, gam, t)
    M = _np(mem(b.tensor(traj)))
    assert np.allclose(traj[1:], traj[:-1] - dt * M[:-1], atol=1e-9)


def test_nonlocal_energy_density_constant_field_has_zero_nonlocal_energy(b):
    dens = make_nonlocal_energy_density(b, lambda x, y: 0.0 * x[..., 0] + 0.0 * y[..., 0] + 1.0,
                                        [(0, 1)], n_quad=8, source=lambda x: 0.0 * x[:, 0:1] + 2.0)
    x = _pts(b, [[0.2], [0.7]])
    out = _np(dens(lambda p: 0.0 * p[:, 0:1] + 3.0, x))           # nonlocal part 0, -f·u = -6
    assert np.allclose(out, -6.0, atol=1e-6)