import math

import numpy as np
import pytest

from physresearch.numerics import analysis as A
from physresearch.numerics import solvers as S


@pytest.mark.parametrize("method,order", [("crank_nicolson", 2), ("sdirk3", 3), ("bdf2", 2)])
def test_implicit_order(method, order):
    exact = (2 * math.sin(4) - math.cos(4)) / 5 + 1.2 * math.exp(-8)
    err = [abs(S.integrate_implicit(lambda t, y: -2 * y + np.sin(t), (0, 4), [1.0], method=method, dt=4 / n).y[0, -1]
               - exact) for n in (40, 80)]
    assert math.log2(err[0] / err[1]) > order - 0.2


def test_fem_second_order():
    ex = lambda x: np.sin(np.pi * x[:, 0]) * np.sin(np.pi * x[:, 1])
    err = [S.solve_pde(S.box_mesh([(0, 1)] * 2, n), f=lambda x: 2 * np.pi ** 2 * ex(x),
                       dirichlet=(None, 0.0)).error(ex)["l2"] for n in (16, 32)]
    assert math.log2(err[0] / err[1]) > 1.8


def test_adaptive_refinement_reduces_estimate():
    sol = S.adaptive_solve(S.box_mesh([(0, 1)] * 2, 4), max_dofs=300, f=1.0, dirichlet=(None, 0.0))
    assert sol.info["history"][-1][1] < 0.5 * sol.info["history"][0][1]
    assert sol.mesh.volumes.sum() == pytest.approx(1.0)


def test_eigen_backends_agree():
    mesh = S.box_mesh([(0, 1)] * 2, 24)
    ref = S.eigs(mesh, 4, method="dense").values
    for method in ("arpack", "lobpcg"):
        np.testing.assert_allclose(S.eigs(mesh, 4, method=method).values, ref, rtol=1e-6)


@pytest.mark.parametrize("level", [0, 3])
def test_shock_is_conservative(level):
    sol = S.solve_conservation(lambda u: 0.5 * u ** 2, lambda u: np.abs(u[0]), lambda x: np.where(x < 0.25, 1.0, 0.0),
                               (0, 1), 0.5, n=40, scheme="muscl", max_level=level)
    assert np.sum(sol.dx * sol.u[0]) == pytest.approx(0.5, abs=1e-10)


def test_optimal_control_matches_lqr():
    res = S.optimal_control(lambda x, u: u, lambda x, u: np.zeros((1, 1)), lambda x, u: np.eye(1),
                            lambda x, u: (x @ x + u @ u, 2 * x, 2 * u), lambda x: (0.0, 0 * x), [1.0], (0, 2), 80)
    assert res.fun == pytest.approx(math.tanh(2), rel=1e-3)


def test_fold_and_hopf_locations():
    br = A.continue_branch(lambda u, p: p + u - u ** 3, [-1.5], -1.875, p_range=(-2, 2), ds=0.1)
    assert sorted(q.p for q in br.points("fold")) == pytest.approx([-2 / 3 ** 1.5, 2 / 3 ** 1.5], abs=1e-7)
    f = lambda u, b: np.array([1 - (b + 1) * u[0] + u[0] ** 2 * u[1], b * u[0] - u[0] ** 2 * u[1]])
    br = A.continue_branch(f, [1.0, 1.0], 1.0, p_range=(1, 3), ds=0.2)
    assert br.points("hopf")[0].p == pytest.approx(2.0, abs=1e-6)


def test_dominant_balances_and_bohr_sommerfeld():
    sp = pytest.importorskip("sympy")
    x, e = sp.symbols("x epsilon")
    assert sorted(b.exponent for b in A.dominant_balances(e * x ** 2 + x - 1, x, e)) == [-1, 0]
    np.testing.assert_allclose(A.bohr_sommerfeld(lambda s: s ** 2 / 2, (-12, 12), 3), [0.5, 1.5, 2.5], rtol=1e-7)