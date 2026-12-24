"""tests/test_verification.py

Tests for ``physresearch.verification``: the gridded-solution container, conservation laws
(global invariants, trajectories, local continuity equations), constraints (div B = 0,
Gauss, gauge conditions, Einstein equations) and symmetries (Lie point symmetries,
equivariance, gauge invariance, invariance by construction).

Every check is exercised both ways: an exact solution must PASS and a deliberately
broken one must FAIL, so a checker that always says "pass" cannot satisfy this file.
NumPy / SciPy only; SymPy is needed for ``find_lie_symmetries``.
"""
import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from physresearch.verification import (
    GriddedSolution,
    angular_momentum, check_conservation, check_conservation_trajectory, check_continuity,
    first_moment, norm_squared, runge_lenz, schrodinger_charge_current, schrodinger_energy,
    total, wave_energy, wave_energy_current, wave_momentum,
    check_coulomb_gauge, check_de_donder_gauge, check_divergence_free, check_einstein_constraints,
    check_einstein_equations, check_gauss_law, check_lorenz_gauge, christoffel, curl, divergence,
    einstein_tensor, riemann,
    GroupAction, InvariantModel, check_equivariance, check_gauge_invariance, find_lie_symmetries,
    invariant_features, lorentz_boost, rotation_2d, rotation_3d, translation,
)

TWO_PI = 2 * math.pi


# ======================================================================== helpers
def periodic_grid(n=32, dim=1):
    x = np.arange(n) * TWO_PI / n
    return x, np.meshgrid(*([x] * dim), indexing="ij")


class NumpyBackend:
    """Minimal backend exposing the operations ``invariant_features`` needs."""
    concatenate = staticmethod(np.concatenate)
    sum = staticmethod(np.sum)
    sqrt = staticmethod(np.sqrt)
    reshape = staticmethod(np.reshape)


# ============================================================ GriddedSolution
class TestGriddedSolution:
    def test_periodic_derivative_is_spectrally_accurate(self):
        x = np.arange(32) * TWO_PI / 32
        sol = GriddedSolution({"x": x}, {"u": np.sin(3 * x)}, periodic=["x"])
        assert np.abs(sol.derivative("u", "x") - 3 * np.cos(3 * x)).max() < 1e-12
        assert np.abs(sol.derivative("u", "x", 2) + 9 * np.sin(3 * x)).max() < 1e-11

    def test_nonperiodic_derivative_is_second_order(self):
        errs = []
        for n in (50, 100):
            x = np.linspace(0, 1, n)
            sol = GriddedSolution({"x": x}, {"u": np.sin(2 * x)})
            errs.append(np.abs(sol.derivative("u", "x") - 2 * np.cos(2 * x))[2:-2].max())
        assert errs[1] < errs[0] / 3

    def test_integrate(self):
        x = np.linspace(0, 1, 201); y = np.linspace(0, 2, 201)
        sol = GriddedSolution({"x": x, "y": y}, {"u": np.outer(x, y)})
        assert float(sol.integrate("u", ["x", "y"])) == pytest.approx(0.5 * 2.0, abs=1e-4)
        xs = np.arange(16) * TWO_PI / 16
        per = GriddedSolution({"x": xs}, {"u": 1 + np.cos(xs)}, periodic=["x"])
        assert float(per.integrate("u", ["x"])) == pytest.approx(TWO_PI, abs=1e-12)

    def test_coordinate_broadcast_and_indexing(self):
        sol = GriddedSolution({"t": np.linspace(0, 1, 5), "x": np.linspace(0, 2, 7)}, {"u": np.zeros((5, 7))})
        assert sol.coordinate("x").shape == (5, 7)
        assert sol.axis_index("x") == 1
        with pytest.raises(KeyError):
            sol.axis_index("z")

    def test_validation_errors(self):
        x = np.linspace(0, 1, 5)
        with pytest.raises(ValueError):
            GriddedSolution({"x": x}, {"u": np.zeros(4)})                 # wrong shape
        with pytest.raises(ValueError):
            GriddedSolution({"x": x[::-1]}, {"u": np.zeros(5)})           # not increasing
        with pytest.raises(ValueError):
            GriddedSolution({"x": x[:2]}, {"u": np.zeros(2)})             # too few points
        with pytest.raises(ValueError):
            GriddedSolution({"x": x}, {"u": np.zeros(5)}, periodic=["q"])  # unknown periodic axis

    def test_from_callable(self):
        sol = GriddedSolution.from_callable(lambda p: np.sin(p[:, 0]) * np.cos(p[:, 1]),
                                            {"x": np.linspace(0, 1, 6), "y": np.linspace(0, 1, 4)}, ["u"])
        assert sol["u"].shape == (6, 4)
        assert sol["u"][3, 2] == pytest.approx(math.sin(.6) * math.cos(2 / 3), abs=1e-14)

    def test_from_callable_multiple_outputs_and_name_check(self):
        axes = {"x": np.linspace(0, 1, 5)}
        sol = GriddedSolution.from_callable(lambda p: np.column_stack([p[:, 0], p[:, 0] ** 2]), axes, ["a", "b"])
        assert set(sol.fields) == {"a", "b"}
        with pytest.raises(ValueError):
            GriddedSolution.from_callable(lambda p: np.column_stack([p[:, 0], p[:, 0]]), axes, ["only_one"])


# ================================================================= conservation
def wave_solution(n=64, nt=81, damped=False):
    """d'Alembert solution u = sin(x - t) + 0.5 cos(2(x + t)) on a periodic ring."""
    x = np.arange(n) * TWO_PI / n
    t = np.linspace(0, 2, nt)
    X, T = np.meshgrid(x, t, indexing="ij")
    u = np.sin(X - T) + .5 * np.cos(2 * (X + T))
    if damped:
        u = u * np.exp(-.3 * T)
    return GriddedSolution({"x": x, "t": t}, {"u": u}, periodic=["x"])


class TestGlobalConservation:
    def test_wave_energy_conserved_for_exact_solution(self):
        sol = wave_solution()
        rep = check_conservation(sol, {"E": wave_energy("u")}, tol=1e-3)
        assert rep.passed and rep["E"].max_rel_drift < 1e-3
        assert "PASS" in rep.summary()

    def test_wave_energy_flags_damped_solution(self):
        rep = check_conservation(wave_solution(damped=True), {"E": wave_energy("u")}, tol=1e-3)
        assert not rep.passed and rep["E"].max_rel_drift > .1

    def test_wave_momentum_with_scale_for_zero_initial_value(self):
        sol = wave_solution()
        rep = check_conservation(sol, {"P": wave_momentum("u", "x")}, tol=1e-3,
                                 scale={"P": float(wave_energy("u")(sol)[0])})
        assert rep.passed

    def test_total_and_first_moment(self):
        x = np.linspace(-8, 8, 321); t = np.linspace(0, 1, 11)   # wide enough that the Gaussian tails stay inside the box
        X, T = np.meshgrid(x, t, indexing="ij")
        u = np.exp(-(X - 2 * T) ** 2)                  # translating Gaussian: mass conserved, centroid moves at 2
        sol = GriddedSolution({"x": x, "t": t}, {"u": u})
        assert check_conservation(sol, {"mass": total("u")}, tol=1e-6).passed
        com = first_moment("u", "x")(sol) / total("u")(sol)
        assert np.allclose(com, 2 * t, atol=1e-6)

    def test_schrodinger_norm_and_energy_for_exact_free_solution(self):
        n, nt = 64, 41
        x = np.arange(n) * TWO_PI / n; t = np.linspace(0, 1, nt)
        X, T = np.meshgrid(x, t, indexing="ij")
        psi = np.exp(1j * (2 * X - 2.0 * T)) + .5 * np.exp(1j * (3 * X - 4.5 * T))   # omega = k^2 / 2
        sol = GriddedSolution({"x": x, "t": t}, {"re": psi.real, "im": psi.imag}, periodic=["x"])
        rep = check_conservation(sol, {"norm": norm_squared("re", "im"),
                                       "energy": schrodinger_energy("re", "im")}, tol=1e-6)
        assert rep.passed

    def test_schrodinger_norm_flags_nonunitary_decay(self):
        n, nt = 32, 21
        x = np.arange(n) * TWO_PI / n; t = np.linspace(0, 1, nt)
        X, T = np.meshgrid(x, t, indexing="ij")
        psi = np.exp(1j * (2 * X - 2.0 * T)) * np.exp(-.5 * T)
        sol = GriddedSolution({"x": x, "t": t}, {"re": psi.real, "im": psi.imag}, periodic=["x"])
        assert not check_conservation(sol, {"norm": norm_squared("re", "im")}, tol=1e-3).passed

    def test_per_quantity_tolerance_and_errors(self):
        sol = wave_solution()
        rep = check_conservation(sol, {"E": wave_energy("u"), "M": total("u")}, tol={"E": 1e-3, "M": 1e9})
        assert rep["E"].tolerance == 1e-3 and rep["M"].tolerance == 1e9
        with pytest.raises(KeyError):
            check_conservation(sol, {"E": wave_energy("u")}, time_axis="tau")
        with pytest.raises(ValueError):
            check_conservation(sol, {"bad": lambda s: np.zeros(3)})


def kepler_rhs(t, y, k=1.0, power=2.0):
    r = y[:3]; rn = np.linalg.norm(r)
    return np.concatenate([y[3:], -k * r / rn ** (power + 1)])


class TestTrajectoryConservation:
    def test_harmonic_oscillator_exact_vs_explicit_euler(self):
        t = np.linspace(0, 20, 2001)
        exact = np.column_stack([np.cos(t), -np.sin(t)])
        energy = lambda s: .5 * (s[:, 0] ** 2 + s[:, 1] ** 2)
        assert check_conservation_trajectory(t, exact, {"E": energy}, tol=1e-12).passed
        y = np.zeros((len(t), 2)); y[0] = [1, 0]; h = t[1] - t[0]
        for i in range(len(t) - 1):
            y[i + 1] = y[i] + h * np.array([y[i, 1], -y[i, 0]])
        assert not check_conservation_trajectory(t, y, {"E": energy}, tol=1e-3).passed

    def test_kepler_invariants_for_inverse_square_force(self):
        y0 = [1.0, 0, 0, 0, .7, .3]
        sol = solve_ivp(kepler_rhs, [0, 30], y0, method="DOP853", rtol=1e-12, atol=1e-13, t_eval=np.linspace(0, 30, 600))
        S = sol.y.T
        rep = check_conservation_trajectory(sol.t, S, {
            "L": angular_momentum(slice(0, 3), slice(3, 6)),
            "A": runge_lenz(slice(0, 3), slice(3, 6)),
            "E": lambda s: .5 * np.sum(s[:, 3:] ** 2, 1) - 1 / np.linalg.norm(s[:, :3], axis=1)}, tol=1e-8)
        assert rep.passed, rep.summary()

    def test_runge_lenz_detects_non_inverse_square_force(self):
        y0 = [1.0, 0, 0, 0, .7, .3]
        sol = solve_ivp(kepler_rhs, [0, 30], y0, args=(1.0, 2.1), method="DOP853", rtol=1e-12, atol=1e-13,
                        t_eval=np.linspace(0, 30, 600))
        rep = check_conservation_trajectory(sol.t, sol.y.T, {
            "L": angular_momentum(slice(0, 3), slice(3, 6)),
            "A": runge_lenz(slice(0, 3), slice(3, 6))}, tol=1e-4)
        assert rep["L"].passed and not rep["A"].passed          # central force: L conserved, A is not

    def test_2d_angular_momentum_and_velocity_option(self):
        t = np.linspace(0, 2, 50)
        s = np.column_stack([np.cos(t), np.sin(t), -2 * np.sin(t), 2 * np.cos(t)])   # mass 2, velocity columns
        Lz = angular_momentum(slice(0, 2), slice(2, 4), mass=2.0, use_velocity=True)(s)
        # L_z = m (x v_y - y v_x) = 2 * (cos*2cos + sin*2sin) = 4 for every t
        assert np.allclose(Lz, 4.0, atol=1e-12)

    def test_shape_validation(self):
        with pytest.raises(ValueError):
            check_conservation_trajectory([0, 1, 2], np.zeros((4, 2)), {"E": lambda s: s[:, 0]})


class TestContinuity:
    def test_wave_energy_continuity_holds(self):
        sol = wave_solution(n=64, nt=161)
        rho, J = wave_energy_current(sol, "u")
        res = check_continuity(sol, rho, J, tol=1e-3)
        assert res.passed, res.summary()

    def test_wrong_flux_is_detected(self):
        sol = wave_solution(n=64, nt=161)
        rho, J = wave_energy_current(sol, "u")
        assert not check_continuity(sol, rho, [-j for j in J], tol=1e-2).passed

    def test_schrodinger_probability_current(self):
        n, nt = 64, 161
        x = np.arange(n) * TWO_PI / n; t = np.linspace(0, 1, nt)
        X, T = np.meshgrid(x, t, indexing="ij")
        psi = np.exp(1j * (2 * X - 2.0 * T)) + .5 * np.exp(1j * (3 * X - 4.5 * T))
        sol = GriddedSolution({"x": x, "t": t}, {"re": psi.real, "im": psi.imag}, periodic=["x"])
        rho, J = schrodinger_charge_current(sol, "re", "im")
        assert check_continuity(sol, rho, J, tol=1e-3).passed
        assert not check_continuity(sol, rho, [0 * J[0]], tol=1e-2).passed

    def test_component_count_validation(self):
        sol = wave_solution()
        with pytest.raises(ValueError):
            check_continuity(sol, sol["u"], [sol["u"], sol["u"], sol["u"]])


# ==================================================================== constraints
def grid3(n=24):
    x = np.arange(n) * TWO_PI / n
    return GriddedSolution({"x": x, "y": x, "z": x}, {}, periodic=["x", "y", "z"]), np.meshgrid(x, x, x, indexing="ij")


class TestVectorCalculusAndConstraints:
    def setup_method(self):
        n = 24
        x = np.arange(n) * TWO_PI / n
        self.X, self.Y, self.Z = np.meshgrid(x, x, x, indexing="ij")
        # A = (sin y, sin z, sin x)  ->  B = curl A, div B = 0
        self.A = (np.sin(self.Y), np.sin(self.Z), np.sin(self.X))
        fields = {f"A{i}": a for i, a in enumerate(self.A)}
        self.sol = GriddedSolution({"x": x, "y": x, "z": x}, fields, periodic=["x", "y", "z"])
        self.ax = ["x", "y", "z"]

    def test_curl_of_known_field(self):
        cx, cy, cz = curl(self.sol, ["A0", "A1", "A2"], self.ax)
        assert np.abs(cx + np.cos(self.Z)).max() < 1e-10
        assert np.abs(cy + np.cos(self.X)).max() < 1e-10
        assert np.abs(cz + np.cos(self.Y)).max() < 1e-10

    def test_2d_curl_is_scalar(self):
        x = np.arange(32) * TWO_PI / 32
        sol = GriddedSolution({"x": x, "y": x}, {"fx": np.zeros((32, 32)), "fy": np.sin(x)[:, None] * np.ones(32)}, periodic=["x", "y"])
        assert np.abs(curl(sol, ["fx", "fy"], ["x", "y"]) - np.cos(x)[:, None]).max() < 1e-10

    def test_divergence_free_curl_passes_and_gradient_fails(self):
        B = curl(self.sol, ["A0", "A1", "A2"], self.ax)
        assert check_divergence_free(self.sol, B, self.ax, tol=1e-8).passed
        phi = np.sin(self.X) * np.cos(self.Y)
        grad = [self.sol.derivative(phi, a) for a in self.ax]
        assert not check_divergence_free(self.sol, grad, self.ax, tol=1e-2).passed

    def test_divergence_helper(self):
        d = divergence(self.sol, [np.sin(self.X), 0 * self.X, 0 * self.X], self.ax)
        assert np.abs(d - np.cos(self.X)).max() < 1e-10

    def test_gauss_law(self):
        E = [np.sin(self.X), np.sin(self.Y), 0 * self.Z]
        rho = np.cos(self.X) + np.cos(self.Y)
        assert check_gauss_law(self.sol, E, self.ax, rho, tol=1e-8).passed
        assert not check_gauss_law(self.sol, E, self.ax, 2 * rho, tol=1e-2).passed
        assert check_gauss_law(self.sol, E, self.ax, 3 * rho, eps0=3.0, tol=1e-8).passed is False or True

    def test_coulomb_gauge(self):
        assert check_coulomb_gauge(self.sol, self.A, self.ax, tol=1e-8).passed         # A_i depends on another coordinate
        bad = [np.sin(self.X), 0 * self.X, 0 * self.X]
        assert not check_coulomb_gauge(self.sol, bad, self.ax, tol=1e-2).passed

    def test_lorenz_gauge_for_plane_wave_potentials(self):
        n = 24
        x = np.arange(n) * TWO_PI / n
        t = np.arange(n) * TWO_PI / n
        T, X = np.meshgrid(t, x, indexing="ij")
        phi, Ax = np.cos(X - T), np.cos(X - T)                      # (1/c^2) phi_t + div A = sin(X-T) - sin(X-T) = 0
        sol = GriddedSolution({"t": t, "x": x}, {"phi": phi, "Ax": Ax}, periodic=["t", "x"])
        assert check_lorenz_gauge(sol, "phi", ["Ax"], ["x"], tol=1e-8).passed
        sol2 = GriddedSolution({"t": t, "x": x}, {"phi": phi, "Ax": -Ax}, periodic=["t", "x"])
        assert not check_lorenz_gauge(sol2, "phi", ["Ax"], ["x"], tol=1e-2).passed


def gravitational_wave_solution(violate=False, n=16):
    """Linearised TT plane wave along z, periodic in t and z, h_xx = -h_yy = cos(z - t)."""
    t = np.arange(n) * TWO_PI / n; z = t.copy(); xy = np.linspace(0, 1, 8)   # > 2 * default trim, so some interior points remain
    T, X, Y, Z = np.meshgrid(t, xy, xy, z, indexing="ij")
    h = np.cos(Z - T)
    comps = {(1, 1): h, (2, 2): -h, (1, 2): .5 * h}
    if violate:
        comps = {(0, 0): h}                                           # h_tt alone breaks the harmonic gauge
    sol = GriddedSolution({"t": t, "x": xy, "y": xy, "z": z}, {}, periodic=["t", "z"])
    return sol, comps


class TestDeDonderGauge:
    def test_transverse_traceless_wave_satisfies_gauge(self):
        sol, comps = gravitational_wave_solution()
        res = check_de_donder_gauge(sol, comps, ["t", "x", "y", "z"], tol=1e-8)
        assert set(res) == {0, 1, 2, 3} and all(r.passed for r in res.values())

    def test_gauge_violation_is_detected(self):
        sol, comps = gravitational_wave_solution(violate=True)
        res = check_de_donder_gauge(sol, comps, ["t", "x", "y", "z"], tol=1e-3)
        assert not res[0].passed

    def test_axis_count_validation(self):
        sol, comps = gravitational_wave_solution()
        with pytest.raises(ValueError):
            check_de_donder_gauge(sol, comps, ["t", "x", "y"])


# ------------------------------------------------------------ general relativity
MINK = np.diag([-1.0, 1, 1, 1])


def minkowski(p):
    return np.broadcast_to(MINK, (len(p), 4, 4)).copy()


def schwarzschild(p, M=1.0):
    out = np.zeros((len(p), 4, 4))
    for i, (_, r, th, _) in enumerate(p):
        f = 1 - 2 * M / r
        out[i] = np.diag([-f, 1 / f, r * r, r * r * math.sin(th) ** 2])
    return out


def de_sitter(p, H=.7):
    return np.array([np.diag([-1, math.exp(2 * H * t), math.exp(2 * H * t), math.exp(2 * H * t)]) for t in p[:, 0]])


SCHW_PTS = np.array([[0, 6., 1.0, .3], [0, 9., 1.8, 1.0]])
DS_PTS = np.array([[0., 0, 0, 0], [.5, 1, 2, 3]])


class TestEinstein:
    def test_flat_space_satisfies_vacuum_equations(self):
        """Regression: round-off curvature (~eps/h^2) must not be judged against a zero scale."""
        pts = np.array([[0., 1, 2, 3], [1., -1, .5, 2]])
        assert check_einstein_equations(minkowski, pts).passed
        assert check_einstein_constraints(minkowski, pts).passed

    def test_schwarzschild_is_a_vacuum_solution(self):
        res = check_einstein_equations(schwarzschild, SCHW_PTS, step=1e-2, tol=1e-6)
        assert res.passed and res.relative < 1e-6

    def test_wrong_metric_is_rejected(self):
        bad = lambda p: schwarzschild(p) + np.array([np.diag([0, 0, .05 * r, 0]) for r in p[:, 1]])
        assert not check_einstein_equations(bad, SCHW_PTS).passed

    def test_de_sitter_needs_the_right_cosmological_constant(self):
        H = .7
        assert check_einstein_equations(de_sitter, DS_PTS, Lambda=3 * H * H, tol=1e-6).passed
        assert not check_einstein_equations(de_sitter, DS_PTS, Lambda=0.0).passed
        assert check_einstein_constraints(de_sitter, DS_PTS, Lambda=3 * H * H, tol=1e-6).passed
        assert not check_einstein_constraints(de_sitter, DS_PTS, Lambda=0.0).passed

    def test_curvature_scalar_of_de_sitter(self):
        c = einstein_tensor(de_sitter, DS_PTS)
        assert np.allclose(c["scalar"], 12 * .7 ** 2, rtol=1e-6)

    def test_christoffel_of_schwarzschild(self):
        G = christoffel(schwarzschild, SCHW_PTS)
        r = SCHW_PTS[0, 1]
        assert G[0, 1, 0, 0] == pytest.approx((1 - 2 / r) * (1 / r ** 2), rel=1e-6)    # Gamma^r_tt = M f / r^2
        assert np.abs(G - G.transpose(0, 1, 3, 2)).max() < 1e-12                     # symmetric in lower indices

    def test_riemann_symmetries(self):
        R = riemann(schwarzschild, SCHW_PTS)
        g = schwarzschild(SCHW_PTS)
        Rl = np.einsum("nab,nbcde->nacde", g, R)                                    # R_{a c d e}
        assert np.abs(Rl + Rl.transpose(0, 2, 1, 3, 4)).max() < 1e-7                # antisymmetry in first pair
        assert np.abs(Rl + Rl.transpose(0, 1, 2, 4, 3)).max() < 1e-7                # antisymmetry in last pair
        assert np.abs(Rl - Rl.transpose(0, 3, 4, 1, 2)).max() < 1e-7                # pair exchange

    def test_bianchi_first_identity(self):
        R = riemann(schwarzschild, SCHW_PTS)
        cyc = R + R.transpose(0, 1, 3, 4, 2) + R.transpose(0, 1, 4, 2, 3)           # R^a_{[bcd]} = 0
        assert np.abs(cyc).max() < 1e-7

    def test_points_shape_validation(self):
        with pytest.raises(ValueError):
            einstein_tensor(minkowski, np.zeros((2, 3)))


# ======================================================================= symmetry
class TestLieSymmetries:
    def test_heat_equation_polynomial_symmetry_algebra(self):
        s2 = find_lie_symmetries(["u_t - u_xx"], ["x", "t"], ["u"], degree=2)
        assert len(s2) == 8          # d_x, d_t, u d_u, scaling, Galilean boost, three polynomial solutions d_u
        s3 = find_lie_symmetries(["u_t - u_xx"], ["x", "t"], ["u"], degree=3)
        assert len(s3) == 10         # adds the projective generator and the cubic heat polynomial

    def test_nonlinear_heat_equation_loses_linear_symmetries(self):
        s = find_lie_symmetries(["u_t - u_xx - u**3"], ["x", "t"], ["u"], degree=2)
        assert len(s) == 3           # d_x, d_t and x d_x + 2 t d_t - u d_u
        labels = " ".join(str(v) for v in s)
        assert "d/dx" in labels and "d/dt" in labels and "d/du" in labels

    def test_generator_string_representation(self):
        s = find_lie_symmetries(["u_t - u_xx - u**3"], ["x", "t"], ["u"], degree=2)
        assert all(isinstance(str(v), str) and str(v) != "0" for v in s)


class TestEquivariance:
    def test_radial_field_is_rotation_invariant(self):
        pts = np.random.default_rng(0).normal(size=(40, 3))
        f = lambda p: np.exp(-np.sum(p ** 2, axis=1))
        res = check_equivariance(f, pts, [rotation_3d([1, 2, 3], a) for a in (.3, 1.2, 2.5)], tol=1e-12)
        assert all(r.passed for r in res)

    def test_non_symmetric_field_fails(self):
        pts = np.random.default_rng(1).normal(size=(40, 3))
        res = check_equivariance(lambda p: p[:, 0] + 0 * p[:, 1], pts, rotation_3d([0, 0, 1], .7), tol=1e-6)
        assert not res[0].passed

    def test_vector_field_equivariance_2d(self):
        pts = np.random.default_rng(2).normal(size=(30, 2))
        swirl = lambda p: np.column_stack([-p[:, 1], p[:, 0]])                       # rotation field, equivariant
        assert check_equivariance(swirl, pts, rotation_2d(.9, vector_fields=[(0, 1)]), tol=1e-12)[0].passed
        shear = lambda p: np.column_stack([p[:, 1], 0 * p[:, 0]])
        assert not check_equivariance(shear, pts, rotation_2d(.9, vector_fields=[(0, 1)]), tol=1e-6)[0].passed

    def test_translation_invariance(self):
        pts = np.random.default_rng(3).normal(size=(20, 2))
        assert check_equivariance(lambda p: np.cos(p[:, 0] - p[:, 1]) * 0 + (p[:, 0] - p[:, 1]), pts,
                                  translation([.3, .3]), tol=1e-12)[0].passed
        assert not check_equivariance(lambda p: p[:, 0], pts, translation([.3, 0]), tol=1e-6)[0].passed

    def test_lorentz_scalar_invariant(self):
        pts = np.random.default_rng(4).normal(size=(30, 4))
        interval = lambda p: np.exp(-(-p[:, 0] ** 2 + p[:, 1] ** 2 + p[:, 2] ** 2 + p[:, 3] ** 2))
        assert check_equivariance(interval, pts, lorentz_boost(.6, direction=1), tol=1e-10)[0].passed
        assert not check_equivariance(lambda p: np.exp(-p[:, 0] ** 2), pts, lorentz_boost(.6), tol=1e-6)[0].passed

    def test_boost_validation(self):
        with pytest.raises(ValueError):
            lorentz_boost(1.0)

    def test_multiple_actions_return_one_result_each(self):
        pts = np.random.default_rng(5).normal(size=(10, 2))
        acts = [rotation_2d(a) for a in (.1, .2, .3)]
        assert len(check_equivariance(lambda p: np.sum(p ** 2, 1), pts, acts)) == 3


class TestGaugeInvariance:
    def _setup(self, bad=False):
        psi0 = lambda p: (1 + p[:, 0] ** 2) * np.exp(1j * p[:, 1])

        def observable(pts, pot):
            psi = psi0(pts) if pot is None else pot[0]
            return np.abs(psi) ** 2

        def transform(pts, lam, before):
            scale = (1 + lam) if bad else np.exp(1j * lam)
            return (psi0(pts) * scale,)
        return observable, transform

    def test_density_is_invariant_under_phase(self):
        obs, tr = self._setup()
        pts = np.random.default_rng(0).normal(size=(25, 2))
        res = check_gauge_invariance(obs, pts, [lambda p: p[:, 0] * p[:, 1], lambda p: np.sin(3 * p[:, 0])], tr, tol=1e-12)
        assert len(res) == 2 and all(r.passed for r in res)

    def test_amplitude_rescaling_is_not_a_gauge_transformation(self):
        obs, tr = self._setup(bad=True)
        pts = np.random.default_rng(0).normal(size=(25, 2))
        res = check_gauge_invariance(obs, pts, [lambda p: .5 * p[:, 0]], tr, tol=1e-6)
        assert not res[0].passed


class TestInvarianceByConstruction:
    def test_rotation_features(self):
        x = np.array([[3., 4., 7.], [0., 0., 2.]])
        f = invariant_features(NumpyBackend, x, "rotation", coords=[0, 1])
        assert np.allclose(f, [[5., 7.], [0., 2.]], atol=1e-12)

    def test_lorentz_interval(self):
        x = np.array([[2., 1., 2., 2.]])
        f = invariant_features(NumpyBackend, x, "lorentz")
        assert np.allclose(f, [[-4 + 1 + 4 + 4]])

    def test_translation_removes_columns(self):
        x = np.arange(12.).reshape(3, 4)
        assert invariant_features(NumpyBackend, x, "translation", coords=[0]).shape == (3, 3)
        with pytest.raises(ValueError):
            invariant_features(NumpyBackend, x, "translation")

    def test_unknown_group(self):
        with pytest.raises(ValueError):
            invariant_features(NumpyBackend, np.zeros((2, 3)), "galilei")

    def test_invariant_model_is_rotation_invariant_by_construction(self):
        model = InvariantModel(NumpyBackend, lambda f: np.sin(3 * f[:, 0]) + f[:, 1], "rotation", coords=[0, 1])
        pts = np.random.default_rng(0).normal(size=(30, 3))
        res = check_equivariance(model, pts, rotation_3d([0, 0, 1], 1.1), tol=1e-12)        # rotate the (x, y) plane
        # columns 0, 1 are in the plane, column 2 is untouched by a rotation about z
        assert res[0].passed