"""tests/test_domains_tfposa.py

Tests for ``physresearch.domains.eqs_from_tfposa``: Euler-Lagrange equations, Noether currents, the numerical
stationarity check, Hamiltonian mechanics, variational integrators and the LaTeX-residual bridge.
"""
import numpy as np
import pytest

pytest.importorskip("sympy")
from physresearch.domains import eqs_from_tfposa as ta


class TestEulerLagrange:
    def test_known_equations(self):
        assert ta.named_action("sine_gordon").euler_lagrange().strings() == ["-u_tt + u_xx - sin(u) = 0"]
        assert ta.named_action("beam").euler_lagrange().strings() == ["-EI*w_xxxx - rho_A*w_tt = 0"]
        assert ta.named_action("pendulum").euler_lagrange().strings() == ["-g*l*m*sin(theta) - l**2*m*theta_tt = 0"]

    def test_kdv_potential_form_is_fourth_order(self):
        eq = ta.named_action("kdv").euler_lagrange()
        assert eq.order == 4 and eq.strings() == ["-6*phi_x*phi_xx - phi_xt - phi_xxxx = 0"]

    def test_unknown_names_and_parameters(self):
        with pytest.raises(KeyError):
            ta.named_action("nope")
        with pytest.raises(TypeError):
            ta.named_action("klein_gordon", mass=1.0)

    def test_dispersion_from_action(self):
        om = ta.named_action("klein_gordon").euler_lagrange().dispersion().omega
        assert sorted(str(o) for o in om) == ["-sqrt(k**2 + m**2)", "sqrt(k**2 + m**2)"]


class TestStationarity:
    def test_solutions_are_stationary_and_wrong_ones_are_not(self):
        kg = ta.named_action("klein_gordon", m=1.3)
        w = np.sqrt(1.3 ** 2 + 0.7 ** 2)
        good = kg.check_stationary({"u": f"cos(0.7*x - {w}*t)"}, [(0, 2), (0, 2)])
        bad = kg.check_stationary({"u": "cos(0.7*x - 1.0*t)"}, [(0, 2), (0, 2)])
        assert good.stationary(1e-10) and not bad.stationary(1e-3)

    def test_sine_gordon_kink_and_scherk_surface(self):
        v = 0.4
        g = 1 / np.sqrt(1 - v * v)
        r = ta.named_action("sine_gordon").check_stationary({"u": f"4*atan(exp({g}*(x-{v}*t)))"},
                                                            [(-3, 3), (0, 2)], n=48)
        assert r.stationary(1e-10)
        r = ta.named_action("minimal_surface").check_stationary({"u": "log(cos(y)/cos(x))"},
                                                                [(-.9, .9), (-.9, .9)], n=40)
        assert r.stationary(1e-10)


class TestNoether:
    def test_energy_density_and_identity(self):
        kg = ta.named_action("klein_gordon")
        for c in kg.coords:
            assert kg.translation(c).identity_defect() == 0
        u = kg._ffun["u"]
        m = [s for s in kg.L.free_symbols if s.name == "m"][0]
        x, t = kg._csym["x"], kg._csym["t"]
        import sympy as sp
        want = m ** 2 * u ** 2 / 2 + sp.diff(u, t) ** 2 / 2 + sp.diff(u, x) ** 2 / 2
        assert sp.simplify(kg.energy_density() - want) == 0

    def test_conservation_only_on_shell(self):
        kg = ta.named_action("klein_gordon")
        cur = kg.translation("t")
        w = np.sqrt(1.49)
        pt = {kg._csym["x"]: .3, kg._csym["t"]: .2}
        assert abs(float(cur.on_shell({"u": f"cos(0.7*x-{w}*t)"}, {"m": 1.0}).subs(pt))) < 1e-12
        assert cur.on_shell({"u": "cos(0.7*x-1.0*t)"}, {"m": 1.0}) != 0

    def test_u1_charge_density_and_rejections(self):
        nls = ta.named_action("nls")
        J = nls.u1_current("psi", "psibar")
        assert J.identity_defect() == 0 and str(J.density()) == "-psi(x, t)*psibar(x, t)"
        with pytest.raises(ValueError):
            nls.noether({"psi": "psi", "psibar": "psibar"})             # a scaling, not a symmetry
        with pytest.raises(ValueError):
            ta.ActionPrinciple("u_t**2/2 - x*u**2/2", ["u"], ["x", "t"]).translation("x")


class TestRealFields:
    def test_nls_soliton(self):
        real = ta.to_real_fields(ta._ACTIONS["nls"]["L"], [("psi", "psibar")], [("u", "v")],
                                 ["psi", "psibar"], ("x", "t"), {"g": 1.0})
        a = 1.3
        sol = {"u": f"{a}/cosh({a}*x)*cos({a*a/2}*t)", "v": f"{a}/cosh({a}*x)*sin({a*a/2}*t)"}
        assert real.check_stationary(sol, [(-4, 4), (0, 2)], n=64).stationary(1e-7)
        assert real.euler_lagrange().residual_norm(sol, bounds=[(-3, 3), (0, 2)]) < 1e-12

    def test_non_real_lagrangian_rejected(self):
        with pytest.raises(ValueError):
            ta.to_real_fields("I*psi*psibar", [("psi", "psibar")], [("u", "v")], ["psi", "psibar"], ("x", "t"))


class TestMechanics:
    def test_hamiltonian_and_brackets(self):
        H = ta.named_action("harmonic_oscillator", m=2.0, k=8.0).hamiltonian()
        s = H.simulate([1.0, 0.0], (0, np.pi), t_eval=[np.pi])             # omega = 2: one full period
        assert abs(s.y[0, -1] - 1.0) < 1e-9
        assert H.poisson_bracket(H.q[0], H.p[0]) == 1 and H.poisson_bracket(H.H, H.H) == 0

    def test_singular_legendre_map_rejected(self):
        with pytest.raises(NotImplementedError):
            ta.ActionPrinciple("q_t*q", ["q"], ["t"]).hamiltonian()

    def test_variational_integrator_order_and_energy(self):
        pe = ta.named_action("pendulum", g=1.0)
        ref = pe.hamiltonian()
        errs = []
        for h in (0.1, 0.05):
            tr = ta.variational_integrator(pe, [1.0], [0.0], h, int(round(20 / h)))
            r = ref.simulate([1.0, 0.0], (0, 20), t_eval=tr.t, params={"g": 1.0})
            errs.append(np.abs(tr.q[:, 0] - r.y[0]).max())
            assert np.ptp(tr.energy) < 3e-4
        assert errs[0] / errs[1] == pytest.approx(4.0, rel=0.15)           # second order

    def test_kepler_angular_momentum_is_exact(self):
        tr = ta.variational_integrator(ta.named_action("kepler"), [1, 0], [0, 1.1], 0.01, 5000, scheme="trapezoid")
        L = tr.q[:, 0] * tr.p[:, 1] - tr.q[:, 1] * tr.p[:, 0]
        assert np.ptp(L) < 1e-10                                           # discrete Noether theorem


class TestBridge:
    def test_missing_parameter_value(self):
        eq = ta.euler_lagrange("u_t**2/2 - c**2*u_x**2/2", ["u"], ["x", "t"])
        with pytest.raises(KeyError):
            eq.register("tfposa_missing")

    def test_compiles_and_solves_with_jax(self):
        jax = pytest.importorskip("jax")
        jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp
        from physresearch.backends.jax_backend import JAXBackend
        res = ta.named_action("sine_gordon").euler_lagrange().residual(JAXBackend())
        v, g = 0.4, 1 / np.sqrt(1 - 0.16)
        kink = lambda X: (4 * jnp.arctan(jnp.exp(g * (X[..., 0] - v * X[..., 1]))))[..., None]
        pts = jnp.asarray(np.random.default_rng(0).uniform(-1, 1, (16, 2)))
        assert float(jnp.abs(res(kink, pts)).max()) < 1e-12