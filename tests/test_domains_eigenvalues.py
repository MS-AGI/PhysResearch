"""tests/test_domains_eigenvalues.py

Tests for ``physresearch.domains.eigenvalues``: grid eigenproblems on arbitrary SDF geometry, Bloch band structure
(electrons, photons, phonons), Floquet multipliers, linear stability, symbolic dispersion relations,
Orr-Sommerfeld, scattering, resonances and black-hole quasi-normal modes.

Oracles are closed forms: Bessel zeros, Mathieu characteristic values, the quarter-wave-stack gap ratio, Lorenz
fixed-point eigenvalues, Orszag's critical Reynolds number, the Poschl-Teller quasi-normal frequencies and the
Leaver Schwarzschild modes.
"""
import math

import numpy as np
import pytest
from scipy import special
from scipy.special import jn_zeros

pytest.importorskip("sympy")

from physresearch import ball
from physresearch.domains import eigenvalues as ev


# ============================================================================ grid problems
class TestGridProblems:
    def test_disk_dirichlet_levels(self):
        r = ev.helmholtz(ball([0.13, 0.07], 1.0), n_modes=6, n=100)
        exact = sorted(list(jn_zeros(0, 2) ** 2) + list(jn_zeros(1, 2) ** 2) * 2 + list(jn_zeros(2, 1) ** 2) * 2)
        assert np.abs(r.values - exact[:6]).max() / exact[5] < 2e-3
        assert r.degeneracies(rtol=2e-3)[:3] == [[0], [1, 2], [3, 4]]

    def test_second_order_convergence_on_a_shifted_disk(self):
        exact = jn_zeros(0, 1)[0] ** 2
        err = [abs(ev.helmholtz(ball([0.13, 0.07], 1.0), n_modes=1, h=h).values[0] - exact) for h in (0.05, 0.025)]
        assert err[0] / err[1] == pytest.approx(4.0, rel=0.25)

    def test_box_neumann_and_periodic(self):
        rn = ev.helmholtz([(0, np.pi)] * 2, bc="neumann", n_modes=6, n=60)
        assert np.abs(rn.values - [0, 1, 1, 2, 4, 4]).max() < 5e-3
        rp = ev.helmholtz([(0, 2 * np.pi)], bc="periodic", n_modes=5, n=64)
        assert np.abs(rp.values - [0, 1, 1, 4, 4]).max() < 2e-2

    def test_three_dimensional_degeneracy_is_complete(self):
        """Regression: n_modes=4 on a cube used to return [3, 6, 6, 9] (one copy of the triple level lost)."""
        r = ev.helmholtz([(0, np.pi)] * 3, n=12, n_modes=4)
        assert np.abs(r.values[1:] - r.values[1]).max() < 1e-8
        assert r.values[1] == pytest.approx(5.913, abs=1e-3)

    def test_schrodinger_scaling_and_potential(self):
        r = ev.schrodinger([(-6, 6)], lambda X: 0.5 * X[:, 0] ** 2, n_states=4, n=400)
        assert np.abs(r.values - [0.5, 1.5, 2.5, 3.5]).max() < 5e-3

    def test_sdf_domain_rejects_neumann(self):
        with pytest.raises(ValueError):
            ev.helmholtz(ball([0, 0], 1.0), bc="neumann")


# ============================================================================ lattices and bands
class TestLattices:
    def test_reciprocal_relation(self):
        for kind in ("square", "hexagonal", "fcc", "bcc"):
            L = ev.lattice(kind)
            assert np.abs(L.vectors @ L.reciprocal.T - 2 * np.pi * np.eye(L.dim)).max() < 1e-12

    def test_hexagonal_special_points(self):
        h = ev.lattice("hexagonal", a=1.0)
        assert np.linalg.norm(h.point("K")) == pytest.approx(4 * np.pi / 3, rel=1e-12)
        assert np.linalg.norm(h.point("M")) == pytest.approx(2 * np.pi / math.sqrt(3), rel=1e-12)

    def test_cubic_point_distances(self):
        f = ev.lattice("fcc")
        assert np.linalg.norm(f.point("X")) / np.pi == pytest.approx(2.0)
        assert np.linalg.norm(f.point("L")) / np.pi == pytest.approx(math.sqrt(3))

    def test_path_samples_labels_and_length(self):
        p = ev.bz_path(ev.lattice("square"), "G-X-M-G", 80)
        assert p.labels == ["Γ", "X", "M", "Γ"] and len(p) >= 80 - 3
        assert p.distance[-1] == pytest.approx(np.pi * (1 + 1 + math.sqrt(2)), rel=1e-12)


class TestBands:
    def test_mathieu_characteristic_values(self):
        q = 1.5
        bs = ev.schrodinger_bands(ev.lattice("chain", a=np.pi), lambda x: 2 * q * np.cos(2 * x[:, 0]),
                                  np.array([[0.0]]), hbar=1, mass=0.5, n_bands=5, N=20)
        exact = [special.mathieu_a(0, q), special.mathieu_b(2, q), special.mathieu_a(2, q),
                 special.mathieu_b(4, q), special.mathieu_a(4, q)]
        assert np.abs(bs.values[0] - exact).max() < 1e-9

    def test_empty_hexagonal_lattice_dirac_degeneracy(self):
        hx = ev.lattice("hexagonal", a=1.0)
        b = ev.bloch_bands(hx, hx.point("K")[None, :], a=1.0, n_bands=3, N=4)
        assert np.abs(b.values[0] - (4 * np.pi / 3) ** 2).max() < 1e-9     # |K|^2: triple degeneracy

    def test_quarter_wave_stack_gap(self):
        n1, n2 = 1.0, 3.0
        d1, d2 = 1 / (4 * n1), 1 / (4 * n2)
        a = d1 + d2
        lat = ev.lattice("chain", a=a)
        eps = lambda x: np.where((x[:, 0] % a) < d1, n1 ** 2, n2 ** 2)
        g = ev.photonic_bands(lat, eps, ev.bz_path(lat, "G-X", 30), n_bands=3, N=150).gaps()[0]
        assert g["ratio"] == pytest.approx(4 / np.pi * np.arcsin((n2 - n1) / (n1 + n2)), abs=1e-4)

    def test_tm_gap_of_rods_in_air_and_no_te_gap(self):
        sq = ev.lattice("square", a=1.0)
        epsr = lambda x: np.where(np.hypot(((x[:, 0] + .5) % 1) - .5, ((x[:, 1] + .5) % 1) - .5) < 0.2, 8.9, 1.0)
        path = ev.bz_path(sq, "G-X-M-G", 30)
        tm = ev.photonic_bands(sq, epsr, path, polarization="TM", n_bands=4, N=6).gaps()
        assert len(tm) == 1 and tm[0]["band"] == 0 and 0.30 < tm[0]["ratio"] < 0.33
        assert ev.photonic_bands(sq, epsr, path, polarization="TE", n_bands=4, N=6).gaps() == []

    def test_3d_photonic_is_refused(self):
        with pytest.raises(NotImplementedError):
            ev.photonic_bands(ev.lattice("cubic"), 1.0, np.zeros((1, 3)))


# ============================================================================ Floquet
class TestFloquet:
    def test_mathieu_stability_boundary(self):
        q = 1.0
        a0 = special.mathieu_a(0, q)
        A = lambda a: (lambda t: np.array([[0, 1], [-(a - 2 * q * np.cos(2 * t)), 0]]))
        edge = ev.floquet_multipliers(A=A(a0), period=np.pi)
        assert np.linalg.det(edge.monodromy) == pytest.approx(1.0, abs=1e-8)       # Liouville / Abel
        assert abs(abs(edge.multipliers[0]) - 1) < 1e-4
        assert ev.floquet_multipliers(A=A(a0 - 0.3), period=np.pi).stable is False   # below a_0: unstable
        assert ev.floquet_multipliers(A=A(a0 + 0.15), period=np.pi).stable is True   # a_0 < a < b_1: stable band
        assert ev.floquet_multipliers(A=A(0.0), period=np.pi).stable is False        # b_1 < a < a_1: first tongue

    def test_nonlinear_orbit_has_a_trivial_multiplier(self):
        # harmonic oscillator orbit of period 2 pi: both multipliers are exactly 1
        fr = ev.floquet_multipliers(lambda t, y: [y[1], -y[0]], 2 * np.pi, [1.0, 0.0])
        assert np.abs(fr.multipliers - 1).max() < 1e-8 and fr.trivial_index is not None


# ============================================================================ stability and dispersion
class TestLinearStability:
    sig, rho, beta = 10.0, 28.0, 8 / 3

    def f(self, x):
        return np.array([self.sig * (x[1] - x[0]), x[0] * (self.rho - x[2]) - x[1], x[0] * x[1] - self.beta * x[2]])

    def test_lorenz_origin(self):
        r = ev.linear_stability(self.f, [0, 0, 0])
        top = (-(self.sig + 1) + np.sqrt((self.sig - 1) ** 2 + 4 * self.sig * self.rho)) / 2
        assert r.max_growth == pytest.approx(top, rel=1e-8) and not r.stable and r.n_unstable == 1

    def test_lorenz_wings_are_a_spiral_saddle(self):
        C = math.sqrt(self.beta * (self.rho - 1))
        r = ev.linear_stability(self.f, [C, C, self.rho - 1])
        assert r.eigenvalues[0].real == pytest.approx(0.09395562, abs=1e-6) and abs(r.eigenvalues[0].imag) > 10

    def test_classification_of_planar_points(self):
        assert "saddle" in ev.linear_stability(lambda x: [x[0], -x[1]], [0, 0]).classification
        assert "center" in ev.linear_stability(lambda x: [x[1], -x[0]], [0, 0]).classification
        assert "stable focus" in ev.linear_stability(lambda x: [-x[0] + x[1], -x[0] - x[1]], [0, 0]).classification

    def test_non_fixed_point_is_rejected(self):
        with pytest.raises(ValueError):
            ev.linear_stability(lambda x: [x[0] - 1.0], [0.0])


class TestDispersion:
    def test_wave_and_dispersive_equations(self):
        s = lambda e: sorted(str(o) for o in e.omega)
        assert s(ev.dispersion_relation("u_tt = c**2*u_xx")) == ["-c*k", "c*k"]
        assert s(ev.dispersion_relation("u_t + u_xxx")) == ["-k**3"]
        assert s(ev.dispersion_relation("u_t = D*u_xx")) == ["-I*D*k**2"]

    def test_acoustic_system_and_burgers_about_a_base_state(self):
        dr = ev.dispersion_relation(["rho_t + rho0*v_x", "v_t + c**2/rho0*rho_x"], ["rho", "v"])
        assert sorted(str(o) for o in dr.omega) == ["-c*k", "c*k"]
        b = ev.dispersion_relation("u_t + u*u_x = nu*u_xx", base={"u": "U0"})
        assert str(b.omega[0]) == "k*(U0 - I*k*nu)"

    def test_unstable_band_of_a_reaction_diffusion_like_operator(self):
        dr = ev.dispersion_relation("u_t = u_xx*(-1) - u_xxxx + 0.5*u")        # Swift-Hohenberg-type
        lo, hi = dr.unstable_range(np.linspace(0, 2, 401))
        assert lo == 0.0 and hi == pytest.approx(1.165, abs=0.01)

    def test_group_velocity_of_free_schrodinger(self):
        dr = ev.dispersion_relation("I*u_t + u_xx/2")
        assert np.allclose(dr.group_velocity(np.array([1.0, 2.0])).ravel(), [1.0, 2.0])

    def test_numeric_symbol_matches_symbolic(self):
        # u_t = -u_xxxx -> L(k) = -k^4 ; omega = i L
        w = ev.dispersion_numeric(lambda k: [[-k ** 4]], np.array([0.5, 1.0]))
        assert np.allclose(w[:, 0], 1j * np.array([-0.0625, -1.0]))


class TestOrrSommerfeld:
    def test_orszag_benchmark(self):
        c = ev.orr_sommerfeld(1.0, 1e4).values[0]
        assert c.real == pytest.approx(0.23752649, abs=1e-8) and c.imag == pytest.approx(0.00373967, abs=1e-8)

    def test_critical_reynolds_of_plane_poiseuille(self):
        r = ev.critical_reynolds()
        assert r["Re_c"] == pytest.approx(5772.22, abs=0.05) and r["alpha_c"] == pytest.approx(1.0205, abs=1e-3)

    def test_stable_below_critical(self):
        assert ev.orr_sommerfeld(1.0, 3000.0, n_eigs=1).values[0].imag < 0


# ============================================================================ scattering and resonances
class TestScattering:
    def test_rectangular_barrier_transmission(self):
        V0, a, E = 1.0, 1.0, 0.5
        s = ev.smatrix_1d(lambda x: V0 if 0 <= x <= a else 0.0, E, (-0.5, a + 0.5), mass=0.5, hbar=1.0)
        kappa = math.sqrt(V0 - E)
        exact = 1 / (1 + V0 ** 2 * math.sinh(kappa * a) ** 2 / (4 * E * (V0 - E)))
        assert s.T == pytest.approx(exact, abs=1e-6) and s.unitarity_error < 1e-8

    def test_unitarity_and_reciprocity(self):
        s = ev.smatrix_1d(lambda x: 2.0 * math.exp(-x * x), 1.3, (-6, 6))
        assert s.T + s.R == pytest.approx(1.0, abs=1e-8) and s.t == pytest.approx(s.t_prime, abs=1e-8)

    def test_transmission_resonance_of_a_square_well(self):
        # for a well of depth V0 and width L the transmission is exactly 1 when k' L = n pi
        V0, L = 4.0, 2.0
        n = 2
        E = V0 + (n * math.pi / L) ** 2 / (2 * 1.0)                 # hbar = m = 1: E - (-V0)... well is -V0
        Es = (n * math.pi / L) ** 2 / 2 - V0
        if Es > 0:
            s = ev.smatrix_1d(lambda x: -V0 if 0 <= x <= L else 0.0, Es, (-1, L + 1))
            assert s.T == pytest.approx(1.0, abs=1e-8)


class TestResonances:
    def test_poschl_teller_quasi_normal_modes(self):
        V0 = 2.0
        res = ev.resonances_complex_scaling(lambda z: V0 / np.cosh(z) ** 2, mode="wave",
                                            near=(1.32 - 0.5j) ** 2, k=8, n=2400)
        exact = ev.poschl_teller_qnm(V0)
        assert np.min(np.abs(res.omega - exact)) < 1e-3

    def test_poschl_teller_formula(self):
        assert ev.poschl_teller_qnm(2.0) == pytest.approx(math.sqrt(1.75) - 0.5j)
        with pytest.raises(ValueError):
            ev.poschl_teller_qnm(0.2)


class TestQuasiNormalModes:
    def test_schwarzschild_leaver_values(self):
        assert ev.schwarzschild_qnm(2, 0) == pytest.approx(0.37367168 - 0.08896232j, abs=1e-7)
        assert ev.schwarzschild_qnm(2, 1) == pytest.approx(0.34671100 - 0.27391488j, abs=1e-7)
        assert ev.schwarzschild_qnm(3, 0) == pytest.approx(0.59944329 - 0.09270305j, abs=1e-7)
        assert ev.schwarzschild_qnm(2, 0, s=0) == pytest.approx(0.48364387 - 0.09675877j, abs=1e-7)

    def test_wkb_converges_toward_leaver(self):
        V, r, f = ev.regge_wheeler_potential(2, 2, 1.0, symbolic=True)
        exact = ev.schwarzschild_qnm(2, 0)
        err = [abs(ev.qnm_wkb(V, variable=r, dr_dx=f, x0=3.3, order=o) - exact) for o in (1, 2, 3)]
        assert err[0] > err[1] > err[2] and err[2] < 2e-3

    def test_wkb_matches_poschl_teller(self):
        import sympy as sp
        x = sp.Symbol("x", real=True)
        exact = ev.poschl_teller_qnm(2.0)
        err = [abs(ev.qnm_wkb(2 / sp.cosh(x) ** 2, variable=x, x0=0.1, order=o) - exact) for o in (1, 3)]
        assert err[1] < err[0] and err[1] < 2e-3          # asymptotic series: third order is good, not exact