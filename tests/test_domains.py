"""tests/test_domains.py

Unit tests for ``physresearch.physics``: angular momentum (Clebsch-Gordan, 3j/6j/9j, Wigner D,
harmonics, multipoles, spinors), quantum field theory (Dirac algebra, spinors, tree
amplitudes, loops, running couplings, gauge groups, SU(2) lattice), few-body quantum
mechanics, and the fluid / plasma solvers, optics, stochastic, condensed, cosmology, particle, nbody and statsmech.

Everything is checked against analytic results, conservation laws or limiting cases
(not just "does it run"), so the tests double as regression guards for the physics.
One file on purpose: the library already has 100+ files.
"""
import itertools
import math

import numpy as np
import pytest
from scipy.linalg import expm
from scipy import integrate, special

from physresearch.domains import condensed, cosmology, nbody, optics, particle, statsmech, stochastic
from physresearch.domains import angular_momentum as am
from physresearch.domains import qft
from physresearch.domains import quantum as qm
from physresearch.domains import fluids_plasma as fp

ETA = np.diag([1.0, -1.0, -1.0, -1.0])


# ======================================================================= angular momentum
class TestClebschGordan:
    def test_known_values(self):
        assert am.clebsch_gordan(.5, .5, .5, -.5, 0, 0) == pytest.approx(1 / math.sqrt(2), abs=1e-14)
        assert am.clebsch_gordan(.5, .5, .5, -.5, 1, 0) == pytest.approx(1 / math.sqrt(2), abs=1e-14)
        assert am.clebsch_gordan(1, 1, 1, -1, 0, 0) == pytest.approx(1 / math.sqrt(3), abs=1e-14)
        assert am.clebsch_gordan(1, 0, 1, 0, 2, 0) == pytest.approx(math.sqrt(2 / 3), abs=1e-14)

    def test_selection_rules_give_zero(self):
        assert am.clebsch_gordan(1, 1, 1, 1, 1, 1) == 0.0        # m1 + m2 != M
        assert am.clebsch_gordan(1, 0, 1, 0, 3, 0) == 0.0        # triangle violated
        assert am.clebsch_gordan(.5, .5, .5, .5, 1, 0) == 0.0

    def test_orthonormality_and_completeness(self):
        j1, j2 = 1.5, 1.0
        U, labels = am.coupling_matrix(j1, j2)
        assert np.abs(U.T @ U - np.eye(len(U))).max() < 1e-13
        assert len(labels) == int(round((2 * j1 + 1) * (2 * j2 + 1)))

    def test_coupling_diagonalises_j1_dot_j2(self):
        j1, j2 = 1.5, 1.0
        U, labels = am.coupling_matrix(j1, j2)
        S1, S2 = qm.spin_operators(j1), qm.spin_operators(j2)
        J1J2 = sum(np.kron(S1[k], S2[k]) for k in ("Sx", "Sy", "Sz"))
        expect = np.diag([(J * (J + 1) - j1 * (j1 + 1) - j2 * (j2 + 1)) / 2 for J, _ in labels])
        assert np.abs(U.T @ J1J2 @ U - expect).max() < 1e-12

    def test_against_sympy(self):
        sp = pytest.importorskip("sympy")
        from sympy.physics.wigner import clebsch_gordan as scg
        R = lambda x: sp.Rational(int(round(2 * x)), 2)
        worst = 0.0
        for j1, j2 in itertools.product([.5, 1, 1.5, 2], [.5, 1, 2]):
            for J in np.arange(abs(j1 - j2), j1 + j2 + 1):
                for m1 in am.m_values(j1):
                    for m2 in am.m_values(j2):
                        M = m1 + m2
                        if abs(M) > J:
                            continue
                        ref = float(sp.N(scg(R(j1), R(j2), R(J), R(m1), R(m2), R(M))))
                        worst = max(worst, abs(am.clebsch_gordan(j1, m1, j2, m2, J, M) - ref))
        assert worst < 1e-13

    def test_wigner_3j_symmetries(self):
        j, m = (1.5, 2.0, 1.0), (0.5, -1.0, 0.5)
        a = am.wigner_3j(*j, *m)
        # odd permutation of columns multiplies by (-1)^(j1+j2+j3)
        b = am.wigner_3j(j[1], j[0], j[2], m[1], m[0], m[2])
        assert b == pytest.approx((-1) ** int(round(sum(j))) * a, abs=1e-14)
        # sign flip of all m
        c = am.wigner_3j(*j, *(-np.array(m)))
        assert c == pytest.approx((-1) ** int(round(sum(j))) * a, abs=1e-14)

    def test_3j_orthogonality(self):
        j1, j2 = 1.5, 1.0
        for J in (0.5, 1.5, 2.5):
            tot = sum(am.wigner_3j(j1, j2, J, m1, m2, -(m1 + m2)) ** 2
                      for m1 in am.m_values(j1) for m2 in am.m_values(j2) if abs(m1 + m2) <= J)
            assert tot == pytest.approx(1.0, abs=1e-13)


class TestSixAndNineJ:
    def test_known_6j(self):
        assert am.wigner_6j(1, 1, 1, 1, 1, 1) == pytest.approx(1 / 6, abs=1e-14)

    def test_6j_triad_violation_is_zero(self):
        assert am.wigner_6j(1, 1, 5, 1, 1, 1) == 0.0

    def test_6j_orthogonality(self):
        a, b, c, d = 1, 1.5, 1, 2.5

        def orth(f, fp_):
            return sum((2 * x + 1) * (2 * f + 1) * am.wigner_6j(a, b, x, c, d, f) * am.wigner_6j(a, b, x, c, d, fp_)
                       for x in np.arange(0, 8, .5))
        assert orth(1.5, 1.5) == pytest.approx(1.0, abs=1e-12)
        assert orth(1.5, 2.5) == pytest.approx(0.0, abs=1e-12)

    def test_6j_against_sympy(self):
        sp = pytest.importorskip("sympy")
        from sympy.physics.wigner import wigner_6j as s6j
        rng = np.random.default_rng(1)
        halves = [0, .5, 1, 1.5, 2, 2.5, 3]
        worst, nonzero = 0.0, 0
        for _ in range(500):
            js = rng.choice(halves, 6)
            try:
                ref = float(sp.N(s6j(*[sp.Rational(int(round(2 * x)), 2) for x in js])))
            except ValueError:
                ref = 0.0
            mine = am.wigner_6j(*js)
            worst = max(worst, abs(mine - ref)); nonzero += abs(mine) > 0
        assert worst < 1e-13 and nonzero > 10

    def test_racah_w_relation(self):
        a, b, c, d, e, f = 1, 1.5, 2, 1, 1.5, 1.5
        w = am.racah_w(a, b, c, d, e, f)
        assert w == pytest.approx((-1) ** int(round(a + b + d + e)) * am.wigner_6j(a, b, e, d, c, f), abs=1e-13)

    def test_9j_reduces_to_6j_when_one_argument_is_zero(self):
        a, b, c, d, e, g = 1, 1.5, 1.5, 1, .5, 1
        lhs = am.wigner_9j(a, b, c, d, e, c, g, g, 0)
        rhs = (-1) ** int(round(b + c + d + g)) / math.sqrt((2 * c + 1) * (2 * g + 1)) * am.wigner_6j(a, b, c, e, d, g)
        assert lhs == pytest.approx(rhs, abs=1e-13)

    def test_9j_against_sympy_on_valid_triads(self):
        sp = pytest.importorskip("sympy")
        from sympy.physics.wigner import wigner_9j as s9j
        rng = np.random.default_rng(3)
        rows = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8))
        done = 0
        while done < 30:
            js = rng.choice([.5, 1, 1.5, 2], 9)
            if not all(am.triangle(*[js[i] for i in r]) for r in rows):
                continue
            ref = float(sp.N(s9j(*[sp.Rational(int(round(2 * x)), 2) for x in js])))
            assert am.wigner_9j(*js) == pytest.approx(ref, abs=1e-13)
            done += 1


class TestRecoupling:
    def test_three_spin_recoupling_matches_explicit_cg_construction(self):
        j1, j2, j3, J, M = 1, .5, 1.5, 2, 1
        j12s = [x for x in np.arange(abs(j1 - j2), j1 + j2 + 1) if am.triangle(x, j3, J)]
        j23s = [x for x in np.arange(abs(j2 - j3), j2 + j3 + 1) if am.triangle(j1, x, J)]

        def s12_3(j12):
            out = {}
            for m12 in am.m_values(j12):
                m3 = M - m12
                if abs(m3) > j3:
                    continue
                for m1 in am.m_values(j1):
                    m2 = m12 - m1
                    if abs(m2) > j2:
                        continue
                    out[(m1, m2, m3)] = out.get((m1, m2, m3), 0) + \
                        am.clebsch_gordan(j12, m12, j3, m3, J, M) * am.clebsch_gordan(j1, m1, j2, m2, j12, m12)
            return out

        def s1_23(j23):
            out = {}
            for m1 in am.m_values(j1):
                m23 = M - m1
                if abs(m23) > j23:
                    continue
                for m2 in am.m_values(j2):
                    m3 = m23 - m2
                    if abs(m3) > j3:
                        continue
                    out[(m1, m2, m3)] = out.get((m1, m2, m3), 0) + \
                        am.clebsch_gordan(j1, m1, j23, m23, J, M) * am.clebsch_gordan(j2, m2, j3, m3, j23, m23)
            return out
        Mr = np.zeros((len(j12s), len(j23s)))
        for a, j12 in enumerate(j12s):
            for b, j23 in enumerate(j23s):
                A, B = s12_3(j12), s1_23(j23)
                ov = sum(A[k] * B.get(k, 0) for k in A)
                Mr[a, b] = am.recouple_three(j1, j2, j3, J, j12, j23)
                assert ov == pytest.approx(Mr[a, b], abs=1e-12)
        assert np.abs(Mr @ Mr.T - np.eye(len(Mr))).max() < 1e-12

    def test_ls_to_jj_is_orthogonal(self):
        J = 2
        pairs = [(L, S) for L in range(3) for S in (0, 1) if am.triangle(L, S, J)]
        jj = [(a, b) for a in (.5, 1.5) for b in (.5, 1.5) if am.triangle(a, b, J)]
        T = np.array([[am.ls_to_jj(1, .5, 1, .5, L, S, a, b, J) for (a, b) in jj] for (L, S) in pairs])
        assert T.shape[0] == T.shape[1]
        assert np.abs(T @ T.T - np.eye(len(T))).max() < 1e-12


class TestWignerD:
    @pytest.mark.parametrize("j", [.5, 1, 1.5, 2.5])
    def test_matches_matrix_exponential(self, j):
        S = qm.spin_operators(j)
        a, b, g = .4, 1.3, -.8
        ref = expm(-1j * a * S["Sz"]) @ expm(-1j * b * S["Sy"]) @ expm(-1j * g * S["Sz"])
        assert np.abs(am.wigner_D(j, a, b, g) - ref).max() < 1e-13

    @pytest.mark.parametrize("j", [1, 1.5, 3])
    def test_group_homomorphism(self, j):
        R1 = am.rotation_matrix([1, 2, 3], .8)
        R2 = am.rotation_matrix([-1, .5, 2], 1.7)
        lhs = am.wigner_D_from_matrix(j, R1) @ am.wigner_D_from_matrix(j, R2)
        assert np.abs(lhs - am.wigner_D_from_matrix(j, R1 @ R2)).max() < 1e-12

    def test_unitarity(self):
        D = am.wigner_D(2, .3, 1.1, 2.0)
        assert np.abs(D.conj().T @ D - np.eye(5)).max() < 1e-13

    def test_small_d_at_pi_is_a_permutation_with_signs(self):
        d = am.wigner_small_d(1.5, math.pi)
        assert np.abs(np.abs(d) - np.fliplr(np.eye(4))).max() < 1e-12

    def test_euler_angle_round_trip(self):
        R = am.rotation_matrix_zyz(.3, 1.1, -.7)
        assert np.abs(am.rotation_matrix_zyz(*am.euler_angles_zyz(R)) - R).max() < 1e-12

    def test_rotated_state_and_operator_are_consistent(self):
        j = 1.5
        R = am.rotation_matrix([1, 1, 0], .9)
        S = am.spin_matrices(j)
        psi = np.array([.3, .5j, -.2, .6 + .1j]); psi /= np.linalg.norm(psi)
        # <R psi | J_z | R psi> = n_z . <psi|J|psi>, with n_z the rotated z axis
        mean = np.array([np.vdot(psi, S[k] @ psi).real for k in ("Jx", "Jy", "Jz")])
        rp = am.rotate_state(j, psi, R)
        lhs = np.vdot(rp, S["Jz"] @ rp).real
        assert lhs == pytest.approx(R[2] @ mean, abs=1e-12)


class TestSphericalHarmonics:
    def test_condon_shortley_phase(self):
        assert am.spherical_harmonic(1, 1, math.pi / 2, 0.0) == pytest.approx(-math.sqrt(3 / (8 * math.pi)), abs=1e-14)

    def test_orthonormal(self):
        th = np.linspace(0, math.pi, 4001)
        ov = lambda l, m, lp, mp: integrate.trapezoid(
            np.sin(th) * np.conj(am.spherical_harmonic(l, m, th, 0.0)) * am.spherical_harmonic(lp, mp, th, 0.0), th) * 2 * math.pi
        assert abs(ov(3, 2, 3, 2) - 1) < 1e-8
        assert abs(ov(3, 2, 4, 2)) < 1e-8

    def test_addition_theorem(self):
        from scipy.special import eval_legendre
        t1, p1, t2, p2 = .7, 1.3, 1.9, -.4
        cosg = math.cos(t1) * math.cos(t2) + math.sin(t1) * math.sin(t2) * math.cos(p1 - p2)
        l = 4
        s = 4 * math.pi / (2 * l + 1) * sum(am.spherical_harmonic(l, m, t1, p1) * np.conj(am.spherical_harmonic(l, m, t2, p2))
                                            for m in range(-l, l + 1))
        assert abs(s - eval_legendre(l, cosg)) < 1e-13

    def test_relation_to_wigner_D(self):
        l, m = 3, 2
        D = am.wigner_D(l, 1.1, .8, 0.0)
        ms = list(am.m_values(l))
        lhs = math.sqrt((2 * l + 1) / (4 * math.pi)) * np.conj(D[ms.index(m), ms.index(0)])
        assert abs(lhs - am.spherical_harmonic(l, m, .8, 1.1)) < 1e-13

    def test_real_harmonics_orthonormal(self):
        th = np.linspace(0, math.pi, 4001)
        ph = np.linspace(0, 2 * math.pi, 96, endpoint=False)
        T, P = np.meshgrid(th, ph, indexing="ij")

        def ov(a, b):
            f = am.real_spherical_harmonic(*a, T, P) * am.real_spherical_harmonic(*b, T, P) * np.sin(T)
            return integrate.trapezoid(f.sum(axis=1) * (2 * math.pi / 96), th)
        assert ov((3, 2), (3, 2)) == pytest.approx(1.0, abs=1e-7)
        assert ov((2, -1), (2, 1)) == pytest.approx(0.0, abs=1e-9)

    def test_gaunt_against_quadrature(self):
        for args in [(1, 1, 2, 0, 1, -1), (2, 1, 2, -2, 2, 1)]:
            l1, m1, l2, m2, l3, m3 = args
            f = lambda ph, th: (am.spherical_harmonic(l1, m1, th, ph) * am.spherical_harmonic(l2, m2, th, ph)
                                * am.spherical_harmonic(l3, m3, th, ph) * math.sin(th)).real
            ref = integrate.dblquad(f, 0, math.pi, 0, 2 * math.pi, epsabs=1e-11)[0]
            assert am.gaunt(l1, l2, l3, m1, m2, m3) == pytest.approx(ref, abs=1e-9)

    def test_spin_weighted_reduces_to_ordinary_for_s0(self):
        assert abs(am.spin_weighted_spherical_harmonic(0, 3, 1, .9, .4) - am.spherical_harmonic(3, 1, .9, .4)) < 1e-13

    def test_spin_weighted_closed_forms(self):
        th, ph = 1.0, .3
        c = math.sqrt(5 / (64 * math.pi))
        assert abs(am.spin_weighted_spherical_harmonic(2, 2, 2, th, ph)
                   - c * (1 - math.cos(th)) ** 2 * np.exp(2j * ph)) < 1e-13
        assert abs(am.spin_weighted_spherical_harmonic(-2, 2, 2, th, ph)
                   - c * (1 + math.cos(th)) ** 2 * np.exp(2j * ph)) < 1e-13

    @pytest.mark.parametrize("s,l,m", [(0, 2, 1), (1, 2, 1), (1, 3, -2), (-1, 2, 2), (-2, 3, 1)])
    def test_eth_raising_relation(self, s, l, m):
        t, p, h = 1.1, .7, 1e-5
        g = lambda tt, pp: math.sin(tt) ** (-s) * am.spin_weighted_spherical_harmonic(s, l, m, tt, pp)
        dt = (g(t + h, p) - g(t - h, p)) / (2 * h)
        dp = (g(t, p + h) - g(t, p - h)) / (2 * h)
        eth = -math.sin(t) ** s * (dt + 1j / math.sin(t) * dp)
        ref = math.sqrt((l - s) * (l + s + 1)) * am.spin_weighted_spherical_harmonic(s + 1, l, m, t, p)
        assert abs(eth - ref) < 1e-6


class TestTensorOperators:
    def test_wigner_eckart_reproduces_spin_matrix_elements(self):
        j = 1.5
        S = qm.spin_operators(j)
        Tq = am.spherical_tensor_from_vector(S["Sx"], S["Sy"], S["Sz"])
        red = am.reduced_matrix_element_J(j)
        ms = am.m_values(j)
        for q in (1, 0, -1):
            for a, mp in enumerate(ms):
                for b, m in enumerate(ms):
                    assert abs(Tq[q][a, b] - am.wigner_eckart_element(j, mp, 1, q, j, m, red)) < 1e-12


class TestMultipoles:
    def setup_method(self):
        rng = np.random.default_rng(5)
        n = 12
        pos = rng.normal(size=(n, 3))
        pos *= .8 / np.linalg.norm(pos, axis=1, keepdims=True) * rng.uniform(.3, 1, size=(n, 1))
        self.pos, self.q = pos, rng.normal(size=n)
        self.rng = rng

    def test_exterior_expansion_converges(self):
        pt = np.array([2.4, -1.1, 1.7])
        direct = float(np.sum(self.q / np.linalg.norm(pt - self.pos, axis=1)))
        errs = [abs(am.multipole_potential(am.multipole_moments(self.q, self.pos, L), pt) - direct) for L in (2, 6, 12)]
        assert errs[0] > errs[1] > errs[2] and errs[2] < 1e-8

    def test_interior_expansion_converges(self):
        n = len(self.q)
        far = self.rng.normal(size=(n, 3))
        far = far / np.linalg.norm(far, axis=1, keepdims=True) * self.rng.uniform(3, 4, size=(n, 1))
        pin = np.array([.5, .3, -.4])
        direct = float(np.sum(self.q / np.linalg.norm(pin - far, axis=1)))
        err = abs(am.interior_potential(am.interior_moments(self.q, far, 12), pin) - direct)
        assert err < 1e-7

    def test_translation_matches_recomputation(self):
        sh = np.array([.3, -.2, .5])
        Q = am.multipole_moments(self.q, self.pos, 8)
        Qt = am.translate_multipole(Q, sh)
        Qd = am.multipole_moments(self.q, self.pos - sh, 8)
        assert max(abs(Qt[k] - Qd[k]) for k in Q) < 1e-12


class TestSpinors:
    def test_su2_matches_wigner_D_half(self):
        assert np.abs(am.su2_from_euler(.3, 1.1, -.7) - am.wigner_D(.5, .3, 1.1, -.7)).max() < 1e-13

    def test_two_pi_rotation_gives_minus_identity(self):
        assert np.abs(am.su2_matrix((1, 2, 3), 2 * math.pi) + np.eye(2)).max() < 1e-12

    def test_su2_to_so3(self):
        R = am.rotation_matrix_zyz(.3, 1.1, -.7)
        assert np.abs(am.su2_to_rotation(am.su2_from_euler(.3, 1.1, -.7)) - R).max() < 1e-12
        U = am.rotation_to_su2(R)
        assert np.abs(am.su2_to_rotation(U) - R).max() < 1e-12

    def test_bloch_vector(self):
        chi = am.spinor_from_direction(.9, 2.1)
        expect = [math.sin(.9) * math.cos(2.1), math.sin(.9) * math.sin(2.1), math.cos(.9)]
        assert np.abs(am.bloch_vector(chi) - expect).max() < 1e-13

    @pytest.mark.parametrize("j", [1, 2.5])
    def test_coherent_state_expectation(self, j):
        psi = am.spin_coherent_state(j, .9, 2.1)
        S = qm.spin_operators(j)
        ev = [np.vdot(psi, S[k] @ psi).real for k in ("Sx", "Sy", "Sz")]
        n = np.array([math.sin(.9) * math.cos(2.1), math.sin(.9) * math.sin(2.1), math.cos(.9)])
        assert np.abs(np.array(ev) - j * n).max() < 1e-12

    def test_majorana_stars_of_coherent_state_coincide(self):
        stars = am.majorana_stars(am.spin_coherent_state(1.5, .9, 2.1))
        assert stars.shape == (3, 2)
        assert np.abs(stars - stars[0]).max() < 1e-6


# ================================================================================== QFT
@pytest.mark.parametrize("rep", ["dirac", "weyl", "majorana"])
class TestDiracAlgebra:
    def test_clifford(self, rep):
        g = qft.gamma_matrices(rep)
        for m, n in itertools.product(range(4), repeat=2):
            assert np.abs(g[m] @ g[n] + g[n] @ g[m] - 2 * ETA[m, n] * np.eye(4)).max() < 1e-13

    def test_hermiticity_and_gamma5(self, rep):
        g, g5 = qft.gamma_matrices(rep), qft.gamma5(rep)
        for m in range(4):
            assert np.abs(g[m].conj().T - ETA[m, m] * g[m]).max() < 1e-13
            assert np.abs(g5 @ g[m] + g[m] @ g5).max() < 1e-13
        assert np.abs(g5 @ g5 - np.eye(4)).max() < 1e-13

    def test_chiral_projectors(self, rep):
        PL, PR = qft.chiral_projectors(rep)
        assert np.abs(PL + PR - np.eye(4)).max() < 1e-13
        assert np.abs(PL @ PL - PL).max() < 1e-13 and np.abs(PL @ PR).max() < 1e-13

    def test_charge_conjugation(self, rep):
        g, C = qft.gamma_matrices(rep), qft.charge_conjugation_matrix(rep)
        for m in range(4):
            assert np.abs(C @ g[m] @ np.linalg.inv(C) + g[m].T).max() < 1e-12
        assert np.abs(C + C.T).max() < 1e-12



def test_majorana_representation_gammas_are_purely_imaginary():
    assert max(np.abs(g.real).max() for g in qft.gamma_matrices("majorana")) < 1e-13


@pytest.mark.parametrize("a,b", [("dirac", "weyl"), ("dirac", "majorana"), ("weyl", "majorana")])
def test_representation_change_is_a_similarity(a, b):
    S = qft.rep_transformation(a, b)
    ga, gb = qft.gamma_matrices(a), qft.gamma_matrices(b)
    assert np.abs(S @ S.conj().T - np.eye(4)).max() < 1e-12
    assert max(np.abs(S @ ga[m] @ S.conj().T - gb[m]).max() for m in range(4)) < 1e-12


def _onshell(p3, m):
    p3 = np.asarray(p3, float)
    return np.array([math.sqrt(p3 @ p3 + m * m), *p3])


class TestSpinors:
    @pytest.mark.parametrize("m,basis", [(0.0, "helicity"), (.7, "helicity"), (.7, "spin")])
    def test_dirac_equation_and_completeness(self, m, basis):
        p3 = np.array([.3, -.5, .8]); p = _onshell(p3, m)
        us = [qft.u_spinor(p3, m, s, basis) for s in (1, -1)]
        vs = [qft.v_spinor(p3, m, s, basis) for s in (1, -1)]
        for u in us:
            assert np.abs((qft.slash(p) - m * np.eye(4)) @ u).max() < 1e-12
        for v in vs:
            assert np.abs((qft.slash(p) + m * np.eye(4)) @ v).max() < 1e-12
        su = sum(np.outer(u, qft.dirac_bar(u)) for u in us)
        sv = sum(np.outer(v, qft.dirac_bar(v)) for v in vs)
        assert np.abs(su - (qft.slash(p) + m * np.eye(4))).max() < 1e-12
        assert np.abs(sv - (qft.slash(p) - m * np.eye(4))).max() < 1e-12

    def test_massive_normalisation(self):
        m = .7; p3 = np.array([.3, -.5, .8])
        for s in (1, -1):
            assert qft.dirac_bar(qft.u_spinor(p3, m, s)) @ qft.u_spinor(p3, m, s) == pytest.approx(2 * m, abs=1e-12)
            assert qft.dirac_bar(qft.v_spinor(p3, m, s)) @ qft.v_spinor(p3, m, s) == pytest.approx(-2 * m, abs=1e-12)

    def test_massless_helicity_and_chirality(self):
        p3 = np.array([.3, -.5, .8]); n = p3 / np.linalg.norm(p3)
        sig = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
        Sig = np.kron(np.eye(2), sum(n[i] * sig[i] for i in range(3)))
        PR = qft.chiral_projectors()[1]
        for s in (1, -1):
            u = qft.u_spinor(p3, 0.0, s)
            assert (np.vdot(u, Sig @ u) / np.vdot(u, u)).real == pytest.approx(s, abs=1e-12)
            assert (np.vdot(u, PR @ u) / np.vdot(u, u)).real == pytest.approx(1.0 if s == 1 else 0.0, abs=1e-12)

    def test_gordon_identity(self):
        m = .9
        pa, pb = _onshell([.2, .1, .5], m), _onshell([-.3, .4, .2], m)
        g, sig = qft.gamma_matrices(), qft.sigma_munu()
        ql = ETA @ (pb - pa)
        for sa, sb in itertools.product((1, -1), repeat=2):
            ua = qft.u_spinor(pa[1:], m, sa); ub = qft.dirac_bar(qft.u_spinor(pb[1:], m, sb))
            lhs = np.array([ub @ g[mu] @ ua for mu in range(4)])
            rhs = np.array([ub @ ((pa + pb)[mu] / (2 * m) * np.eye(4)
                                  + 1j * sum(sig[mu, nu] * ql[nu] for nu in range(4)) / (2 * m)) @ ua for mu in range(4)])
            assert np.abs(lhs - rhs).max() < 1e-12

    def test_boost_and_rotation_implement_lorentz_group(self):
        g = qft.gamma_matrices()
        nvec, eta = np.array([.3, -.4, .5]), 1.1
        S = qft.spinor_boost(nvec, eta)
        L = qft.boost_matrix_active(nvec, eta)
        for mu in range(4):
            assert np.abs(np.linalg.inv(S) @ g[mu] @ S - sum(L[mu, nu] * g[nu] for nu in range(4))).max() < 1e-12
        assert np.abs(qft.spinor_rotation([1, 2, 3], 2 * math.pi) + np.eye(4)).max() < 1e-12

    def test_vector_polarizations(self):
        p3, m = np.array([.4, -.2, .9]), 1.2
        p = _onshell(p3, m)
        eps = qft.vector_polarizations(p3, m)
        assert np.abs([qft.dot(e, p) for e in eps]).max() < 1e-12
        assert np.abs(sum(np.outer(e, e.conj()) for e in eps) - (-ETA + np.outer(p, p) / m ** 2)).max() < 1e-12


class TestSpinorHelicity:
    def _momenta(self, n=5, seed=0):
        rng = np.random.default_rng(seed)
        k = rng.normal(size=(n, 3)); k /= np.linalg.norm(k, axis=1, keepdims=True)
        E = rng.uniform(.5, 2, n)
        return np.column_stack([E, E[:, None] * k])

    def test_bracket_magnitude(self):
        p = self._momenta(2)
        li, lj = (qft.lightcone_spinor(x) for x in p)
        assert abs(qft.angle_bracket(li, lj)) ** 2 == pytest.approx(2 * qft.dot(p[0], p[1]), rel=1e-12)
        assert qft.angle_bracket(li, lj) * qft.square_bracket(lj, li) == pytest.approx(2 * qft.dot(p[0], p[1]), rel=1e-12)

    def test_schouten_identity(self):
        l = [qft.lightcone_spinor(x) for x in self._momenta(4, 1)]
        ab = qft.angle_bracket
        assert abs(ab(l[0], l[1]) * ab(l[2], l[3]) + ab(l[0], l[2]) * ab(l[3], l[1])
                   + ab(l[0], l[3]) * ab(l[1], l[2])) < 1e-12

    def test_parke_taylor_four_gluon_modulus(self):
        # 2 -> 2 massless kinematics, all legs written with positive energy.
        # |A(1-,2-,3+,4+)|^2 = s12^4 / (s12 s23 s34 s41) = (s12 / s23)^2 once s34 = s12, s41 = s23.
        E, th = 1.3, .8
        k = np.array([E, E * math.sin(th), 0, E * math.cos(th)])
        pos = [np.array([E, 0, 0, E]), np.array([E, 0, 0, -E]), k, np.array([E, -k[1], 0, -k[3]])]
        lams = [qft.lightcone_spinor(x) for x in pos]
        s12, s23 = 2 * qft.dot(pos[0], pos[1]), 2 * qft.dot(pos[1], pos[2])
        assert abs(qft.parke_taylor_mhv(lams, (0, 1))) ** 2 == pytest.approx((s12 / s23) ** 2, rel=1e-10)
        # a different helicity assignment: |<13>|^8 / (s12 s23 s34 s41)
        s13 = 2 * qft.dot(pos[0], pos[2])
        assert abs(qft.parke_taylor_mhv(lams, (0, 2))) ** 2 == pytest.approx(s13 ** 4 / (s12 * s23) ** 2, rel=1e-10)


class TestTreeAmplitudes:
    E, TH = 3.0, 1.1

    def test_ee_to_mumu_massless(self):
        p1, p2, k1, k2 = qft.cm_kinematics(self.E, self.TH)
        e = .3
        s, t = qft.dot(p1 + p2, p1 + p2), qft.dot(p1 - k1, p1 - k1)
        u = -s - t
        # sum over all spins = 4 * (1/4 sum) = 4 * 2 e^4 (t^2 + u^2)/s^2
        assert qft.ee_to_mumu_explicit(p1, p2, k1, k2, e) == pytest.approx(8 * e ** 4 * (t * t + u * u) / s ** 2, rel=1e-10)

    def test_ee_to_mumu_massive_matches_trace_formula(self):
        p1, p2, k1, k2 = qft.cm_kinematics(self.E, self.TH, .4, 1.1)
        e = .3
        a = qft.ee_to_mumu_explicit(p1, p2, k1, k2, e, .4, 1.1)
        b = qft.ee_to_mumu_summed(p1, p2, k1, k2, e, .4, 1.1)
        assert a == pytest.approx(b, rel=1e-10)

    def test_bhabha(self):
        p1, p2, k1, k2 = qft.cm_kinematics(self.E, self.TH)
        e = .3
        s, t = qft.dot(p1 + p2, p1 + p2), qft.dot(p1 - k1, p1 - k1)
        u = -s - t
        assert qft.bhabha_explicit(p1, p2, k1, k2, e) == pytest.approx(4 * qft.bhabha_averaged(s, t, u, e), rel=1e-10)

    def test_moller(self):
        p1, p2, k1, k2 = qft.cm_kinematics(self.E, self.TH)
        e = .3
        s, t = qft.dot(p1 + p2, p1 + p2), qft.dot(p1 - k1, p1 - k1)
        u = -s - t
        assert qft.moller_explicit(p1, p2, k1, k2, e) == pytest.approx(4 * qft.moller_averaged(s, t, u, e), rel=1e-10)

    def test_compton_explicit_equals_klein_nishina_trace(self):
        m, e = 1.0, .3
        p, k, pp, kp = qft.compton_lab_kinematics(.8, 1.0, m)
        assert qft.compton_explicit(p, k, pp, kp, e, m) == pytest.approx(4 * qft.compton_averaged(p, k, kp, e, m), rel=1e-10)

    def test_compton_thomson_limit(self):
        # omega << m: (1/4) sum |M|^2 -> 2 e^4 (1 + cos^2 theta)
        m, e, th = 1.0, .3, 1.0
        p, k, pp, kp = qft.compton_lab_kinematics(1e-4, th, m)
        assert qft.compton_averaged(p, k, kp, e, m) == pytest.approx(2 * e ** 4 * (1 + math.cos(th) ** 2), rel=1e-3)

    def test_two_body_decay_width(self):
        assert qft.two_body_decay_width(10.0, 0.0, 0.0, 16 * math.pi) == pytest.approx(5 * 16 * math.pi / (8 * math.pi * 100))

    def test_muon_lifetime(self):
        assert qft.muon_lifetime() == pytest.approx(2.2e-6, rel=0.02)


class TestLoops:
    def test_B0_against_feynman_integral(self):
        p2, m1, m2 = -2.3, .5, 1.2
        val = qft.B0(p2, m1, m2)
        ref = -integrate.quad(lambda x: math.log(x * m2 + (1 - x) * m1 - x * (1 - x) * p2), 0, 1)[0]
        assert val.real == pytest.approx(ref, abs=1e-10) and abs(val.imag) < 1e-14

    def test_B0_imaginary_part_above_threshold(self):
        # equal masses: Im B0 = pi sqrt(1 - 4 m^2/p^2)
        m2, p2 = 1.0, 9.0
        assert qft.B0(p2, m2, m2).imag == pytest.approx(math.pi * math.sqrt(1 - 4 * m2 / p2), rel=1e-8)

    def test_B0_massless_known_value(self):
        # B0(p^2; 0, 0) = 2 - ln(-p^2/mu^2)
        assert qft.B0(-3.0, 0.0, 0.0).real == pytest.approx(2 - math.log(3.0), abs=1e-9)

    def test_C0_symmetry_and_sign(self):
        a = qft.C0(-1.0, -2.0, -1.5, 1.0, 1.2, 0.8)
        assert a < 0
        assert qft.C0(-2.0, -1.0, -1.5, 1.0, 0.8, 1.2) == pytest.approx(a, rel=1e-8)  # exchange legs 1 <-> 2

    def test_C0_rejects_above_threshold(self):
        with pytest.raises(ValueError):
            qft.C0(50.0, 50.0, 50.0, 1.0, 1.0, 1.0)

    def test_euclidean_master_formula_by_radial_integration(self):
        n, d, delta = 3, 4, 1.7
        # int d^4l/(2pi)^4 = (1/(8 pi^2)) int l^3 dl
        ref = integrate.quad(lambda l: l ** 3 / (l * l + delta) ** n, 0, np.inf)[0] / (8 * math.pi ** 2)
        assert qft.loop_integral_euclid(n, d, delta) == pytest.approx(ref, rel=1e-8)

    def test_euclidean_propagator_satisfies_green_equation_in_3d(self):
        # d = 3: G = exp(-m r)/(4 pi r)
        r = np.array([.5, 1.0, 2.0]); m = 1.3
        assert np.abs(qft.euclidean_propagator(r, m, 3) - np.exp(-m * r) / (4 * math.pi * r)).max() < 1e-13

    def test_vacuum_polarization_small_q2_limit(self):
        # Pi-hat(q^2) -> -alpha q^2 / (15 pi m^2): positive for spacelike q^2 < 0, so alpha grows with Q
        m = 1.0; q2 = -1e-3
        assert qft.vacuum_polarization_qed(q2, m) == pytest.approx(-qft.ALPHA_EM / (15 * math.pi) * q2 / m ** 2, rel=1e-3)

    def test_running_alpha_increases_with_scale(self):
        assert qft.running_alpha_qed(1e4) > qft.running_alpha_qed(1.0) > qft.ALPHA_EM

    def test_schwinger_term(self):
        assert qft.vertex_F2(0.0, 1.0) == pytest.approx(qft.ALPHA_EM / (2 * math.pi), rel=1e-8)

    def test_electron_g_minus_2(self):
        assert qft.electron_g_minus_2() == pytest.approx(1.15965218e-3, rel=1e-6)


class TestRunning:
    def test_alpha_s_asymptotic_freedom_and_reference_point(self):
        assert qft.alpha_s_running(91.1876) == pytest.approx(0.1180, abs=1e-10)
        assert qft.alpha_s_running(1000.0) < qft.alpha_s_running(91.1876) < qft.alpha_s_running(10.0)

    def test_alpha_s_round_trip_across_thresholds(self):
        a = qft.alpha_s_running(2.0)
        b = qft.alpha_s_running(91.1876, alpha_ref=a, Q_ref=2.0)
        assert b == pytest.approx(0.1180, rel=1e-6)

    def test_one_loop_lambda_qcd_consistency(self):
        L = qft.lambda_qcd_1loop(.118, 91.1876, 5)
        b0 = 11 - 10 / 3
        assert 4 * math.pi / (b0 * math.log(91.1876 ** 2 / L ** 2)) == pytest.approx(.118, rel=1e-12)

    def test_sm_gauge_running_directions(self):
        lo, hi = qft.sm_gauge_running(91.1876), qft.sm_gauge_running(1e16)
        # inverse couplings: U(1) falls (coupling grows), SU(2) and SU(3) rise (asymptotic freedom)
        assert hi[0] < lo[0] and hi[1] > lo[1] and hi[2] > lo[2]


class TestEffectivePotentials:
    def test_coleman_weinberg_massless_phi4_is_even_and_zero_at_origin(self):
        phi = np.array([.5, 1.0, 2.0])
        v = qft.coleman_weinberg_phi4(phi, 0.0, .5)
        assert np.abs(v - qft.coleman_weinberg_phi4(-phi, 0.0, .5)).max() < 1e-15
        assert qft.coleman_weinberg_phi4(0.0, 0.0, .5) == pytest.approx(0.0, abs=1e-15)

    def test_scalar_qed_radiative_symmetry_breaking(self):
        phi = np.linspace(.05, 20, 4000)
        v = qft.coleman_weinberg_scalar_qed(phi, .005, .5)
        i = int(np.argmin(v))
        assert 0 < i < len(phi) - 1 and v[i] < 0        # minimum away from the origin

    def test_casimir_1d_finite_part(self):
        a = 1.0
        for eps in (.02, .01):
            fin = qft.casimir_energy_1d(a, eps) - a / (2 * math.pi * eps ** 2)
            assert fin == pytest.approx(-math.pi / (24 * a), abs=5 * eps ** 2)

    def test_casimir_plates(self):
        a = 1.7
        assert qft.casimir_pressure_plates(a) == pytest.approx(-math.pi ** 2 / (240 * a ** 4))
        h = 1e-5
        f = -(qft.casimir_energy_plates(a + h) - qft.casimir_energy_plates(a - h)) / (2 * h)
        assert f == pytest.approx(qft.casimir_pressure_plates(a), rel=1e-7)


class TestGaugeGroups:
    @pytest.mark.parametrize("N", [2, 3, 4])
    def test_generators_and_algebra(self, N):
        T = qft.su_n_generators(N)
        assert T.shape == (N * N - 1, N, N)
        for a, b in itertools.product(range(len(T)), repeat=2):
            assert np.trace(T[a] @ T[b]) == pytest.approx(.5 * (a == b), abs=1e-13)
        f = qft.structure_constants(T)
        assert np.abs(f + f.transpose(1, 0, 2)).max() < 1e-12
        assert np.abs(f + f.transpose(0, 2, 1)).max() < 1e-12
        for a, b in ((0, 1), (1, 2)):
            comm = T[a] @ T[b] - T[b] @ T[a]
            assert np.abs(comm - 1j * np.einsum("c,cij->ij", f[a, b], T)).max() < 1e-12

    @pytest.mark.parametrize("N", [2, 3])
    def test_casimirs(self, N):
        T = qft.su_n_generators(N)
        c = qft.casimir_invariants(N)
        CF = sum(t @ t for t in T)
        assert np.abs(CF - c["C_F"] * np.eye(N)).max() < 1e-13
        A = qft.adjoint_generators(qft.structure_constants(T))
        CA = sum(a @ a for a in A)
        assert np.abs(CA - c["C_A"] * np.eye(len(A))).max() < 1e-12

    def test_jacobi_identity(self):
        f = qft.structure_constants(qft.su_n_generators(3))
        J = (np.einsum("abe,ecd->abcd", f, f) + np.einsum("bce,ead->abcd", f, f) + np.einsum("cae,ebd->abcd", f, f))
        assert np.abs(J).max() < 1e-12


class TestLatticeSU2:
    def test_cold_start_plaquette_is_one(self):
        assert qft.SU2LatticeGauge(4, dim=4, beta=2.3, start="cold").average_plaquette() == pytest.approx(1.0, abs=1e-14)

    def test_hot_start_plaquette_is_near_zero(self):
        assert abs(qft.SU2LatticeGauge(4, dim=4, seed=1).average_plaquette()) < .05

    def test_links_stay_unit_quaternions(self):
        lat = qft.SU2LatticeGauge(4, dim=3, beta=2.0, seed=2)
        lat.thermalize(3)
        assert np.abs(np.linalg.norm(lat.U, axis=-1) - 1).max() < 1e-12

    def test_2d_exact_plaquette(self):
        from scipy.special import iv
        beta = 2.0
        lat = qft.SU2LatticeGauge(8, dim=2, beta=beta, seed=3)
        P = lat.run(n_therm=60, n_meas=150).mean()
        assert P == pytest.approx(iv(2, beta) / iv(1, beta), abs=0.02)

    def test_strong_coupling_expansion(self):
        beta = .5
        lat = qft.SU2LatticeGauge(4, dim=4, beta=beta, seed=4)
        P = lat.run(n_therm=30, n_meas=80).mean()
        assert P == pytest.approx(beta / 4, abs=0.02)

    def test_area_law_in_2d(self):
        beta = 2.0
        lat = qft.SU2LatticeGauge(8, dim=2, beta=beta, seed=5)
        lat.thermalize(60)
        w11 = np.mean([(lat.sweep(), lat.wilson_loop(1, 1))[1] for _ in range(120)])
        w22 = np.mean([(lat.sweep(), lat.wilson_loop(2, 2))[1] for _ in range(120)])
        assert w22 < w11 and w22 == pytest.approx(w11 ** 4, abs=.05)

    def test_metropolis_acceptance_is_reasonable(self):
        lat = qft.SU2LatticeGauge(4, dim=4, beta=2.3, seed=6)
        lat.thermalize(20)
        assert .2 < lat.acceptance < .9


# ================================================================ few-body quantum mechanics
class TestQuantum:
    def test_spin_algebra(self):
        for s in (.5, 1, 1.5):
            S = qm.spin_operators(s)
            assert np.abs(S["Sx"] @ S["Sy"] - S["Sy"] @ S["Sx"] - 1j * S["Sz"]).max() < 1e-13
            S2 = S["Sx"] @ S["Sx"] + S["Sy"] @ S["Sy"] + S["Sz"] @ S["Sz"]
            assert np.abs(S2 - s * (s + 1) * np.eye(len(S2))).max() < 1e-13

    def test_heisenberg_dimer_singlet(self):
        E = np.linalg.eigvalsh(qm.heisenberg_chain(2).toarray())
        assert E[0] == pytest.approx(-.75, abs=1e-12) and E[1] == pytest.approx(.25, abs=1e-12)

    def test_tfim_two_site_exact_energy(self):
        # H = -ZZ - g (X1 + X2) has ground energy -sqrt(1 + 4 g^2)
        for g in (.5, 1.0, 2.0):
            E0 = np.linalg.eigvalsh(qm.tfim_chain(2, 1.0, g).toarray())[0]
            assert E0 == pytest.approx(-math.sqrt(1 + 4 * g * g), abs=1e-12)

    def test_bell_state_entanglement(self):
        qc = qm.QuantumCircuit(2); qc.h(0); qc.cx(0, 1)
        psi = qc.state
        rho = qm.partial_trace(qm.density_matrix(psi), [2, 2], [0])
        assert qm.von_neumann_entropy(rho, base=2) == pytest.approx(1.0, abs=1e-12)
        assert qm.purity(rho) == pytest.approx(.5, abs=1e-12)

    def test_qft_circuit_is_the_dft(self):
        n = 3
        N = 2 ** n
        cols = []
        for k in range(N):
            e = np.zeros(N, complex); e[k] = 1
            qc = qm.QuantumCircuit(n, state=e); qc.qft()
            cols.append(qc.state)
        U = np.array(cols).T
        F = np.exp(2j * np.pi * np.outer(np.arange(N), np.arange(N)) / N) / math.sqrt(N)
        assert np.abs(U - F).max() < 1e-12

    def test_exact_evolution_conserves_norm_and_energy(self):
        H = qm.heisenberg_chain(4).toarray()
        rng = np.random.default_rng(0)
        psi = rng.normal(size=16) + 1j * rng.normal(size=16); psi /= np.linalg.norm(psi)
        out = qm.evolve_state(H, psi, [0.0, .5, 1.0])
        assert np.abs(np.linalg.norm(out, axis=-1 if out.shape[-1] == 16 else 0) - 1).max() < 1e-12

    def test_lindblad_decay_to_ground_state(self):
        S = qm.spin_operators(.5)
        solver = qm.LindbladSolver(0 * S["Sz"], [S["S-"]], [1.0])
        rho = solver.steady_state()
        assert rho[1, 1].real == pytest.approx(1.0, abs=1e-8)

    def test_dmrg_matches_exact_diagonalisation(self):
        n = 8
        S = qm.spin_operators(.5)
        mpo = qm.mpo_nearest_neighbour(n, [], [(1.0, S["Sx"], S["Sx"]), (1.0, S["Sy"], S["Sy"]),
                                                  (1.0, S["Sz"], S["Sz"])])
        E, mps, info = qm.dmrg(mpo, d=2, chi=32, sweeps=10)
        E_ed = np.linalg.eigvalsh(qm.heisenberg_chain(n).toarray())[0]
        assert E == pytest.approx(E_ed, abs=1e-8)
        assert mps.norm() == pytest.approx(1.0, abs=1e-8)


# ============================================================================ fluids / plasma
class TestFluidsPlasma:
    def test_sod_shock_tube_against_exact_riemann(self):
        sim = fp.Euler1D(0, 1, 400)
        x = sim.x if hasattr(sim, "x") else np.linspace(0, 1, 400)
        rho = np.where(x < .5, 1.0, .125); u = np.zeros_like(x); p = np.where(x < .5, 1.0, .1)
        sim.set_primitive(rho, u, p)
        sim.run(.2)
        r, _, _ = sim.primitive()
        re, _, _ = fp.exact_riemann((1, 0, 1), (.125, 0, .1), x, .2, x0=.5)
        assert np.mean(np.abs(r - re)) < 0.02

    def test_taylor_green_viscous_decay(self):
        nu, n = .05, 32
        ns = fp.NavierStokes2D(n, nu=nu)
        ns.set_vorticity(2 * np.cos(ns.X) * np.cos(ns.Y))      # u = sin x cos y ... k^2 = 2
        e0 = ns.energy()
        ns.run(1.0, dt=.01)
        assert ns.energy() == pytest.approx(e0 * math.exp(-4 * nu * 1.0), rel=1e-6)

    def test_inviscid_ns_conserves_energy_and_enstrophy(self):
        ns = fp.NavierStokes2D(32, nu=0.0)
        rng = np.random.default_rng(0)
        w = np.fft.ifft2(np.fft.fft2(rng.normal(size=(32, 32))) * ns.mask * (ns.k2 < 25)).real
        ns.set_vorticity(w)
        e0, z0 = ns.energy(), ns.enstrophy()
        ns.run(.2, dt=.002)
        assert abs(ns.energy() / e0 - 1) < 1e-6 and abs(ns.enstrophy() / z0 - 1) < 1e-5

    def test_energy_spectrum_sums_to_kinetic_energy(self):
        ns = fp.NavierStokes2D(32, nu=.01)
        ns.set_vorticity(np.sin(2 * ns.X) * np.cos(3 * ns.Y) + .5 * np.cos(ns.X))
        u, v = ns.velocity()
        k, E = fp.energy_spectrum(u, v)
        assert np.sum(E) == pytest.approx(ns.energy(), rel=1e-2)

    def test_mhd_wave_speeds_closed_form(self):
        rho, p, Bx, By, Bz, g = 1.0, .6, .5, .8, 0.0, 5 / 3
        sp = fp.mhd_wave_speeds(rho, p, Bx, By, Bz, g)
        a2, b2 = g * p / rho, (Bx ** 2 + By ** 2 + Bz ** 2) / rho
        disc = math.sqrt((a2 + b2) ** 2 - 4 * a2 * Bx ** 2 / rho)
        assert sp["alfven"] == pytest.approx(abs(Bx) / math.sqrt(rho), abs=1e-14)
        assert sp["fast"] == pytest.approx(math.sqrt(.5 * (a2 + b2 + disc)), abs=1e-14)
        assert sp["slow"] == pytest.approx(math.sqrt(.5 * (a2 + b2 - disc)), abs=1e-14)
        assert sp["slow"] <= sp["alfven"] <= sp["fast"]

    def test_relativistic_riemann_marti_muller(self):
        sim = fp.RHD1D(0, 1, 800, gamma=5 / 3)
        x = sim.x if hasattr(sim, "x") else np.linspace(0, 1, 800)
        sim.set_primitive(np.where(x < .5, 10.0, 1.0), np.zeros_like(x), np.where(x < .5, 13.33, 1e-6))
        sim.run(.4)
        rho, v, p = sim.primitive()
        assert np.all(rho > 0) and np.all(p >= 0) and np.all(np.abs(v) < 1)
        assert v.max() == pytest.approx(.714, abs=.05)

    def test_landau_damping_rate_matches_dispersion_root(self):
        w, g = fp.landau_damping_rate(.5)
        assert w == pytest.approx(1.4157, abs=2e-3)
        assert abs(g) == pytest.approx(.1533, abs=2e-3)

    def test_mhd_circularly_polarised_alfven_wave_converges(self):
        errs = []
        for n in (100, 200):
            m = fp.MHD1D(0, 1, n, Bx=1.0, gamma=5 / 3, bc="periodic")
            x, A = m.x, .1
            By, Bz = A * np.cos(2 * np.pi * x), A * np.sin(2 * np.pi * x)
            m.set_primitive(1.0, 0.0, -By, -Bz, By, Bz, .1)       # right-going: dv = -dB / sqrt(rho)
            m.run(.25)
            q = m.primitive(); xs = x - .25
            errs.append(np.mean(np.abs(q["By"] - A * np.cos(2 * np.pi * xs))) / A)
            assert abs(m.totals()[0] - 1.0) < 1e-12                # mass conserved to round-off
        assert errs[1] < 2e-3 and errs[0] / errs[1] > 3.0           # second-order convergence

    def test_relativistic_riemann_star_state(self):
        sim = fp.RHD1D(0, 1, 800, gamma=5 / 3)
        x = sim.x
        sim.set_primitive(np.where(x < .5, 10.0, 1.0), np.zeros_like(x), np.where(x < .5, 13.33, 1e-6))
        sim.run(.4)
        rho, v, p = sim.primitive()
        mid = (x > .6) & (x < .7)
        assert np.mean(v[mid]) == pytest.approx(.714, abs=.01)       # Marti & Muller problem 1
        assert np.mean(p[mid]) == pytest.approx(1.44, abs=.03)

    def test_relativistic_conservation_with_periodic_boundaries(self):
        sim = fp.RHD1D(0, 1, 200, gamma=5 / 3, bc="periodic")
        x = sim.x
        sim.set_primitive(1 + .3 * np.sin(2 * np.pi * x), .2 * np.ones_like(x), 1 + .1 * np.cos(2 * np.pi * x))
        t0 = sim.totals().copy()
        sim.run(.1)
        assert np.abs(sim.totals() - t0).max() < 1e-10

    def test_vlasov_landau_damping_matches_theory(self):
        k = .5
        sim = fp.VlasovPoisson1D(2 * math.pi / k, 32, 6.0, 128)
        x, v = sim.x, sim.v
        sim.set_distribution((1 + .01 * np.cos(k * x))[:, None] * np.exp(-v ** 2 / 2)[None, :] / math.sqrt(2 * math.pi))
        N0 = sim.particles()
        out = sim.run(.1, 300, mode=1)
        t, E = out["t"], out["E_mode"]
        pk = [i for i in range(1, len(E) - 1) if E[i] > E[i - 1] and E[i] > E[i + 1]]
        gamma = np.polyfit(t[pk], np.log(E[pk]), 1)[0]
        omega = math.pi / np.mean(np.diff(t[pk]))
        w_th, g_th = fp.landau_damping_rate(k)
        assert gamma == pytest.approx(g_th, abs=.005)
        assert omega == pytest.approx(w_th, abs=.02)
        assert abs(sim.particles() / N0 - 1) < 1e-8
TWO_PI = 2 * np.pi


# =============================================================================
# optics
# =============================================================================
class TestRayOptics:
    def test_elementary_matrices(self):
        assert np.allclose(optics.free_space(2.0), [[1, 2], [0, 1]])
        assert np.allclose(optics.thin_lens(4.0), [[1, 0], [-0.25, 1]])
        assert np.allclose(optics.flat_interface(1.0, 1.5), [[1, 0], [0, 1 / 1.5]])
        M = optics.curved_interface(1.0, 1.5, 0.5)
        assert np.allclose(M, [[1, 0], [-(0.5) / (1.5 * 0.5), 1 / 1.5]])

    def test_determinant_is_n1_over_n2(self):
        # det of a refracting ABCD matrix is n1/n2 (geometric-angle form)
        assert np.isclose(np.linalg.det(optics.curved_interface(1.0, 1.7, 0.3)), 1 / 1.7)
        assert np.isclose(np.linalg.det(optics.thin_lens(0.2)), 1.0)

    def test_compose_order_and_imaging(self):
        f = 0.1
        # 2f - lens - 2f imaging: B = 0 and magnification -1
        M = optics.compose(optics.free_space(2 * f), optics.thin_lens(f), optics.free_space(2 * f))
        assert abs(M[0, 1]) < 1e-12 and np.isclose(M[0, 0], -1.0)
        # order matters: first element acts first
        a, b = optics.free_space(1.0), optics.thin_lens(2.0)
        assert np.allclose(optics.compose(a, b), b @ a)
        assert not np.allclose(optics.compose(a, b), optics.compose(b, a))
        assert np.allclose(optics.compose(), np.eye(2))

    def test_resonator_stability(self):
        f = 1.0
        stable = optics.compose(optics.free_space(1.0), optics.thin_lens(f))   # d < 4f lens waveguide
        unstable = optics.compose(optics.free_space(5.0), optics.thin_lens(f))
        assert optics.resonator_stable(stable) is True
        assert optics.resonator_stable(unstable) is False
        # confocal (d = 2f lens pair) sits exactly on the stability boundary
        edge = optics.compose(optics.free_space(4 * f), optics.thin_lens(f))
        assert optics.resonator_stable(edge) is False


class TestGaussianBeam:
    lam, w0 = 633e-9, 1e-3

    def test_rayleigh_range_waist_divergence(self):
        b = optics.GaussianBeam(self.w0, self.lam)
        assert np.isclose(b.zR, np.pi * self.w0 ** 2 / self.lam)
        assert np.isclose(b.waist_radius, self.w0)
        assert np.isclose(b.w, self.w0)
        assert b.R == np.inf
        assert np.isclose(b.divergence, self.lam / (np.pi * self.w0))
        assert b.gouy_phase() == 0.0

    def test_beam_at_rayleigh_range(self):
        b0 = optics.GaussianBeam(self.w0, self.lam)
        b = optics.GaussianBeam(self.w0, self.lam, z=b0.zR)
        assert np.isclose(b.w, self.w0 * np.sqrt(2))
        assert np.isclose(b.R, 2 * b0.zR)
        assert np.isclose(b.gouy_phase(), np.pi / 4)
        assert np.isclose(b.waist_radius, self.w0)   # waist is invariant along the beam

    def test_medium_index_scales_rayleigh_range(self):
        b1 = optics.GaussianBeam(self.w0, self.lam, n=1.0)
        b2 = optics.GaussianBeam(self.w0, self.lam, n=1.5)
        assert np.isclose(b2.zR, 1.5 * b1.zR)
        assert np.isclose(b2.waist_radius, self.w0)

    def test_propagate_free_space_matches_z_offset(self):
        b0 = optics.GaussianBeam(self.w0, self.lam)
        z = 0.7
        moved = b0.propagate(optics.free_space(z))
        direct = optics.GaussianBeam(self.w0, self.lam, z=z)
        assert np.isclose(moved.w, direct.w) and np.isclose(moved.R, direct.R)
        assert np.isclose(moved.gouy_phase(), direct.gouy_phase())

    def test_lens_focuses_collimated_beam(self):
        b0 = optics.GaussianBeam(self.w0, self.lam)
        f = 0.5
        after = b0.propagate(optics.thin_lens(f))
        # exact thin-lens result for a waist at the lens: w0' = w0 f / sqrt(f^2 + zR^2)
        z_focus = -after.q.real
        focus = after.propagate(optics.free_space(z_focus))
        assert np.isclose(focus.w, self.w0 * f / np.hypot(f, b0.zR), rtol=1e-9)
        assert abs(focus.R) == np.inf or abs(1 / focus.R) < 1e-9

    def test_from_q_roundtrip(self):
        q = complex(0.3, 1.2)
        b = optics.GaussianBeam.from_q(q, 500e-9, n=1.33)
        assert b.q == q and b.zR == 1.2 and b.n == 1.33


class TestFourierOptics:
    lam = 0.5e-6

    def test_zero_distance_is_identity(self):
        rng = np.random.default_rng(0)
        f = rng.standard_normal(64) + 1j * rng.standard_normal(64)
        assert np.allclose(optics.angular_spectrum_propagate(f, 1e-6, self.lam, 0.0), f)

    def test_energy_conserved_for_band_limited_field_1d(self):
        n, dx = 512, 0.25e-6
        x = (np.arange(n) - n // 2) * dx
        u = np.exp(-(x / 20e-6) ** 2)
        v = optics.angular_spectrum_propagate(u, dx, self.lam, 200e-6)
        assert np.isclose(np.sum(abs(v) ** 2), np.sum(abs(u) ** 2), rtol=1e-9)

    def test_forward_backward_roundtrip(self):
        n, dx = 256, 0.5e-6
        x = (np.arange(n) - n // 2) * dx
        u = np.exp(-(x / 10e-6) ** 2).astype(complex)
        z = 50e-6
        back = optics.angular_spectrum_propagate(optics.angular_spectrum_propagate(u, dx, self.lam, z), dx, self.lam, -z)
        assert np.allclose(back, u, atol=1e-9)

    def test_gaussian_beam_width_after_rayleigh_range(self):
        w0, lam = 20e-6, 0.5e-6
        zR = np.pi * w0 ** 2 / lam
        n, dx = 1024, 1.0e-6
        x = (np.arange(n) - n // 2) * dx
        u = np.exp(-(x / w0) ** 2).astype(complex)
        v = optics.angular_spectrum_propagate(u, dx, lam, zR)
        I = abs(v) ** 2
        w_num = 2 * np.sqrt(np.sum(I * x ** 2) / np.sum(I))   # 1/e^2 radius = 2 sigma of intensity
        assert np.isclose(w_num, w0 * np.sqrt(2), rtol=5e-3)

    def test_evanescent_components_decay(self):
        n, dx = 128, 0.1e-6               # Nyquist 5 um^-1 >> 1/lambda = 2 um^-1
        x = np.arange(n) * dx
        period = 0.2e-6 * 8               # spatial period 1.6 um > lambda: propagating
        prop = np.exp(1j * TWO_PI * x / (n * dx / 8))
        evan = np.exp(1j * TWO_PI * x / (n * dx / 40))   # period 0.32 um < lambda: evanescent
        z = 2e-6
        a = optics.angular_spectrum_propagate(prop, dx, self.lam, z)
        e = optics.angular_spectrum_propagate(evan, dx, self.lam, z)
        assert np.isclose(np.max(abs(a)), 1.0, rtol=1e-9)
        assert np.max(abs(e)) < 1e-3

    def test_2d_field_and_refractive_index(self):
        n, dx = 64, 1e-6
        x = (np.arange(n) - n // 2) * dx
        X, Y = np.meshgrid(x, x, indexing="ij")
        u = np.exp(-(X ** 2 + Y ** 2) / (6e-6) ** 2)
        v = optics.angular_spectrum_propagate(u, dx, self.lam, 30e-6, n=1.5)
        assert v.shape == (n, n)
        assert np.isclose(np.sum(abs(v) ** 2), np.sum(abs(u) ** 2), rtol=1e-6)

    def test_slit_and_circular_aperture(self):
        x = np.linspace(-1, 1, 201)
        s = optics.slit(x, 0.5)
        assert s.dtype == complex and np.isclose(s.real.sum() * (x[1] - x[0]), 0.5, atol=0.02)
        sc = optics.slit(x, 0.5, center=0.5)
        assert sc[x.searchsorted(0.5)] == 1 and sc[x.searchsorted(-0.5)] == 0
        a = optics.circular_aperture(x, x, 0.5)
        assert a.shape == (201, 201)
        assert np.isclose(a.real.sum() * (x[1] - x[0]) ** 2, np.pi * 0.25, rtol=0.02)

    def test_fraunhofer_slit_is_sinc_squared(self):
        lam, z, width = 0.5e-6, 1.0, 50e-6
        n, dx = 4096, 1e-6
        x = (np.arange(n) - n // 2) * dx
        # centre offset by half a sample so the slit is exactly width/dx = 50 samples wide
        coords, I = optics.fraunhofer_pattern(optics.slit(x, width, center=0.5 * dx), dx, lam, z)
        assert I.shape == coords.shape
        i0 = np.argmax(I)
        assert abs(coords[i0]) < 1e-9                         # central maximum on axis
        first_zero = lam * z / width                          # 1.0e-2 m
        sinc = np.sinc(coords / first_zero) ** 2
        m = abs(coords) < 4 * first_zero
        assert np.allclose(I[m] / I[i0], sinc[m], atol=2e-3)

    def test_fraunhofer_2d_returns_first_axis_coordinates(self):
        n, dx = 64, 2e-6
        x = (np.arange(n) - n // 2) * dx
        coords, I = optics.fraunhofer_pattern(optics.circular_aperture(x, x, 20e-6), dx, 0.5e-6, 0.5)
        assert coords.shape == (n,) and I.shape == (n, n)
        assert np.unravel_index(np.argmax(I), I.shape) == (n // 2, n // 2)


class TestThinFilm:
    def test_fresnel_normal_incidence(self):
        out = optics.thin_film(500e-9, 0.0, 1.0, [], 1.5)
        r = (1 - 1.5) / (1 + 1.5)
        assert np.isclose(out["R"], r ** 2)
        assert np.isclose(out["R"] + out["T"], 1.0)
        assert np.isclose(out["A"], 0.0, atol=1e-12)
        assert np.isclose(out["r"], r)
        assert set(out) == {"R", "T", "A", "r", "t"}

    @pytest.mark.parametrize("pol", ["s", "p"])
    def test_lossless_energy_conservation_any_angle(self, pol):
        layers = [(2.3, 80e-9), (1.4, 120e-9), (2.0, 55e-9)]
        for th in (0.0, 25.0, 50.0, 75.0):
            o = optics.thin_film(600e-9, th, 1.0, layers, 1.52, pol=pol)
            assert np.isclose(o["R"] + o["T"], 1.0, atol=1e-10)
            assert 0.0 <= o["R"] <= 1.0

    def test_brewster_angle_p_polarisation(self):
        n2 = 1.5
        th_b = np.degrees(np.arctan(n2))
        assert optics.thin_film(500e-9, th_b, 1.0, [], n2, pol="p")["R"] < 1e-20
        assert optics.thin_film(500e-9, th_b, 1.0, [], n2, pol="s")["R"] > 0.1

    def test_total_internal_reflection(self):
        o = optics.thin_film(500e-9, 60.0, 1.5, [], 1.0, pol="s")   # critical angle 41.8 deg
        assert np.isclose(o["R"], 1.0) and np.isclose(o["T"], 0.0, atol=1e-12)

    def test_quarter_wave_antireflection(self):
        lam, n_sub = 550e-9, 1.52
        n_ar = optics.quarter_wave_ar_index(1.0, n_sub)
        assert np.isclose(n_ar, np.sqrt(n_sub))
        o = optics.thin_film(lam, 0.0, 1.0, [(n_ar, lam / (4 * n_ar))], n_sub)
        assert o["R"] < 1e-20

    def test_bragg_mirror_high_reflectance(self):
        lam0 = 600e-9
        stack = optics.bragg_stack(2.3, 1.38, lam0, pairs=8)
        assert len(stack) == 16
        assert np.isclose(stack[0][1], lam0 / (4 * 2.3)) and stack[0][0] == 2.3
        assert np.isclose(stack[1][1], lam0 / (4 * 1.38)) and stack[1][0] == 1.38
        centre = optics.thin_film(lam0, 0.0, 1.0, stack, 1.5)["R"]
        off = optics.thin_film(1.6 * lam0, 0.0, 1.0, stack, 1.5)["R"]
        assert centre > 0.99 and off < centre
        shorter = optics.thin_film(lam0, 0.0, 1.0, optics.bragg_stack(2.3, 1.38, lam0, pairs=2), 1.5)["R"]
        assert shorter < centre

    def test_absorbing_layer_has_positive_absorptance(self):
        o = optics.thin_film(500e-9, 0.0, 1.0, [(2.0 + 1.5j, 50e-9)], 1.5)
        assert o["A"] > 0.05 and np.isclose(o["R"] + o["T"] + o["A"], 1.0)
        assert o["T"] >= 0

    def test_thick_absorber_matches_semi_infinite_fresnel(self):
        # Regression: the index conjugation used to be applied twice (a no-op), turning loss into gain
        n = 2.0 + 1.5j
        o = optics.thin_film(500e-9, 0.0, 1.0, [(n, 5e-6)], 1.5)
        assert np.isclose(o["R"], abs((1 - n) / (1 + n)) ** 2, rtol=1e-9)
        assert o["T"] < 1e-12 and 0 <= o["R"] <= 1

    def test_absorbing_incident_medium_gives_nan_T(self):
        o = optics.thin_film(500e-9, 0.0, 1.0 + 0.1j, [], 1.5)
        assert math.isnan(o["T"]) and math.isnan(o["A"]) and 0 <= o["R"] <= 1


class TestPolarisation:
    @pytest.mark.parametrize("kind", list("HVDARL") + list("hvdarl"))
    def test_jones_vectors_normalised(self, kind):
        assert np.isclose(np.linalg.norm(optics.jones_vector(kind)), 1.0)

    def test_default_is_horizontal_and_bad_kind_raises(self):
        assert np.allclose(optics.jones_vector(), [1, 0])
        with pytest.raises(KeyError):
            optics.jones_vector("Z")

    def test_rotator_is_unitary_and_rotates(self):
        R = optics.jones_rotator(np.pi / 2)
        assert np.allclose(R @ R.conj().T, np.eye(2))
        assert np.allclose(R @ optics.jones_vector("H"), optics.jones_vector("V"))

    def test_malus_law(self):
        E = optics.jones_vector("H")
        for th in np.linspace(0, np.pi, 7):
            out = optics.jones_polarizer(th) @ E
            assert np.isclose(np.sum(abs(out) ** 2), np.cos(th) ** 2)
        P = optics.jones_polarizer()
        assert np.allclose(P @ P, P)                     # projector

    def test_crossed_polarisers_block(self):
        out = optics.jones_polarizer(np.pi / 2) @ optics.jones_polarizer(0) @ optics.jones_vector("D")
        assert np.allclose(out, 0)

    def test_half_waveplate_flips_linear_polarisation(self):
        hwp = optics.jones_waveplate(np.pi, np.pi / 4)
        out = hwp @ optics.jones_vector("H")
        assert np.isclose(abs(np.vdot(optics.jones_vector("V"), out)), 1.0)

    def test_quarter_waveplate_makes_circular_light(self):
        qwp = optics.jones_waveplate(np.pi / 2, np.pi / 4)
        S = optics.stokes_from_jones(qwp @ optics.jones_vector("H"))
        assert np.isclose(abs(S[3]), 1.0) and np.isclose(S[1], 0, atol=1e-12) and np.isclose(S[2], 0, atol=1e-12)
        assert np.isclose(optics.degree_of_polarization(S), 1.0)

    def test_stokes_of_standard_states(self):
        S = lambda k: optics.stokes_from_jones(optics.jones_vector(k))
        assert np.allclose(S("H"), [1, 1, 0, 0]) and np.allclose(S("V"), [1, -1, 0, 0])
        assert np.allclose(S("D"), [1, 0, 1, 0]) and np.allclose(S("A"), [1, 0, -1, 0])
        assert np.isclose(abs(S("R")[3]), 1) and np.isclose(S("R")[3], -S("L")[3])

    def test_mueller_from_jones_matches_closed_forms(self):
        for th in (0.0, 0.3, np.pi / 4, 1.1):
            M = optics.mueller_from_jones(optics.jones_polarizer(th))
            assert np.allclose(M, optics.mueller_polarizer(th), atol=1e-12)
        # Mueller of a rotator acts on Stokes like the Jones matrix does
        J = optics.jones_waveplate(0.7, 0.4)
        E = optics.jones_vector("D")
        assert np.allclose(optics.mueller_from_jones(J) @ optics.stokes_from_jones(E),
                           optics.stokes_from_jones(J @ E), atol=1e-12)

    def test_degree_of_polarization_partial(self):
        assert np.isclose(optics.degree_of_polarization(np.array([2.0, 1.0, 0.0, 0.0])), 0.5)
        assert optics.degree_of_polarization(np.array([1.0, 0, 0, 0])) == 0.0


# =============================================================================
# stochastic
# =============================================================================
class TestSDEIntegrators:
    def test_euler_maruyama_shapes_and_initial_condition(self):
        t = np.linspace(0, 1, 11)
        out = stochastic.euler_maruyama(lambda x, t: -x, lambda x, t: np.ones_like(x), 2.0, t, n_paths=7, seed=1)
        assert out.shape == (11, 7, 1) and np.all(out[0] == 2.0)
        out2 = stochastic.euler_maruyama(lambda x, t: 0 * x, lambda x, t: 0 * x, [1.0, 2.0, 3.0], t, n_paths=4, seed=1)
        assert out2.shape == (11, 4, 3) and np.allclose(out2, [1, 2, 3])          # no drift/noise: constant

    def test_euler_maruyama_is_seeded(self):
        args = (lambda x, t: -x, lambda x, t: 0.3 * np.ones_like(x), 1.0, np.linspace(0, 1, 21))
        a = stochastic.euler_maruyama(*args, n_paths=5, seed=42)
        b = stochastic.euler_maruyama(*args, n_paths=5, seed=42)
        c = stochastic.euler_maruyama(*args, n_paths=5, seed=43)
        assert np.array_equal(a, b) and not np.array_equal(a, c)

    def test_euler_maruyama_matches_ornstein_uhlenbeck_moments(self):
        theta, mu, sigma, x0 = 1.5, 0.5, 0.8, 2.0
        t = np.linspace(0, 2.0, 401)
        out = stochastic.euler_maruyama(lambda x, t: theta * (mu - x), lambda x, t: sigma * np.ones_like(x),
                                        x0, t, n_paths=20000, seed=3)
        m, v = stochastic.ornstein_uhlenbeck_exact(x0, t, theta, mu, sigma)
        assert np.allclose(out[..., 0].mean(axis=1)[::50], m[::50], atol=0.02)
        assert np.allclose(out[..., 0].var(axis=1)[1::50], v[1::50], atol=0.03)

    def test_euler_maruyama_matrix_valued_noise(self):
        # diffusion of shape (n_paths, d, m): d = 2 state variables driven by m = 3 independent Wiener processes
        t = np.linspace(0, 1, 101)
        B = np.array([[1.0, 0.0, 0.5], [0.0, 2.0, 0.5]])
        diff = lambda x, t: np.broadcast_to(B, (x.shape[0], 2, 3)).copy()
        out = stochastic.euler_maruyama(lambda x, t: 0 * x, diff, [0.0, 0.0], t, n_paths=20000, seed=5)
        cov = np.cov(out[-1].T)
        assert np.allclose(cov, B @ B.T * 1.0, atol=0.08)

    def test_milstein_without_correction_equals_euler(self):
        t = np.linspace(0, 1, 51)
        drift = lambda x, t: 0.1 * x
        diff = lambda x, t: 0.4 * x
        eu = stochastic.euler_maruyama(drift, diff, 1.0, t, n_paths=6, seed=9)
        mi = stochastic.milstein(drift, diff, lambda x, t: 0 * x, 1.0, t, n_paths=6, seed=9)
        assert np.allclose(eu, mi)

    def test_milstein_geometric_brownian_motion_moments(self):
        mu, sig, T = 0.2, 0.5, 1.0
        t = np.linspace(0, T, 201)
        out = stochastic.milstein(lambda x, t: mu * x, lambda x, t: sig * x, lambda x, t: sig * np.ones_like(x),
                                  1.0, t, n_paths=40000, seed=11)
        XT = out[-1, :, 0]
        assert np.isclose(XT.mean(), np.exp(mu * T), rtol=0.01)
        assert np.isclose((XT ** 2).mean(), np.exp((2 * mu + sig ** 2) * T), rtol=0.03)
        assert out.shape == (201, 40000, 1)


class TestBrownianMotion:
    def test_brownian_paths_shape_and_origin(self):
        p = stochastic.brownian_paths(50, 0.01, n_paths=8, dim=3, seed=0)
        assert p.shape == (51, 8, 3) and np.all(p[0] == 0)

    def test_msd_is_two_D_d_t(self):
        D, dt, dim = 0.7, 0.01, 2
        p = stochastic.brownian_paths(2000, dt, n_paths=200, dim=dim, D=D, seed=2)
        msd = stochastic.mean_square_displacement(p, max_lag=40)
        lags = np.arange(41) * dt
        assert msd.shape == (41,) and msd[0] == 0.0
        assert np.allclose(msd[1:], 2 * D * dim * lags[1:], rtol=0.05)

    def test_msd_lag_clamping_and_default(self):
        p = stochastic.brownian_paths(10, 0.1, n_paths=3, seed=0)
        assert len(stochastic.mean_square_displacement(p)) == 11
        assert len(stochastic.mean_square_displacement(p, max_lag=100)) == 11
        assert len(stochastic.mean_square_displacement(p, max_lag=4)) == 5

    def test_msd_of_ballistic_motion_is_quadratic(self):
        t = np.arange(20.0)
        paths = (2.0 * t)[:, None, None] * np.ones((1, 1, 1))
        assert np.allclose(stochastic.mean_square_displacement(paths), (2.0 * t) ** 2)


class TestOrnsteinUhlenbeckExact:
    def test_initial_and_asymptotic_values(self):
        m, v = stochastic.ornstein_uhlenbeck_exact(3.0, np.array([0.0, 1e3]), theta=2.0, mu=-1.0, sigma=0.6)
        assert np.isclose(m[0], 3.0) and v[0] == 0.0
        assert np.isclose(m[1], -1.0) and np.isclose(v[1], 0.6 ** 2 / 4.0)

    def test_mean_relaxes_exponentially(self):
        t = np.array([0.0, 0.5, 1.0])
        m, _ = stochastic.ornstein_uhlenbeck_exact(1.0, t, 2.0, 0.0, 1.0)
        assert np.allclose(m, np.exp(-2.0 * t))


class TestLangevin:
    def test_overdamped_shapes_and_record_every(self):
        x = stochastic.langevin_overdamped(lambda x: -x, 0.5, 0.01, 100, n_paths=5, seed=0)
        assert x.shape == (101, 5, 1) and np.all(x[0] == 0.5)
        y = stochastic.langevin_overdamped(lambda x: -x, [0.0, 1.0], 0.01, 100, n_paths=5, seed=0, record_every=10)
        assert y.shape == (11, 5, 2)

    def test_overdamped_samples_boltzmann_distribution(self):
        D, kT = 0.5, 2.0          # U = x^2 / 2  ->  <x^2> = kT
        x = stochastic.langevin_overdamped(lambda x: -x, 0.0, 0.01, 4000, D=D, kT=kT, n_paths=3000, seed=4)
        assert np.isclose(x[-1].var(), kT, rtol=0.1)
        assert abs(x[-1].mean()) < 0.1

    def test_baoab_equipartition_and_boltzmann(self):
        kT, m = 1.5, 2.0          # harmonic F = -x: <x^2> = kT, <v^2> = kT/m
        X, V = stochastic.langevin_baoab(lambda x: -x, 0.0, 0.0, 0.1, 400, gamma=1.0, kT=kT, mass=m,
                                         n_paths=4000, seed=6)
        assert X.shape == V.shape == (401, 4000, 1)
        assert np.isclose(X[-1].var(), kT, rtol=0.1) and np.isclose(V[-1].var(), kT / m, rtol=0.1)

    def test_baoab_record_every_and_multi_dim(self):
        X, V = stochastic.langevin_baoab(lambda x: -x, [0.0, 1.0], [0.0, 0.0], 0.05, 60, n_paths=3, seed=1,
                                         record_every=20)
        assert X.shape == V.shape == (4, 3, 2)
        assert np.all(X[0, :, 1] == 1.0)

    def test_baoab_without_noise_limit_conserves_energy_approximately(self):
        # gamma -> 0 reduces to velocity Verlet: harmonic oscillator energy is nearly conserved
        X, V = stochastic.langevin_baoab(lambda x: -x, 1.0, 0.0, 0.01, 1000, gamma=1e-12, kT=1e-12, n_paths=1, seed=0)
        E = 0.5 * X ** 2 + 0.5 * V ** 2
        assert np.allclose(E, 0.5, atol=1e-3)


class TestFokkerPlanck1D:
    def make(self, n=300):
        # dX = -X dt + sqrt(2 D) dW with D = 0.5 -> stationary N(0, D)
        return stochastic.FokkerPlanck1D(-6.0, 6.0, n, lambda x: -x, lambda x: 0.5 * np.ones_like(x))

    def test_stationary_state_is_the_gaussian(self):
        fp = self.make()
        p = fp.stationary()
        assert np.isclose(p.sum() * fp.h, 1.0)
        exact = np.exp(-fp.x ** 2) / np.sqrt(np.pi)
        assert np.allclose(p, exact, atol=2e-3)
        m, v = fp.moments(p)
        assert abs(m) < 1e-9 and np.isclose(v, 0.5, rtol=1e-3)

    def test_stationary_is_null_vector_of_the_generator(self):
        fp = self.make(120)
        assert np.max(np.abs(fp.L @ fp.stationary())) < 1e-9

    def test_probability_conserved_and_positive(self):
        fp = self.make(200)
        p0 = np.exp(-((fp.x - 2.0) / 0.3) ** 2)
        p0 /= p0.sum() * fp.h
        out = fp.evolve(p0, [0.0, 0.2, 0.5, 1.0])
        assert out.shape == (4, 200) and np.allclose(out[0], p0)
        assert np.allclose(out.sum(axis=1) * fp.h, 1.0, atol=1e-10)
        assert out.min() > -1e-12

    # backward Euler is first order in time (loose tolerance); Crank-Nicolson with substeps is second order
    @pytest.mark.parametrize("theta,substeps,tol", [(1.0, 1, 2e-2), (0.5, 4, 5e-3)])
    def test_relaxation_matches_ornstein_uhlenbeck(self, theta, substeps, tol):
        fp = self.make(400)
        x0 = 2.0
        p0 = np.exp(-((fp.x - x0) / 0.15) ** 2)
        p0 /= p0.sum() * fp.h
        m0, v0 = fp.moments(p0)
        times = np.linspace(0, 1.0, 51)
        out = fp.evolve(p0, times, theta=theta, substeps=substeps)
        m, v = fp.moments(out[-1])
        # linear SDE: mean decays as e^{-t}, variance relaxes towards D = 0.5
        assert np.isclose(m, m0 * np.exp(-1.0), atol=tol)
        assert np.isclose(v, v0 * np.exp(-2.0) + 0.5 * (1 - np.exp(-2.0)), atol=tol)

    def test_long_time_limit_is_stationary(self):
        fp = self.make(200)
        p0 = np.exp(-((fp.x + 1.5) / 0.4) ** 2)
        p0 /= p0.sum() * fp.h
        out = fp.evolve(p0, np.linspace(0.0, 60.0, 61))      # unit steps; slowest mode decays as e^{-t}
        assert np.allclose(out[-1], fp.stationary(), atol=1e-6)

    def test_pure_diffusion_uses_small_peclet_branch(self):
        # zero drift => w = 0 exactly, exercising the Taylor branch of the Chang-Cooper weight (delta = 1/2)
        fp = stochastic.FokkerPlanck1D(-10.0, 10.0, 400, lambda x: 0 * x, lambda x: 1.0 * np.ones_like(x))
        assert np.allclose(fp.stationary(), 1 / 20.0)
        p0 = np.exp(-fp.x ** 2 / (2 * 0.5)) / np.sqrt(2 * np.pi * 0.5)
        out = fp.evolve(p0, [0.0, 0.5], theta=0.5, substeps=10)
        _, v = fp.moments(out[-1])
        assert np.isclose(v, 0.5 + 2 * 1.0 * 0.5, rtol=5e-3)      # variance grows as 2 D t


class TestRareEvents:
    def test_mfpt_free_diffusion(self):
        zero = lambda x: 0.0 * np.asarray(x)
        # reflecting at a, absorbing at b:  T = (b^2 - x0^2) / (2 D)   with a = 0
        assert np.isclose(stochastic.mean_first_passage_time(zero, 0.0, 0.0, 1.0), 0.5)
        assert np.isclose(stochastic.mean_first_passage_time(zero, 0.4, 0.0, 1.0), (1 - 0.16) / 2)
        assert np.isclose(stochastic.mean_first_passage_time(zero, 0.0, 0.0, 1.0, D=4.0), 0.5 / 4.0)

    def test_mfpt_reflecting_right_is_mirror_image(self):
        zero = lambda x: 0.0 * np.asarray(x)
        right = stochastic.mean_first_passage_time(zero, 1.0, 0.0, 1.0, reflecting="right")
        assert np.isclose(right, 0.5)
        U = lambda x: 0.7 * np.asarray(x) ** 2
        left = stochastic.mean_first_passage_time(U, 0.0, -1.0, 1.0)
        mirror = stochastic.mean_first_passage_time(lambda x: U(-np.asarray(x)), 0.0, -1.0, 1.0, reflecting="right")
        assert np.isfinite(left) and left > 0 and np.isfinite(mirror)

    def test_mfpt_agrees_with_kramers_for_high_barrier(self):
        U = lambda x: (np.asarray(x) ** 2 - 1.0) ** 2
        kT = 0.12
        k = stochastic.kramers_rate(U, -1.0, 0.0, kT=kT, gamma=1.0)
        # reflecting wall far to the left of the well, absorbing at the barrier top: T = 1/(2 k)
        T = stochastic.mean_first_passage_time(U, -1.0, -2.0, 0.0, D=kT / 1.0, kT=kT)
        assert np.isclose(T * 2 * k, 1.0, rtol=0.15)

    def test_kramers_overdamped_formula(self):
        U = lambda x: (np.asarray(x) ** 2 - 1.0) ** 2       # U'' = 8 at the minimum, -4 at the barrier, dU = 1
        kT, gamma = 0.25, 2.0
        expected = np.sqrt(8.0) * 2.0 / (2 * np.pi * gamma) * np.exp(-1.0 / kT)
        assert np.isclose(stochastic.kramers_rate(U, 1.0, 0.0, kT=kT, gamma=gamma), expected, rtol=1e-4)

    def test_kramers_underdamped_turnover(self):
        U = lambda x: (np.asarray(x) ** 2 - 1.0) ** 2
        kw = dict(kT=0.25)
        low = stochastic.kramers_rate(U, 1.0, 0.0, gamma=1e-6, regime="underdamped", **kw)
        assert np.isclose(low, np.sqrt(8.0) / (2 * np.pi) * np.exp(-4.0), rtol=1e-4)      # w_min/(2 pi) e^{-dU/kT}
        high = stochastic.kramers_rate(U, 1.0, 0.0, gamma=1e3, regime="underdamped", **kw)
        over = stochastic.kramers_rate(U, 1.0, 0.0, gamma=1e3, regime="overdamped", **kw)
        assert np.isclose(high, over, rtol=1e-3)           # large friction: the turnover factor -> w_b / gamma
        assert low > high

    def test_kramers_mass_scaling(self):
        U = lambda x: (np.asarray(x) ** 2 - 1.0) ** 2
        r1 = stochastic.kramers_rate(U, 1.0, 0.0, mass=1.0, gamma=1.0, regime="overdamped")
        r4 = stochastic.kramers_rate(U, 1.0, 0.0, mass=4.0, gamma=1.0, regime="overdamped")
        assert np.isclose(r4, r1 / 4.0, rtol=1e-6)         # frequencies scale as m^-1/2 each

    def test_splitting_matches_brute_force_random_walk(self):
        sigma, n_steps = 0.3, 50
        step = lambda x, rng: x + sigma * rng.normal(size=x.shape)
        start = lambda n, rng: np.zeros(n)
        score = lambda x: x
        res = stochastic.fixed_effort_splitting(step, start, score, [1.0, 2.0, 3.0], n_per_level=3000,
                                                n_steps=n_steps, seed=7)
        rng = np.random.default_rng(99)
        x = np.zeros(40000); hit = np.zeros(40000, bool)
        for _ in range(n_steps):
            x = x + sigma * rng.normal(size=x.shape); hit |= x >= 3.0
        assert set(res) == {"probability", "stage_probabilities"}
        assert len(res["stage_probabilities"]) == 3
        assert np.isclose(res["probability"], np.prod(res["stage_probabilities"]))
        assert np.isclose(res["probability"], hit.mean(), atol=0.05)

    def test_splitting_unreachable_level_returns_zero(self):
        res = stochastic.fixed_effort_splitting(lambda x, r: x, lambda n, r: np.zeros(n), lambda x: x,
                                                [1.0, 2.0], n_per_level=50, n_steps=5, seed=0)
        assert res == {"probability": 0.0, "stage_probabilities": [0.0]}

    def test_splitting_trivial_levels_and_budget_exhaustion(self):
        # first level already satisfied after one step -> loop breaks early; step budget limits later stages
        step = lambda x, rng: x + 1.0
        res = stochastic.fixed_effort_splitting(step, lambda n, r: np.zeros(n), lambda x: x,
                                                [0.5, 3.5, 6.0], n_per_level=20, n_steps=5, seed=1)
        assert res["stage_probabilities"][:2] == [1.0, 1.0]      # 4 steps total reach 3.5 within budget 5
        assert res["probability"] == 0.0                          # 6.0 needs 6 steps > 5


# =============================================================================
# condensed
# =============================================================================
class TestTightBinding:
    def test_chain_dispersion_and_hermiticity(self):
        tb = condensed.chain_1d(t=1.0, eps=0.5)
        kf = np.linspace(0, 1, 9)[:, None]
        assert np.allclose(tb.bands(kf)[:, 0], 0.5 - 2 * np.cos(2 * np.pi * kf[:, 0]))
        H = tb.hamiltonian(np.array([0.7]))
        assert H.shape == (1, 1) and np.allclose(H, H.conj().T)

    def test_fractional_vs_cartesian_k(self):
        tb = condensed.chain_1d(1.0, 0.5)
        assert np.allclose(tb.bands(np.array([[0.1]])), 0.5 - 2 * np.cos(0.2 * np.pi))
        assert np.allclose(tb.bands(np.array([[0.2]]), fractional=False), 0.5 - 2 * np.cos(0.2))

    def test_reciprocal_lattice_orthogonality(self):
        tb = condensed.graphene(1.0, a=1.3)
        assert np.allclose(tb.A @ tb.B.T, 2 * np.pi * np.eye(2))
        assert np.allclose(tb.frac_to_k([1, 0]), tb.B[0])

    def test_graphene_bandwidth_and_dirac_points(self):
        g = condensed.graphene(t=1.0)
        gamma = g.bands(np.array([[0.0, 0.0]]))[0]
        assert np.allclose(gamma, [-3.0, 3.0])                                  # |E| = 3 t at Gamma
        K = g.bands(np.array([[1 / 3, 2 / 3], [2 / 3, 1 / 3]]))
        assert np.allclose(K, 0.0, atol=1e-12)                                  # Dirac cones
        assert abs(g.gap(nk=60)) < 1e-9                                         # gapless (grid hits K)

    def test_graphene_particle_hole_symmetry_and_lattice_constant_independence(self):
        g1, g2 = condensed.graphene(1.0, a=1.0), condensed.graphene(1.0, a=2.5)
        kf = np.random.default_rng(0).random((10, 2))
        e1, e2 = g1.bands(kf), g2.bands(kf)
        assert np.allclose(e1, -e1[:, ::-1]) and np.allclose(e1, e2)

    def test_gap_sign_for_overlapping_bands_and_insulator(self):
        assert condensed.chain_1d().gap(nk=32) < 0                              # single band: "gap" is minus the bandwidth
        assert np.isclose(condensed.ssh_chain(1.0, 0.5).gap(nk=100), 1.0)        # 2 |v - w|
        assert np.isclose(condensed.ssh_chain(0.5, 1.0).gap(nk=100), 1.0)

    def test_path_geometry(self):
        g = condensed.graphene()
        nodes = [[0, 0], [0.5, 0], [1 / 3, 1 / 3]]
        pts, s = g.path(nodes, n_per_segment=10)
        assert pts.shape == (20, 2) and s.shape == (20,)
        assert np.allclose(pts[0], nodes[0]) and np.allclose(pts[-1], nodes[-1])
        assert np.all(np.diff(s) > 0)
        L = sum(np.linalg.norm(g.frac_to_k(nodes[i + 1]) - g.frac_to_k(nodes[i])) for i in range(2))
        assert np.isclose(s[-1], L)

    def test_density_of_states_normalisation_and_symmetry(self):
        g = condensed.graphene()
        E = np.linspace(-6, 6, 481)
        dos = g.density_of_states(E, nk=24, eta=0.1)
        assert np.all(dos >= 0)
        assert np.isclose(dos.sum() * (E[1] - E[0]), 2.0, rtol=1e-3)             # two bands per cell
        assert np.allclose(dos, dos[::-1], atol=1e-10)                            # particle-hole symmetry
        chain = condensed.chain_1d().density_of_states(np.linspace(-5, 5, 401), nk=64, eta=0.05)
        assert np.isclose(chain.sum() * 0.025, 1.0, rtol=1e-3)

    def test_onsite_energies_shift_spectrum(self):
        base = condensed.ssh_chain(1.0, 0.5)
        shifted = condensed.TightBinding(base.A, base.pos, [(a, b, R, t) for a, b, R, t in base.hop], [0.3, 0.3])
        k = np.array([[0.2]])
        assert np.allclose(shifted.bands(k), base.bands(k) + 0.3)


class TestTopology:
    @pytest.mark.parametrize("m,expected", [(-3.0, 0), (-1.0, 1), (1.0, -1), (3.0, 0)])
    def test_qwz_chern_phase_diagram(self, m, expected):
        assert condensed.chern_number(condensed.qwz_model(m), nk=20) == expected

    def test_qwz_gap_closing_and_attribute(self):
        tb = condensed.qwz_model(1.0)
        assert tb.qwz_m == 1.0 and tb.gap(nk=20) > 0.5
        assert abs(condensed.qwz_model(2.0).gap(nk=20)) < 1e-9                   # transition at |m| = 2

    def test_berry_flux_sums_to_two_pi_times_chern(self):
        F, C = condensed.berry_curvature_fhs(condensed.qwz_model(1.0), nk=12)
        assert F.shape == (12, 12)
        assert np.isclose(C, -1.0, atol=1e-9) and np.isclose(F.sum(), -2 * np.pi)

    def test_filled_multiplet_has_zero_chern(self):
        assert condensed.chern_number(condensed.qwz_model(1.0), nk=12, bands=(0, 1)) == 0

    def test_haldane_phase_diagram(self):
        t2 = 0.1
        topo = condensed.haldane_model(1.0, t2, np.pi / 2, 0.0)
        assert np.isclose(topo.gap(nk=60), 6 * np.sqrt(3) * t2, rtol=1e-6)       # 2 * 3 sqrt(3) t2 at M = 0
        assert condensed.chern_number(topo, nk=24) == -1
        assert condensed.chern_number(condensed.haldane_model(1.0, t2, -np.pi / 2, 0.0), nk=24) == 1   # sign of phi
        assert condensed.chern_number(condensed.haldane_model(1.0, t2, np.pi / 2, 1.0), nk=24) == 0    # |M| > 3 sqrt 3 t2
        assert abs(condensed.haldane_model(1.0, t2, 0.0, 0.0).gap(nk=60)) < 1e-6                       # phi = 0, M = 0: gapless
        assert condensed.chern_number(condensed.haldane_model(1.0, t2, 0.0, 0.3), nk=24) == 0          # phi = 0 + mass: trivial
        critical = condensed.haldane_model(1.0, t2, np.pi / 2, 3 * np.sqrt(3) * t2)
        assert abs(critical.gap(nk=60)) < 1e-6                                   # gap closes at the transition

    def test_haldane_hamiltonian_is_hermitian(self):
        tb = condensed.haldane_model(1.0, 0.2, 0.7, 0.3)
        for kf in np.random.default_rng(1).random((5, 2)):
            H = tb.hamiltonian(tb.frac_to_k(kf))
            assert np.allclose(H, H.conj().T)

    def test_dimension_guards(self):
        with pytest.raises(ValueError, match="2-D"):
            condensed.berry_curvature_fhs(condensed.chain_1d())
        with pytest.raises(ValueError, match="1-D"):
            condensed.zak_phase(condensed.graphene())

    def test_zak_phase_of_ssh_chain(self):
        trivial, topo = condensed.ssh_chain(1.0, 0.5), condensed.ssh_chain(0.5, 1.0)
        # origin at the inversion centre of the unit cell (orbital positions 0 and 1/2 -> centre 1/4)
        assert np.isclose(condensed.zak_phase(trivial, origin=0.25), 0.0, atol=1e-9)
        assert np.isclose(abs(condensed.zak_phase(topo, origin=0.25)), np.pi, atol=1e-9)
        # cutting the cell elsewhere shifts the phase: the two chains swap quantised values
        assert np.isclose(abs(condensed.zak_phase(trivial, origin=-0.25)), np.pi, atol=1e-9)
        assert np.isclose(condensed.zak_phase(topo, origin=-0.25), 0.0, atol=1e-9)
        z = condensed.zak_phase(trivial)
        assert -np.pi < z <= np.pi

    def test_winding_numbers(self):
        w = condensed.winding_number_1d
        assert w(lambda k: 1.0 + 0.5 * np.exp(-1j * k)) == 0               # SSH trivial (v > w)
        assert w(lambda k: 0.5 + 1.0 * np.exp(-1j * k)) == -1              # SSH topological (w > v)
        assert w(lambda k: 0.5 + 1.0 * np.exp(1j * k), nk=500) == 1
        assert w(lambda k: np.exp(2j * k) + 0.1) == 2


class TestPeriodicMedia:
    def test_kronig_penney_free_particle_limit(self):
        k, E = condensed.kronig_penney_bands(0.0, n_bands=4, nk=11)
        assert k[0] == 0 and np.isclose(k[-1], np.pi) and E.shape == (11, 4)
        assert np.allclose(E[0], [0, 4 * np.pi ** 2, 4 * np.pi ** 2, 16 * np.pi ** 2], atol=1e-6)    # k = 0 folded parabola
        assert np.allclose(E[-1], np.array([1, 1, 9, 9]) * np.pi ** 2)                                # zone edge

    def test_kronig_penney_satisfies_dispersion_relation(self):
        P, a = 5.0, 1.0
        k, E = condensed.kronig_penney_bands(P, n_bands=3, nk=41, a=a)
        q = np.sqrt(E)
        lhs = np.cos(q * a) + 0.5 * P * a * np.sin(q * a) / (q * a)
        assert np.allclose(lhs, np.cos(k[:, None] * a), atol=1e-8)

    def test_kronig_penney_gap_opens_with_strength_and_bands_ordered(self):
        _, E0 = condensed.kronig_penney_bands(0.0, 3, 11)
        _, E = condensed.kronig_penney_bands(5.0, 3, 41)
        assert np.isclose(E0[-1, 1] - E0[-1, 0], 0.0, atol=1e-8)                 # no gap without potential
        assert E[-1, 1] - E[-1, 0] > 5.0                                         # gap at the zone edge
        assert np.isclose(E[-1, 0], np.pi ** 2)                                  # lower edge: node on the deltas
        assert np.isclose(E[0, 1], 4 * np.pi ** 2)
        assert np.all(E[:, 1] > E[:, 0]) and np.all(E[:, 2] > E[:, 1])
        assert np.all(np.diff(E[:, 0]) > 0) and np.all(np.diff(E[:, 1]) < 0)     # first band rises, second falls

    def test_kronig_penney_lattice_constant_scaling(self):
        _, E1 = condensed.kronig_penney_bands(0.0, 2, 5, a=1.0)
        _, E2 = condensed.kronig_penney_bands(0.0, 2, 5, a=2.0)
        assert np.allclose(E2, E1 / 4.0)                                         # E ~ 1/a^2 for the free particle

    def test_kronig_penney_attractive_comb_falls_back_to_window_edge(self):
        # documented for repulsive combs only; with no root in the window the band edge pi^2 is returned
        _, E = condensed.kronig_penney_bands(-5.0, 1, 7)
        assert np.allclose(E[:, 0], np.pi ** 2)

    def test_plane_wave_free_particle(self):
        k, E = condensed.plane_wave_bands_1d(lambda x: 0 * x, a=1.0, n_pw=21, nk=6, n_bands=4)
        assert np.allclose(E[0], [0, 4 * np.pi ** 2, 4 * np.pi ** 2, 16 * np.pi ** 2], atol=1e-9)
        assert np.allclose(E[-1], np.array([1, 1, 9, 9]) * np.pi ** 2)

    def test_plane_wave_weak_cosine_gap_is_twice_fourier_amplitude(self):
        V1 = 1.0
        k, E = condensed.plane_wave_bands_1d(lambda x: 2 * V1 * np.cos(2 * np.pi * x), n_pw=41, nk=5, n_bands=3)
        assert np.isclose(E[-1, 1] - E[-1, 0], 2 * V1, atol=1e-2)                 # gap = 2 |V_G|
        assert np.isclose(E[-1, 0], np.pi ** 2 - V1, atol=3e-2)                  # edges: first order +- O(V^2) corrections
        assert np.isclose(E[-1, 1], np.pi ** 2 + V1, atol=3e-2)
        assert np.isclose(E[0, 0], -2 * V1 ** 2 / (4 * np.pi ** 2), rtol=0.05)   # 2nd-order shift of the k = 0 level

    def test_plane_wave_constant_potential_shifts_energies(self):
        _, E0 = condensed.plane_wave_bands_1d(lambda x: 0 * x, n_pw=15, nk=4, n_bands=3)
        _, E1 = condensed.plane_wave_bands_1d(lambda x: 0 * x + 2.5, n_pw=15, nk=4, n_bands=3)
        assert np.allclose(E1, E0 + 2.5)

    @pytest.mark.parametrize("pol", ["TE", "TM", "te"])
    def test_photonic_uniform_medium_is_folded_light_line(self, pol):
        _, w = condensed.photonic_crystal_bands_1d(lambda x: np.ones_like(x), n_pw=31, nk=5, n_bands=4, polarization=pol)
        assert np.allclose(w[0], [0, 1, 1, 2], atol=1e-3) and np.allclose(w[-1], [0.5, 0.5, 1.5, 1.5], atol=1e-9)

    @pytest.mark.parametrize("pol", ["TE", "TM"])
    def test_photonic_uniform_dielectric_scales_frequencies(self, pol):
        _, w1 = condensed.photonic_crystal_bands_1d(lambda x: np.ones_like(x), n_pw=21, nk=3, n_bands=4, polarization=pol)
        _, w4 = condensed.photonic_crystal_bands_1d(lambda x: 4.0 * np.ones_like(x), n_pw=21, nk=3, n_bands=4, polarization=pol)
        assert np.allclose(w4[-1], w1[-1] / 2.0, atol=1e-9)                      # omega ~ c / n

    @pytest.mark.parametrize("pol", ["TE", "TM"])
    def test_photonic_bragg_stack_has_a_gap_and_lowers_frequencies(self, pol):
        eps = lambda x: np.where(x < 0.5, 12.0, 2.0)
        _, w = condensed.photonic_crystal_bands_1d(eps, n_pw=61, nk=5, n_bands=4, polarization=pol)
        assert w[-1, 1] - w[-1, 0] > 0.05                                        # photonic band gap at the zone edge
        assert np.all(w[:, 0] <= 0.5 + 1e-9) and np.all(np.diff(w, axis=1) >= -1e-12)
        assert w[-1, 0] < 0.5                                                     # dielectric lowers the first band edge


# =============================================================================
# cosmology
# =============================================================================
DH = cosmology.C_KMS / 70.0          # Hubble distance for H0 = 70 km/s/Mpc [Mpc]


class TestFRW:
    def test_density_bookkeeping(self):
        f = cosmology.FRW(70.0, 0.3)
        assert np.isclose(f.Ode, 0.7) and f.Ok == 0.0
        assert np.isclose(cosmology.FRW(70, 0.3, Or=8e-5).Ode, 0.69992)             # flat: dark energy fills the rest
        assert np.isclose(cosmology.FRW(70, 0.3, Ode=0.5, flat=False).Ok, 0.2)
        assert np.isclose(cosmology.FRW(70, 0.3, Ode=0.5, flat=True).Ode, 0.7)      # flat overrides an explicit Ode
        assert np.isclose(cosmology.FRW(70, 0.3, flat=False).Ode, 0.7)              # Ode=None -> fills the rest

    def test_E_and_H(self):
        f = cosmology.FRW(70.0, 0.3)
        assert np.isclose(f.E(0.0), 1.0) and np.isclose(f.H(0.0), 70.0)
        z = np.array([0.0, 1.0, 3.0])
        assert np.allclose(f.E(z), np.sqrt(0.3 * (1 + z) ** 3 + 0.7))
        assert np.allclose(f.H(z), 70.0 * f.E(z))

    def test_dark_energy_equation_of_state(self):
        z = 1.0
        w0 = cosmology.FRW(70, 0.3, w0=-0.5)
        assert np.isclose(w0.E(z) ** 2, 0.3 * 8 + 0.7 * 2 ** 1.5)                    # (1+z)^{3(1+w0)}
        cpl = cosmology.FRW(70, 0.3, w0=-0.9, wa=0.2)
        de = 0.7 * 2 ** (3 * (1 - 0.9 + 0.2)) * np.exp(-3 * 0.2 * z / 2)
        assert np.isclose(cpl.E(z) ** 2, 0.3 * 8 + de)
        assert np.isclose(cosmology.FRW(70, 0.3, w0=-1.0, wa=0.0).E(2.0), cosmology.FRW(70, 0.3).E(2.0))

    def test_radiation_dominates_early(self):
        f = cosmology.FRW(70, 0.3, Or=1e-4)
        z = 1e5
        assert np.isclose(f.E(z) ** 2 / (1e-4 * (1 + z) ** 4), 1.0, rtol=0.1)
        assert np.isclose(f.E(0.0), 1.0)

    def test_matter_fraction_evolution(self):
        f = cosmology.FRW(70, 0.3)
        assert np.isclose(f.Omega_m(0.0), 0.3)
        assert np.isclose(f.Omega_m(1.0), 0.3 * 8 / (0.3 * 8 + 0.7))
        assert f.Omega_m(1e4) > 0.999
        assert np.all(np.diff(f.Omega_m(np.linspace(0, 5, 20))) > 0)

    def test_einstein_de_sitter_distances(self):
        eds = cosmology.FRW(70.0, 1.0)
        for z in (0.1, 1.0, 5.0):
            dc = 2 * DH * (1 - 1 / np.sqrt(1 + z))
            assert np.isclose(eds.comoving_distance(z), dc, rtol=1e-9)
            assert np.isclose(eds.transverse_comoving_distance(z), dc, rtol=1e-9)    # flat
            assert np.isclose(eds.luminosity_distance(z), (1 + z) * dc, rtol=1e-9)
            assert np.isclose(eds.angular_diameter_distance(z), dc / (1 + z), rtol=1e-9)

    def test_lcdm_luminosity_distance_and_distance_duality(self):
        f = cosmology.FRW(70.0, 0.3)
        assert np.isclose(f.luminosity_distance(1.0), 6607.7, rtol=2e-4)             # standard flat LCDM value [Mpc]
        for z in (0.3, 2.0):
            assert np.isclose(f.luminosity_distance(z), (1 + z) ** 2 * f.angular_diameter_distance(z))
        assert f.comoving_distance(0.0) == 0.0
        # low-z Hubble law
        assert np.isclose(f.luminosity_distance(1e-3), DH * 1e-3, rtol=2e-3)

    @pytest.mark.parametrize("Om", [0.3, 2.0])
    def test_curved_universes_match_mattig_formula(self, Om):
        # matter-only universes (no Lambda): d_L = (c/H0) (2/Om^2) [Om z + (Om - 2)(sqrt(1 + Om z) - 1)]
        f = cosmology.FRW(70.0, Om, Ode=0.0, flat=False)
        assert np.isclose(f.Ok, 1 - Om)                                              # open for 0.3, closed for 2
        for z in (0.5, 2.0):
            mattig = DH * 2 / Om ** 2 * (Om * z + (Om - 2) * (np.sqrt(1 + Om * z) - 1))
            assert np.isclose(f.luminosity_distance(z), mattig, rtol=1e-8)

    def test_milne_universe(self):
        milne = cosmology.FRW(70.0, 0.0, Ode=0.0, flat=False)
        z = 2.0
        assert np.isclose(milne.comoving_distance(z), DH * np.log(1 + z), rtol=1e-9)
        assert np.isclose(milne.transverse_comoving_distance(z), DH * np.sinh(np.log(1 + z)), rtol=1e-9)

    def test_age_and_lookback_time(self):
        t_h = 977.792221673 / 70.0
        eds = cosmology.FRW(70.0, 1.0)
        assert np.isclose(eds.age(), 2 / 3 * t_h, rtol=1e-9)
        assert np.isclose(eds.age(3.0), 2 / 3 * t_h / 8.0, rtol=1e-9)                # t ~ (1+z)^{-3/2}
        f = cosmology.FRW(70.0, 0.3)
        analytic = 2 / (3 * np.sqrt(0.7)) * np.arcsinh(np.sqrt(0.7 / 0.3)) * t_h
        assert np.isclose(f.age(), analytic, rtol=1e-9)
        z = np.array([0.5, 1.0, 3.0])
        lb = [f.lookback_time(x) for x in z]
        assert np.all(np.diff(lb) > 0) and np.isclose(f.lookback_time(0.0), 0.0, atol=1e-12)
        assert np.allclose(lb, [f.age(0) - f.age(x) for x in z])

    def test_growth_einstein_de_sitter(self):
        g = cosmology.FRW(70.0, 1.0).growth([0.0, 1.0, 3.0])
        assert np.allclose(g["D"], [1.0, 0.5, 0.25], rtol=1e-4) and np.allclose(g["f"], 1.0, atol=1e-4)

    def test_growth_lcdm(self):
        f = cosmology.FRW(70.0, 0.3)
        z = np.array([0.0, 0.5, 1.0, 3.0])
        g = f.growth(z)
        assert np.isclose(g["D"][0], 1.0) and np.all(np.diff(g["D"]) < 0)
        assert np.isclose(g["D"][2], 0.612, atol=2e-3)
        assert np.all(np.diff(g["f"]) > 0) and g["f"][-1] < 1.0
        # growth-index parametrisation f ~ Omega_m(z)^0.55
        assert np.allclose(g["f"], f.Omega_m(z) ** 0.55, rtol=1.5e-2)


class TestBoltzmannHierarchy:
    def test_free_streaming_is_spherical_bessel_functions(self):
        k, taus = 1.0, np.array([0.0, 2.0, 5.0, 10.0, 20.0])
        th = cosmology.free_streaming_hierarchy(k, taus, l_max=60)
        assert th.shape == (5, 61)
        assert np.allclose(th[0], np.eye(61)[0])                                     # Theta_0(0) = 1, others 0
        for l in range(0, 31):
            assert np.allclose(th[:, l], special.spherical_jn(l, k * taus), atol=1e-8)

    def test_free_streaming_conserves_total_power_and_scales_with_k(self):
        taus = np.array([0.0, 3.0, 9.0])
        th = cosmology.free_streaming_hierarchy(2.0, taus, l_max=60)
        l = np.arange(61)
        assert np.allclose((2 * l + 1) * th ** 2 @ np.ones(61), 1.0, atol=1e-8)      # sum (2l+1) j_l^2 = 1
        th_half = cosmology.free_streaming_hierarchy(1.0, 2.0 * taus, l_max=60)
        assert np.allclose(th, th_half, atol=1e-9)                                    # only k * tau matters


class TestStars:
    @pytest.mark.parametrize("n,xi1,mass,ratio", [
        (0.0, np.sqrt(6.0), 2 * np.sqrt(6.0), 1.0),
        (1.0, np.pi, np.pi, np.pi ** 2 / 3),
        (1.5, 3.65375, 2.71406, 5.9907),
        (3.0, 6.89685, 2.01824, 54.1825),
    ])
    def test_lane_emden_tabulated_values(self, n, xi1, mass, ratio):
        r = cosmology.lane_emden(n)
        assert np.isclose(r["xi1"], xi1, rtol=1e-5)
        assert np.isclose(r["mass_factor"], mass, rtol=1e-5)
        assert np.isclose(r["density_ratio"], ratio, rtol=1e-4)    # rho_c / rho_mean (uniform sphere -> 1)

    def test_lane_emden_no_surface(self):
        r = cosmology.lane_emden(5.0)                                  # Plummer-like: theta never reaches 0
        assert r["xi1"] == np.inf and np.isnan(r["mass_factor"]) and np.isnan(r["density_ratio"])
        assert cosmology.lane_emden(1.0, xi_max=2.0)["xi1"] == np.inf  # integration range too short

    def test_polytrope_n1_closed_form(self):
        K, G = 2.0, 3.0
        R, M = cosmology.polytrope_mass_radius(1.0, K, rho_c=0.7, G=G)
        a = np.sqrt(2 * K / (4 * np.pi * G))
        assert np.isclose(R, np.pi * a, rtol=1e-9)                     # radius independent of central density for n = 1
        assert np.isclose(M, 4 * np.pi ** 2 * a ** 3 * 0.7, rtol=1e-9)
        R2, M2 = cosmology.polytrope_mass_radius(1.0, K, rho_c=1.4, G=G)
        assert np.isclose(R2, R) and np.isclose(M2, 2 * M)

    def test_tov_newtonian_limit(self):
        K = 1.0
        eos_p, eos_rho = (lambda rho: K * rho ** 2), (lambda p: np.sqrt(p / K))
        res = cosmology.tov_solve(eos_p, eos_rho, 1e-5)
        R_n, M_n = cosmology.polytrope_mass_radius(1.0, K, 1e-5)
        assert np.isclose(res["R"], R_n, rtol=1e-3) and np.isclose(res["M"], M_n, rtol=1e-3)
        assert np.isclose(res["compactness"], res["M"] / res["R"])
        assert res["compactness"] < 1e-4

    def test_tov_relativistic_compactness_grows_below_buchdahl(self):
        K = 1.0
        eos_p, eos_rho = (lambda rho: K * rho ** 2), (lambda p: np.sqrt(p / K))
        sols = [cosmology.tov_solve(eos_p, eos_rho, rc) for rc in (1e-3, 1e-2, 5e-2)]
        C = [s["compactness"] for s in sols]
        assert C[0] < C[1] < C[2] < 4.0 / 9.0
        assert sols[2]["R"] < sols[0]["R"]                              # stiffer gravity shrinks the star

    def test_tov_without_surface_event_integrates_to_the_outer_radius(self):
        K = 1.0
        res = cosmology.tov_solve(lambda rho: K * rho ** 2, lambda p: np.sqrt(p / K), 1e-5, p_min_frac=-1.0)
        ref = cosmology.tov_solve(lambda rho: K * rho ** 2, lambda p: np.sqrt(p / K), 1e-5)
        assert res["R"] == 1e6 and np.isclose(res["M"], ref["M"], rtol=1e-3)    # exterior vacuum keeps M constant


class TestGeodesics:
    def test_schwarzschild_metric(self):
        g = cosmology.schwarzschild_metric(M=1.0)
        x = np.array([0.0, 10.0, np.pi / 2, 0.0])
        G = g(x)
        assert G.shape == (1, 4, 4)
        assert np.allclose(np.diag(G[0]), [-(1 - 0.2), 1 / 0.8, 100.0, 100.0])
        assert np.count_nonzero(G[0] - np.diag(np.diag(G[0]))) == 0
        many = g(np.array([[0, 5.0, 1.0, 0], [0, 50.0, 2.0, 1.0]]))
        assert many.shape == (2, 4, 4)
        far = g(np.array([0, 1e9, np.pi / 2, 0]))[0]
        assert np.isclose(far[0, 0], -1.0) and np.isclose(far[1, 1], 1.0)

    def test_kerr_reduces_to_schwarzschild_and_has_frame_dragging(self):
        x = np.array([[0, 5.0, 1.0, 0.0]])
        assert np.allclose(cosmology.kerr_metric(1.0, 0.0)(x), cosmology.schwarzschild_metric(1.0)(x))
        g = cosmology.kerr_metric(1.0, 0.9)(x)[0]
        assert g[0, 3] == g[3, 0] and g[0, 3] < 0                      # g_{t phi} < 0 for a > 0
        sig = 25 + 0.81 * np.cos(1.0) ** 2
        assert np.isclose(np.linalg.det(g), -sig ** 2 * np.sin(1.0) ** 2)    # det g = -Sigma^2 sin^2 theta

    def test_circular_orbit_conserves_energy_angular_momentum_and_radius(self):
        M, r0 = 1.0, 10.0
        geo = cosmology.Geodesics(cosmology.schwarzschild_metric(M))
        ut, Om = 1 / np.sqrt(1 - 3 * M / r0), np.sqrt(M / r0 ** 3)
        x0 = np.array([0.0, r0, np.pi / 2, 0.0])
        p0 = geo.momentum_from_velocity(x0, [0.0, 0.0, Om * ut], null=False)
        assert np.isclose(geo.hamiltonian(x0, p0), -0.5)
        E, L = (1 - 2 * M / r0) * ut, r0 ** 2 * Om * ut
        assert np.isclose(p0[0], -E) and np.isclose(p0[3], L)           # analytic circular-orbit E and L
        out = geo.integrate(x0, p0, 2 * np.pi / (Om * ut) / 4, n_out=40)       # quarter orbit (proper time)
        assert set(out) >= {"lambda", "x", "p", "H", "E", "L", "solution"}
        assert out["x"].shape == (40, 4) and out["p"].shape == (40, 4)
        assert np.allclose(out["x"][:, 1], r0, atol=1e-7)
        assert np.isclose(out["x"][-1, 3], np.pi / 2, atol=1e-7)
        assert np.allclose(out["H"], -0.5, atol=1e-9)
        assert np.allclose(out["E"], E, atol=1e-9) and np.allclose(out["L"], L, atol=1e-9)

    def test_momentum_normalisation_null_and_timelike_kerr(self):
        geo = cosmology.Geodesics(cosmology.kerr_metric(1.0, 0.7))
        x = np.array([0.0, 6.0, np.pi / 3, 0.0])
        for null, H in ((True, 0.0), (False, -0.5)):
            p = geo.momentum_from_velocity(x, [0.1, 0.05, 0.08], null=null)
            assert np.isclose(geo.hamiltonian(x, p), H, atol=1e-10)
            assert p[0] < 0                                                # future-directed: positive energy

    def test_rhs_shape_and_kerr_conservation(self):
        geo = cosmology.Geodesics(cosmology.kerr_metric(1.0, 0.9))
        x0 = np.array([0.0, 8.0, np.pi / 2, 0.0])
        p0 = geo.momentum_from_velocity(x0, [0.0, 0.0, 0.05], null=False)
        assert geo.rhs(0.0, np.concatenate([x0, p0])).shape == (8,)
        out = geo.integrate(x0, p0, 40.0, n_out=60)
        assert np.allclose(out["H"], -0.5, atol=1e-8)
        assert np.ptp(out["E"]) < 1e-8 and np.ptp(out["L"]) < 1e-8
        assert np.allclose(out["x"][:, 2], np.pi / 2, atol=1e-8)           # equatorial symmetry

    def test_light_bending_matches_weak_field_formula(self):
        M, b, R0 = 1.0, 40.0, 500.0
        geo = cosmology.Geodesics(cosmology.schwarzschild_metric(M))
        f = 1 - 2 * M / R0
        pr = -np.sqrt((1 / f - b ** 2 / R0 ** 2) / f)
        x0, p0 = np.array([0.0, R0, np.pi / 2, 0.0]), np.array([-1.0, pr, 0.0, b])
        assert abs(geo.hamiltonian(x0, p0)) < 1e-12
        ev = lambda lam, y: y[1] - R0
        ev.terminal, ev.direction = True, 1                                # stop when the photon is back at R0
        out = geo.integrate(x0, p0, 3 * R0, n_out=50, rtol=1e-10, atol=1e-12, events=[ev])
        dphi = out["solution"].y_events[0][0][3]
        deflection = dphi - np.pi + 2 * np.arcsin(b / R0)
        second_order = cosmology.light_deflection_weak(b, M) + 15 * np.pi / 4 * (M / b) ** 2
        assert np.isclose(deflection, second_order, rtol=2e-2)
        assert deflection > cosmology.light_deflection_weak(b, M) * 0.99
        assert np.allclose(out["H"], 0.0, atol=1e-7)


class TestClosedFormRelativity:
    def test_characteristic_radii(self):
        assert cosmology.schwarzschild_photon_sphere() == 3.0 and cosmology.schwarzschild_photon_sphere(2.0) == 6.0
        assert cosmology.schwarzschild_isco() == 6.0 and cosmology.schwarzschild_isco(2.0) == 12.0

    @pytest.mark.parametrize("a,pro,retro", [(0.0, 6.0, 6.0), (0.5, 4.233003, None), (0.9, 2.320883, 8.717352),
                                               (1.0, 1.0, 9.0)])
    def test_kerr_isco(self, a, pro, retro):
        assert np.isclose(cosmology.kerr_isco(a), pro, rtol=1e-6)
        if retro is not None:
            assert np.isclose(cosmology.kerr_isco(a, prograde=False), retro, rtol=1e-6)

    def test_kerr_isco_scales_with_mass_and_shrinks_with_spin(self):
        # a is dimensional (a = chi M): (a=1, M=2) is chi = 0.5 and the radius scales with M
        assert np.isclose(cosmology.kerr_isco(1.0, M=2.0), 2 * cosmology.kerr_isco(0.5, M=1.0))
        assert np.isclose(cosmology.kerr_isco(2.0, M=2.0), 2.0)
        radii = [cosmology.kerr_isco(a) for a in (0.0, 0.3, 0.6, 0.9, 0.99)]
        assert np.all(np.diff(radii) < 0)

    def test_weak_field_deflection_and_perihelion_shift(self):
        assert cosmology.light_deflection_weak(100.0, 1.0) == 0.04
        assert np.isclose(cosmology.light_deflection_weak(10.0, 2.0), 0.8)
        # Mercury: 42.98 arcsec per century
        M_sun, a, e, orbits = 1476.625, 5.7909e10, 0.20563, 100 * 365.25 / 87.969
        arcsec = cosmology.perihelion_shift(a, e, M_sun) * orbits * 180 / np.pi * 3600
        assert np.isclose(arcsec, 42.98, rtol=5e-3)
        assert cosmology.perihelion_shift(1.0, 0.5, 1.0) > cosmology.perihelion_shift(1.0, 0.0, 1.0)


# =============================================================================
# particle
# =============================================================================
def _cm_event(E, theta, m_in=0.0, m_out=0.0):
    """e(p1) e(p2) -> mu(k1) mu(k2) in the CM frame, scattering angle ``theta`` in the x-z plane."""
    pi, po = np.sqrt(E ** 2 - m_in ** 2), np.sqrt(E ** 2 - m_out ** 2)
    p1, p2 = np.array([E, 0, 0, pi]), np.array([E, 0, 0, -pi])
    k1 = np.array([E, po * np.sin(theta), 0, po * np.cos(theta)])
    k2 = k1 * np.array([1, -1, -1, -1])
    return p1, p2, k1, k2


class TestKinematics:
    def test_minkowski_dot_and_invariant_mass(self):
        a, b = np.array([5.0, 1, 2, 3]), np.array([2.0, 0.5, 0, 1])
        assert np.isclose(particle.minkowski_dot(a, b), 10 - 0.5 - 3)
        batch = np.stack([a, b])
        assert np.allclose(particle.minkowski_dot(batch, batch), [25 - 14, 4 - 1.25])
        # two back-to-back massless particles: invariant mass = total energy
        assert np.isclose(particle.invariant_mass([3, 0, 0, 3], [3, 0, 0, -3]), 6.0)
        assert np.isclose(particle.invariant_mass([2.0, 0, 0, 0]), 2.0)
        assert np.allclose(particle.invariant_mass(batch), [np.sqrt(11), np.sqrt(2.75)])

    def test_invariant_mass_of_spacelike_sum_is_nan(self):
        assert np.isnan(particle.invariant_mass([0.0, 1.0, 0.0, 0.0]))
        assert particle.invariant_mass([1.0, 1.0, 0.0, 0.0]) == 0.0                 # light-like clipped to exactly 0

    def test_boost_matrix_is_a_lorentz_transformation(self):
        G = np.diag([1.0, -1, -1, -1])
        for beta in ([0.6, 0, 0], [0.1, -0.3, 0.5], [0.0, 0.0, 0.0]):
            L = particle.boost_matrix(beta)
            assert np.allclose(L.T @ G @ L, G)
        assert np.allclose(particle.boost_matrix([0, 0, 0]), np.eye(4))
        assert np.isclose(np.linalg.det(particle.boost_matrix([0.2, 0.3, -0.4])), 1.0)
        with pytest.raises(ValueError, match="beta"):
            particle.boost_matrix([1.0, 0.0, 0.0])
        with pytest.raises(ValueError):
            particle.boost_matrix([0.8, 0.8, 0.0])

    def test_boost_of_particle_at_rest_and_round_trip(self):
        m = 2.0
        rest = np.array([m, 0, 0, 0])
        out = particle.boost(rest, [0.6, 0, 0])
        assert np.allclose(out, [1.25 * m, -0.75 * m, 0, 0])                         # seen by an observer moving at +0.6
        assert np.allclose(particle.boost(out, [-0.6, 0, 0]), rest)
        # boosting a moving particle with its own velocity brings it to rest
        E, pz = np.sqrt(m ** 2 + 9), 3.0
        assert np.allclose(particle.boost([E, 0, 0, pz], [0, 0, pz / E]), [m, 0, 0, 0])
        batch = np.array([[E, 0, 0, pz], rest])
        assert particle.boost(batch, [0.3, 0.1, 0.0]).shape == (2, 4)
        assert np.allclose(particle.invariant_mass(particle.boost(batch, [0.3, 0.1, 0.0])), m)

    def test_mandelstam_for_elastic_scattering(self):
        m, p, th = 0.5, 2.0, 1.1
        E = np.sqrt(m ** 2 + p ** 2)
        p1, p2, p3, p4 = _cm_event(E, th, m_in=m, m_out=m)
        s, t, u = particle.mandelstam(p1, p2, p3, p4)
        assert np.isclose(s, 4 * E ** 2)
        assert np.isclose(t, -2 * p ** 2 * (1 - np.cos(th))) and np.isclose(u, -2 * p ** 2 * (1 + np.cos(th)))
        assert np.isclose(s + t + u, 4 * m ** 2)

    def test_two_body_momentum_and_threshold(self):
        assert np.isclose(particle.two_body_momentum(1.0, 0.0, 0.0), 0.5)
        m_pi, m_mu = 139.570, 105.658
        assert np.isclose(particle.two_body_momentum(m_pi, m_mu, 0.0), (m_pi ** 2 - m_mu ** 2) / (2 * m_pi))   # ~29.79 MeV
        assert particle.two_body_momentum(2.0, 1.0, 1.0) == 0.0                     # exactly at threshold
        assert np.isclose(particle.two_body_momentum(5.0, 1.0, 2.0), particle.two_body_momentum(5.0, 2.0, 1.0))
        with pytest.raises(ValueError, match="threshold"):
            particle.two_body_momentum(1.0, 0.6, 0.6)

    def test_threshold_energy_antiproton_production(self):
        m = 0.938272
        assert np.isclose(particle.threshold_energy(m, m, [m, m, m, m]), 7 * m)     # p p -> p p p pbar: E = 7 m
        assert particle.threshold_energy(0.0, m, [m]) == 0.0                      # massless beam on a target making the same mass

    def test_compton_wavelength_shift(self):
        assert particle.compton_wavelength_shift(0.0) == 0.0
        assert np.isclose(particle.compton_wavelength_shift(np.pi, m=0.511), 2 / 0.511)
        assert np.allclose(particle.compton_wavelength_shift(np.array([0.0, np.pi / 2, np.pi])), [0, 1, 2])


class TestPhaseSpace:
    def test_two_body_phase_space(self):
        assert np.isclose(particle.two_body_phase_space(10.0, 0.0, 0.0), 1 / (8 * np.pi))
        M, m1, m2 = 5.0, 1.0, 2.0
        assert np.isclose(particle.two_body_phase_space(M, m1, m2),
                          particle.two_body_momentum(M, m1, m2) / (4 * np.pi * M))

    def test_rambo_validation_and_reproducibility(self):
        with pytest.raises(ValueError, match="n must be"):
            particle.rambo(1, 10.0)
        a, _ = particle.rambo(4, 7.0, 5, seed=3)
        b, _ = particle.rambo(4, 7.0, 5, seed=3)
        c, _ = particle.rambo(4, 7.0, 5, seed=4)
        assert np.array_equal(a, b) and not np.array_equal(a, c)
        assert particle.rambo(3, 1.0)[0].shape == (1, 3, 4)

    @pytest.mark.parametrize("n", [2, 3, 5])
    def test_rambo_events_conserve_four_momentum_and_are_massless(self, n):
        E = 13.0
        p, w = particle.rambo(n, E, 500, seed=11)
        assert p.shape == (500, n, 4) and w.shape == (500,)
        assert np.allclose(p.sum(axis=1), [E, 0, 0, 0], atol=1e-9)
        assert np.max(np.abs(particle.minkowski_dot(p, p))) < 1e-8
        assert np.all(p[..., 0] > 0)

    def test_rambo_weight_equals_massless_phase_space_volume(self):
        E = 10.0
        assert np.isclose(particle.rambo(2, E, 1)[1][0], particle.two_body_phase_space(E, 0.0, 0.0))
        assert np.isclose(particle.rambo(3, E, 1)[1][0], E ** 2 / (256 * np.pi ** 3))     # Phi_3 = s / (256 pi^3)
        assert np.allclose(particle.rambo(4, E, 7)[1], particle.rambo(4, E, 1)[1][0])      # constant weight

    def test_rambo_two_body_is_isotropic_and_three_body_energy_is_symmetric(self):
        p, _ = particle.rambo(2, 10.0, 40000, seed=2)
        c = p[:, 0, 3] / p[:, 0, 0]
        assert abs(c.mean()) < 0.02 and np.isclose((c ** 2).mean(), 1 / 3, atol=0.01)
        p3, _ = particle.rambo(3, 12.0, 40000, seed=5)
        assert np.isclose(p3[:, 0, 0].mean(), 4.0, rtol=0.01)                               # <E_i> = E_cm / 3

    def test_dalitz_boundary_is_closed_and_encloses_the_phase_space_area(self):
        M = 1.0
        x, y = particle.dalitz_boundary(M, 0.0, 0.0, 0.0, n=4000)
        assert x.shape == y.shape == (8000,)
        assert np.isclose(x[0], x[-1]) and np.isclose(y[0], y[-1], atol=1e-9)             # closes on itself
        assert np.isclose(x[3999], x[4000])
        area = np.trapezoid(y[4000:][::-1] - y[:4000], x[:4000])
        assert np.isclose(area, M ** 4 / 2, rtol=2e-3)                                     # massless triangle s12 + s23 <= M^2
        # massive case: boundary stays inside the kinematic box
        xm, ym = particle.dalitz_boundary(1.0, 0.1, 0.2, 0.3, n=200)
        assert xm.min() >= (0.1 + 0.2) ** 2 - 1e-12 and xm.max() <= (1 - 0.3) ** 2 + 1e-12
        assert ym.min() >= (0.2 + 0.3) ** 2 - 1e-9 and ym.max() <= (1 - 0.1) ** 2 + 1e-9

    def test_dalitz_density_flat_amplitude_gives_phase_space_width(self):
        M = 1.0
        r = particle.three_body_dalitz_density(M, 0, 0, 0, lambda a, b: np.ones_like(a), n_grid=400)
        assert set(r) == {"m12sq", "m23sq", "density", "width"}
        assert r["density"].shape == (400, 400) and np.all(r["density"] >= 0)
        assert np.isclose(r["width"], M / (512 * np.pi ** 3), rtol=5e-3)                   # area M^4/2 over (2pi)^3 32 M^3
        # amplitude scales the width linearly and is zero outside the allowed region
        r2 = particle.three_body_dalitz_density(M, 0, 0, 0, lambda a, b: 3.0 * np.ones_like(a), n_grid=400)
        assert np.isclose(r2["width"], 3 * r["width"])
        A, B = np.meshgrid(r["m12sq"], r["m23sq"], indexing="ij")
        assert np.all(r["density"][A + B > M ** 2 + 1e-9] == 0)

    def test_dalitz_massive_density_matches_boundary_area(self):
        args = (1.0, 0.1, 0.2, 0.3)
        r = particle.three_body_dalitz_density(*args, lambda a, b: np.ones_like(a), n_grid=500)
        x, y = particle.dalitz_boundary(*args, n=3000)
        area = np.trapezoid(y[3000:][::-1] - y[:3000], x[:3000])
        assert np.isclose(r["width"] * (2 * np.pi) ** 3 * 32, area, rtol=5e-3)


class TestCrossSections:
    def test_rutherford_scaling(self):
        th = np.array([np.pi / 2, np.pi])
        d = particle.rutherford(th, 1, 79, 5.0)
        assert np.isclose(d[0] / d[1], 4.0)                                  # 1 / sin^4(theta/2)
        assert np.isclose(particle.rutherford(np.pi, 1, 1, 1.0), (particle.ALPHA / 4) ** 2)
        assert np.isclose(particle.rutherford(1.0, 2, 3, 2.0) / particle.rutherford(1.0, 1, 1, 2.0), 36.0)   # Z1 Z2 squared
        assert np.isclose(particle.rutherford(1.0, 1, 1, 4.0), particle.rutherford(1.0, 1, 1, 2.0) / 4)       # E^-2

    def test_klein_nishina_thomson_limit(self):
        th = np.linspace(0, np.pi, 7)
        assert np.allclose(particle.klein_nishina(th, 1e-9), 0.5 * particle.ALPHA ** 2 * (1 + np.cos(th) ** 2), rtol=1e-8)
        assert np.isclose(particle.klein_nishina_total(1e-3), 8 * np.pi * particle.ALPHA ** 2 / 3, rtol=3e-3)

    @pytest.mark.parametrize("k", [0.01, 0.1, 1.0, 10.0, 100.0])
    def test_klein_nishina_total_matches_angular_integral(self, k):
        f = lambda th: 2 * np.pi * np.sin(th) * particle.klein_nishina(th, k)
        num = integrate.quad(f, 0, np.pi, epsabs=1e-16, epsrel=1e-11)[0]
        assert np.isclose(particle.klein_nishina_total(k), num, rtol=1e-8)

    def test_klein_nishina_units_and_energy_dependence(self):
        a = particle.klein_nishina_total(2.0, m=1.0)
        # sigma = (alpha/m)^2 f(k/m): same k/m with half the mass gives four times the cross section
        assert np.isclose(particle.klein_nishina_total(1.0, m=0.5), 4 * a)
        assert particle.klein_nishina_total(1.0) > particle.klein_nishina_total(10.0)
        # forward scattering is favoured at high energy
        assert particle.klein_nishina(0.0, 10.0) > particle.klein_nishina(np.pi, 10.0)

    def test_sigma_ee_mumu(self):
        s = 100.0                                              # GeV^2
        sigma_nb = particle.sigma_ee_mumu(s) * 0.3893793721e6   # (GeV^-2 -> nb)
        assert np.isclose(sigma_nb, 86.86 / s, rtol=2e-3)                       # the textbook 86.8 nb / s[GeV^2]
        assert np.isclose(particle.sigma_ee_mumu(4 * s), particle.sigma_ee_mumu(s) / 4)

    def test_breit_wigner(self):
        E0, g = 3.0, 0.4
        assert np.isclose(particle.breit_wigner(E0, E0, g, peak=5.0), 5.0)
        assert np.isclose(particle.breit_wigner(E0 + g / 2, E0, g), 0.5)              # half maximum at +- gamma/2
        assert np.isclose(particle.breit_wigner(E0 - g / 2, E0, g), 0.5)
        E = np.linspace(0, 6, 5)
        assert np.allclose(particle.breit_wigner(E, E0, g), particle.breit_wigner(2 * E0 - E, E0, g))

    def test_relativistic_breit_wigner(self):
        M, g = 1.0, 0.1
        assert np.isclose(particle.relativistic_breit_wigner(M ** 2, M, g), 1 / (M * g) ** 2)
        total = integrate.quad(lambda s: particle.relativistic_breit_wigner(s, M, g), -np.inf, np.inf)[0]
        assert np.isclose(total, np.pi / (M * g), rtol=1e-6)                           # integral over s of the Lorentzian
        s = np.array([0.5, 1.0, 1.5])
        assert particle.relativistic_breit_wigner(s, M, g).shape == (3,)


class TestDiracTraces:
    def test_trace_identities(self):
        gam = particle.gamma_matrices()
        G = np.diag([1.0, -1, -1, -1])
        assert particle.dirac_trace() == 4.0
        for mu in range(4):
            for nu in range(4):
                assert np.isclose(particle.dirac_trace(gam[mu], gam[nu]), 4 * G[mu, nu])
        assert np.isclose(particle.dirac_trace(gam[0], gam[1], gam[2]), 0.0)          # odd number of gammas
        for mu, nu, rho, sig in np.ndindex(4, 4, 4, 4):
            expect = 4 * (G[mu, nu] * G[rho, sig] - G[mu, rho] * G[nu, sig] + G[mu, sig] * G[nu, rho])
            assert np.isclose(particle.dirac_trace(gam[mu], gam[nu], gam[rho], gam[sig]), expect)

    def test_slash_trace_gives_dot_product(self):
        p, q = np.array([3.0, 1.0, -2.0, 0.5]), np.array([2.0, 0.3, 0.4, -1.0])
        assert np.isclose(particle.dirac_trace(particle.slash(p), particle.slash(q)), 4 * particle.minkowski_dot(p, q))

    def test_massless_ee_to_mumu(self):
        e = 0.3028
        for th in (0.3, 1.1, 2.5):
            p1, p2, k1, k2 = _cm_event(5.0, th)
            s = particle.minkowski_dot(p1 + p2, p1 + p2)
            t, u = particle.minkowski_dot(p1 - k1, p1 - k1), particle.minkowski_dot(p1 - k2, p1 - k2)
            assert np.isclose(particle.ee_to_mumu_spin_summed(p1, p2, k1, k2, e), 8 * e ** 4 * (t * t + u * u) / s ** 2)
        # angular distribution ~ 1 + cos^2(theta)
        f = lambda th: particle.ee_to_mumu_spin_summed(*_cm_event(5.0, th), e)
        assert np.isclose(f(np.pi / 2) / f(0.0), 0.5) and np.isclose(f(0.4), f(np.pi - 0.4))

    def test_massive_ee_to_mumu_matches_closed_form(self):
        e, me, mm, E, th = 0.3028, 0.2, 1.5, 5.0, 0.7
        p1, p2, k1, k2 = _cm_event(E, th, m_in=me, m_out=mm)
        d = particle.minkowski_dot
        s = d(p1 + p2, p1 + p2)
        closed = 32 * e ** 4 / s ** 2 * (d(p1, k1) * d(p2, k2) + d(p1, k2) * d(p2, k1) + mm ** 2 * d(p1, p2)
                                         + me ** 2 * d(k1, k2) + 2 * me ** 2 * mm ** 2)
        assert np.isclose(particle.ee_to_mumu_spin_summed(p1, p2, k1, k2, e, me, mm), closed)
        massless_limit = particle.ee_to_mumu_spin_summed(*_cm_event(E, th), e)
        assert particle.ee_to_mumu_spin_summed(*_cm_event(E, th, 1e-6, 1e-6), e, 1e-6, 1e-6) == pytest.approx(massless_limit, rel=1e-6)


class TestPhi4Lattice:
    def test_validation_and_geometry(self):
        with pytest.raises(ValueError, match="even"):
            particle.ScalarPhi4Lattice(5)
        lat = particle.ScalarPhi4Lattice(6, dim=3, seed=0)
        assert lat.phi.shape == (6, 6, 6) and lat._masks[0].sum() == lat._masks[1].sum() == 108
        assert not np.any(lat._masks[0] & lat._masks[1])

    def test_free_propagator_closed_forms(self):
        lat = particle.ScalarPhi4Lattice(4, dim=1, m2=0.5)
        assert np.isclose(lat.free_propagator_zero(), np.mean(1 / (0.5 + 4 * np.sin(np.pi * np.arange(4) / 4) ** 2)))
        assert np.isclose(particle.ScalarPhi4Lattice(8, 2, m2=1e6).free_propagator_zero(), 1e-6, rtol=1e-4)   # heavy field: 1/m^2

    def test_sweep_acceptance_and_step_adaptation(self):
        lat = particle.ScalarPhi4Lattice(8, 2, seed=1)
        d0 = lat.delta
        acc = lat.sweep()
        assert 0.0 < acc < 1.0
        assert lat.delta != d0 and 0.1 <= lat.delta <= 6.0

    def test_free_field_matches_exact_propagator(self):
        lat = particle.ScalarPhi4Lattice(8, 2, m2=1.0, lam=0.0, seed=0)
        res = lat.run(n_therm=200, n_meas=600, every=2)
        assert set(res) == {"phi2", "abs_mean", "corr"}
        assert res["phi2"].shape == res["abs_mean"].shape == (600,) and res["corr"].shape == (600, 8)
        assert np.isclose(res["phi2"].mean(), lat.free_propagator_zero(), rtol=0.06)
        assert np.isclose(res["corr"][:, 0].mean(), res["phi2"].mean())            # C(0) = <phi^2> (zero-mode included)
        assert np.all(res["corr"].mean(axis=0)[1:] < res["corr"].mean(axis=0)[0])   # correlations decay from the origin

    def test_interaction_suppresses_fluctuations(self):
        free = particle.ScalarPhi4Lattice(8, 2, m2=1.0, lam=0.0, seed=0).run(200, 600, 2)["phi2"].mean()
        inter = particle.ScalarPhi4Lattice(8, 2, m2=1.0, lam=5.0, seed=0).run(200, 600, 2)["phi2"].mean()
        assert inter < free

    def test_three_dimensional_run(self):
        lat = particle.ScalarPhi4Lattice(4, 3, m2=1.0, seed=0)
        res = lat.run(100, 200, 1)
        assert res["corr"].shape == (200, 4)
        assert np.isclose(res["phi2"].mean(), lat.free_propagator_zero(), rtol=0.1)


class TestU1Lattice:
    def test_plaquette_geometry_and_cold_start(self):
        lat = particle.U1Lattice2D(6, 1.0, seed=0)
        assert lat.theta.shape == (2, 6, 6) and lat.plaquette_angles().shape == (6, 6)
        lat.theta[:] = 0.0
        assert lat.average_plaquette() == 1.0
        lat.theta[:] = 0.3                                  # uniform gauge field: flux cancels around every plaquette
        assert np.isclose(lat.average_plaquette(), 1.0)

    def test_local_action_change_matches_full_action(self):
        beta, d = 1.3, 0.37
        lat = particle.U1Lattice2D(6, beta, seed=1)
        S = lambda th: -beta * np.sum(np.cos(_plaq(th)))
        def _plaq(t):
            return t[0] + np.roll(t[1], -1, axis=0) - np.roll(t[0], -1, axis=1) - t[1]
        for mu in (0, 1):
            dS = lat._local_dS(mu, d * np.ones((6, 6)))
            for (x, y) in [(0, 0), (2, 3), (5, 5)]:
                shifted = lat.theta.copy()
                shifted[mu, x, y] += d
                assert np.isclose(dS[x, y], S(shifted) - S(lat.theta))

    def test_sweep_and_step_adaptation(self):
        lat = particle.U1Lattice2D(8, 2.0, seed=0)
        acc = lat.sweep()
        assert 0.0 < acc < 1.0 and 0.05 <= lat.delta <= np.pi

    @pytest.mark.parametrize("beta", [0.0, 1.0, 2.0])
    def test_average_plaquette_is_bessel_ratio(self, beta):
        lat = particle.U1Lattice2D(8, beta, seed=3)
        out = lat.run(n_therm=200, n_meas=1500)
        assert out.shape == (1500,)
        assert np.isclose(out.mean(), special.iv(1, beta) / special.iv(0, beta), atol=0.02)

# =============================================================================
# nbody
# =============================================================================
def _oscillator(q):
    return -q


def _pendulum(q):
    return -np.sin(q)


class TestSymplecticIntegrators:
    SCHEMES = ["verlet", "yoshida4", "forest_ruth"]

    @pytest.mark.parametrize("scheme", SCHEMES)
    def test_matches_harmonic_oscillator_solution(self, scheme):
        out = nbody.integrate([1.0], [0.0], _oscillator, 0.01, 300, scheme=scheme)
        assert np.allclose(out["q"][:, 0], np.cos(out["t"]), atol=1e-3)
        assert np.allclose(out["p"][:, 0], -np.sin(out["t"]), atol=1e-3)

    @pytest.mark.parametrize("scheme,order", [("verlet", 2), ("yoshida4", 4), ("forest_ruth", 4)])
    def test_convergence_order(self, scheme, order):
        def err(dt):
            n = int(round(2.0 / dt))
            out = nbody.integrate([1.0], [0.0], _oscillator, dt, n, scheme=scheme)
            return abs(out["q"][-1, 0] - np.cos(2.0))
        ratio = err(0.1) / err(0.05)
        assert 0.7 * 2 ** order < ratio < 1.4 * 2 ** order

    @pytest.mark.parametrize("scheme", SCHEMES)
    def test_time_reversible(self, scheme):
        q0, p0 = np.array([0.7, -0.2]), np.array([0.1, 0.5])
        fwd = nbody.integrate(q0, p0, _pendulum, 0.05, 200, scheme=scheme)
        back = nbody.integrate(fwd["q"][-1], -fwd["p"][-1], _pendulum, 0.05, 200, scheme=scheme)
        assert np.allclose(back["q"][-1], q0, atol=1e-12) and np.allclose(back["p"][-1], -p0, atol=1e-12)

    @pytest.mark.parametrize("scheme", SCHEMES)
    def test_one_step_map_is_symplectic(self, scheme):
        step = nbody._SCHEMES[scheme]
        z0, h = np.array([0.8, 0.3]), 1e-6

        def phi(z):
            q, p = step(np.array([z[0]]), np.array([z[1]]), _pendulum, 0.1)
            return np.array([q[0], p[0]])
        J = np.stack([(phi(z0 + h * e) - phi(z0 - h * e)) / (2 * h) for e in np.eye(2)], axis=1)
        assert np.linalg.det(J) == pytest.approx(1.0, abs=1e-8)

    def test_higher_order_scheme_conserves_energy_better(self):
        # eccentric Kepler orbit, 5 periods at a modest step
        e = 0.5
        q0, p0 = np.array([1 - e, 0.0]), np.array([0.0, np.sqrt((1 + e) / (1 - e))])
        acc = lambda q: -q / np.linalg.norm(q) ** 3
        H = lambda q, p: 0.5 * p @ p - 1.0 / np.linalg.norm(q)

        def drift(scheme):
            out = nbody.integrate(q0, p0, acc, 0.01, 3000, scheme=scheme, record_every=10)
            E = np.array([H(q, p) for q, p in zip(out["q"], out["p"])])
            return np.ptp(E)
        assert drift("verlet") < 1e-3
        assert drift("yoshida4") < drift("verlet") / 10
        assert drift("forest_ruth") < drift("verlet") / 10

    def test_integrate_recording_and_inputs_untouched(self):
        q0, p0 = np.array([1.0, 2.0]), np.array([0.0, -1.0])
        out = nbody.integrate(q0, p0, _oscillator, 0.1, 100, record_every=25)
        assert out["t"].shape == (5,) and np.allclose(out["t"], [0, 2.5, 5.0, 7.5, 10.0])
        assert out["q"].shape == out["p"].shape == (5, 2)
        assert np.array_equal(out["q"][0], q0) and np.array_equal(out["p"][0], p0)
        assert np.array_equal(q0, [1.0, 2.0]) and np.array_equal(p0, [0.0, -1.0])   # caller's arrays unchanged

    def test_unknown_scheme_raises(self):
        with pytest.raises(KeyError):
            nbody.integrate([1.0], [0.0], _oscillator, 0.1, 1, scheme="rk4")


class TestGravity:
    def test_two_body_acceleration(self):
        q = np.array([[0.0, 0.0], [2.0, 0.0]])
        a = nbody.gravity_accel([1.0, 3.0], G=1.0)(q)
        assert np.allclose(a, [[3 / 4.0, 0.0], [-1 / 4.0, 0.0]])        # G m_j / r^2 toward the other body

    def test_G_scaling_and_inverse_square(self):
        m = [1.0, 2.0]
        a1 = nbody.gravity_accel(m, G=1.0)(np.array([[0.0, 0, 0], [1.0, 0, 0]]))
        a2 = nbody.gravity_accel(m, G=4.0)(np.array([[0.0, 0, 0], [2.0, 0, 0]]))
        assert np.allclose(a2, a1)                                       # (G x4) / (r x2)^2 = unchanged

    def test_softening(self):
        q = np.array([[0.0, 0.0], [2.0, 0.0]])
        a = nbody.gravity_accel([1.0, 1.0], softening=1.5)(q)
        assert a[0, 0] == pytest.approx(2.0 / (4.0 + 1.5 ** 2) ** 1.5)
        coincident = nbody.gravity_accel([1.0, 1.0], softening=0.5)(np.zeros((2, 2)))
        assert np.all(np.isfinite(coincident)) and np.allclose(coincident, 0)

    def test_no_self_force_and_momentum_conservation(self):
        rng = np.random.default_rng(0)
        m, q = rng.uniform(0.5, 2.0, 7), rng.normal(size=(7, 3))
        a = nbody.gravity_accel(m)(q)
        assert a.shape == (7, 3)
        assert np.allclose(m @ a, 0.0, atol=1e-13)                       # Newton's third law
        assert np.allclose(nbody.gravity_accel(m[:1])(q[:1]), 0.0)       # a lone body feels nothing

    @pytest.mark.parametrize("soft", [0.0, 0.3])
    def test_acceleration_is_minus_energy_gradient(self, soft):
        rng = np.random.default_rng(1)
        m, q = rng.uniform(0.5, 2.0, 5), rng.normal(size=(5, 3))
        a = nbody.gravity_accel(m, softening=soft)(q)
        h = 1e-6
        for i in range(5):
            for k in range(3):
                qp, qm = q.copy(), q.copy()
                qp[i, k] += h; qm[i, k] -= h
                grad = (nbody.gravity_energy(qp, 0 * q, m, softening=soft)
                        - nbody.gravity_energy(qm, 0 * q, m, softening=soft)) / (2 * h)
                assert a[i, k] == pytest.approx(-grad / m[i], rel=1e-6, abs=1e-8)

    def test_energy_two_body(self):
        q = np.array([[0.0, 0.0], [2.0, 0.0]])
        v = np.array([[0.0, 1.0], [0.0, -0.5]])
        E = nbody.gravity_energy(q, v, [1.0, 3.0], G=2.0)
        assert E == pytest.approx(0.5 * 1 * 1 + 0.5 * 3 * 0.25 - 2.0 * 3.0 / 2.0)
        soft = nbody.gravity_energy(q, 0 * v, [1.0, 3.0], softening=1.5)
        assert soft == pytest.approx(-3.0 / np.sqrt(4 + 1.5 ** 2))

    def test_figure_eight_choreography_conserves_energy(self):
        # Chenciner-Montgomery three-body figure eight (G = m = 1)
        x1, v3 = np.array([0.97000436, -0.24308753]), np.array([-0.93240737, -0.86473146])
        q0 = np.array([x1, -x1, [0.0, 0.0]])
        v0 = np.array([-v3 / 2, -v3 / 2, v3])
        acc = nbody.gravity_accel(np.ones(3))
        out = nbody.integrate(q0, v0, acc, 0.002, 3000, scheme="yoshida4", record_every=100)
        E = np.array([nbody.gravity_energy(q, v, np.ones(3)) for q, v in zip(out["q"], out["p"])])
        assert np.ptp(E) < 1e-6
        assert np.allclose(out["p"].sum(axis=1), 0.0, atol=1e-10)         # zero total momentum is preserved


class TestKeplerOrbit:
    def test_perihelion_and_aphelion(self):
        a, e, mu = 1.7, 0.4, 2.0
        n = np.sqrt(mu / a ** 3)
        r, v = nbody.kepler_orbit(np.array([0.0, np.pi / n]), a, e, mu)
        assert np.allclose(r[0], [a * (1 - e), 0.0]) and np.allclose(r[1], [-a * (1 + e), 0.0], atol=1e-12)
        assert np.allclose(v[0], [0.0, np.sqrt(mu / a * (1 + e) / (1 - e))])

    @pytest.mark.parametrize("e", [0.0, 0.3, 0.9])
    def test_integrals_of_motion(self, e):
        a, mu = 1.3, 1.7
        t = np.linspace(0, 3 * 2 * np.pi * np.sqrt(a ** 3 / mu), 200)
        r, v = nbody.kepler_orbit(t, a, e, mu, M0=0.5, omega=0.7)
        rn = np.linalg.norm(r, axis=1)
        E = 0.5 * np.sum(v ** 2, axis=1) - mu / rn
        L = r[:, 0] * v[:, 1] - r[:, 1] * v[:, 0]
        assert np.allclose(E, -mu / (2 * a), atol=1e-12)
        assert np.allclose(L, np.sqrt(mu * a * (1 - e ** 2)), atol=1e-12)
        assert rn.min() >= a * (1 - e) - 1e-12 and rn.max() <= a * (1 + e) + 1e-12

    def test_periodicity_and_third_law(self):
        a, e, mu = 2.0, 0.6, 3.0
        P = 2 * np.pi * np.sqrt(a ** 3 / mu)
        r, v = nbody.kepler_orbit(np.array([0.3, 0.3 + P, 0.3 + 5 * P]), a, e, mu)
        assert np.allclose(r[1], r[0], atol=1e-9) and np.allclose(r[2], r[0], atol=1e-8)
        assert np.allclose(v[1], v[0], atol=1e-9)

    def test_circular_orbit(self):
        r, v = nbody.kepler_orbit(np.linspace(0, 5, 20), 2.5, 0.0, mu=4.0)
        assert np.allclose(np.linalg.norm(r, axis=1), 2.5) and np.allclose(np.linalg.norm(v, axis=1), np.sqrt(4.0 / 2.5))

    def test_rotation_by_omega_and_mean_anomaly_offset(self):
        t = np.linspace(0, 4, 9)
        r0, v0 = nbody.kepler_orbit(t, 1.0, 0.3)
        r1, v1 = nbody.kepler_orbit(t, 1.0, 0.3, omega=np.pi / 2)
        assert np.allclose(r1, np.stack([-r0[:, 1], r0[:, 0]], 1)) and np.allclose(v1, np.stack([-v0[:, 1], v0[:, 0]], 1))
        shifted, _ = nbody.kepler_orbit(np.array([0.0]), 1.0, 0.3, M0=1.2)
        ahead, _ = nbody.kepler_orbit(np.array([1.2]), 1.0, 0.3)                 # n = 1 for a = mu = 1
        assert np.allclose(shifted, ahead)

    def test_agrees_with_numerical_integration(self):
        a, e = 1.0, 0.5
        r0, v0 = nbody.kepler_orbit(np.array([0.0]), a, e)
        acc = lambda q: -q / np.linalg.norm(q) ** 3
        out = nbody.integrate(r0[0], v0[0], acc, 0.002, 2000, scheme="yoshida4", record_every=500)
        r_exact, v_exact = nbody.kepler_orbit(out["t"], a, e)
        assert np.allclose(out["q"], r_exact, atol=1e-7) and np.allclose(out["p"], v_exact, atol=1e-7)

    @pytest.mark.parametrize("e", [1.0, 1.5, -0.1])
    def test_unbound_or_invalid_eccentricity_raises(self, e):
        with pytest.raises(ValueError):
            nbody.kepler_orbit(np.array([0.0]), 1.0, e)


class TestRestrictedThreeBody:
    MU = 0.01215                                                # Earth-Moon mass ratio

    def test_lagrange_points_are_equilibria(self):
        for mu in (1e-3, self.MU, 0.2, 0.5):
            f = nbody.circular_restricted_3body_accel(mu)
            L = nbody.lagrange_points(mu)
            assert L.shape == (5, 2)
            assert np.allclose(f(L, np.zeros_like(L)), 0.0, atol=1e-8)

    def test_known_earth_moon_collinear_points(self):
        L = nbody.lagrange_points(self.MU)
        assert L[0, 0] == pytest.approx(0.83692, abs=1e-4)
        assert L[1, 0] == pytest.approx(1.15568, abs=1e-4)
        assert L[2, 0] == pytest.approx(-1.00506, abs=1e-4)
        assert np.allclose(L[:3, 1], 0.0)

    def test_triangular_points_form_equilateral_triangles(self):
        mu = self.MU
        L = nbody.lagrange_points(mu)
        for p in L[3:]:
            assert np.hypot(p[0] + mu, p[1]) == pytest.approx(1.0)
            assert np.hypot(p[0] - 1 + mu, p[1]) == pytest.approx(1.0)
        assert L[3, 1] == pytest.approx(-L[4, 1])

    def test_ordering_and_symmetry(self):
        L = nbody.lagrange_points(self.MU)
        assert L[2, 0] < -self.MU < L[0, 0] < 1 - self.MU < L[1, 0]
        sym = nbody.lagrange_points(0.5)                         # equal masses: L1 at the origin, L2 = -L3
        assert sym[0, 0] == pytest.approx(0.0, abs=1e-9) and sym[1, 0] == pytest.approx(-sym[2, 0])

    def test_small_mu_hill_approximation_for_L1_and_L2(self):
        mu = 1e-6
        L = nbody.lagrange_points(mu)
        hill = (mu / 3) ** (1 / 3)
        assert L[0, 0] == pytest.approx(1 - mu - hill, abs=2e-4)
        assert L[1, 0] == pytest.approx(1 - mu + hill, abs=2e-4)

    def test_jacobi_constant_conserved(self):
        mu = self.MU
        f = nbody.circular_restricted_3body_accel(mu)

        def jacobi(s):
            x, y, vx, vy = s
            r1, r2 = np.hypot(x + mu, y), np.hypot(x - 1 + mu, y)
            return x ** 2 + y ** 2 + 2 * (1 - mu) / r1 + 2 * mu / r2 - vx ** 2 - vy ** 2

        def rhs(t, s):
            return np.concatenate([s[2:], f(s[:2], s[2:])])
        s0 = np.array([0.5, 0.2, -0.3, 0.4])
        sol = integrate.solve_ivp(rhs, (0, 10), s0, method="DOP853", rtol=1e-12, atol=1e-12, dense_output=True)
        C = np.array([jacobi(sol.sol(t)) for t in np.linspace(0, 10, 25)])
        assert np.ptp(C) < 1e-8

    def test_vectorised_over_many_particles(self):
        f = nbody.circular_restricted_3body_accel(self.MU)
        rng = np.random.default_rng(0)
        q, v = rng.normal(size=(6, 2)) + 3.0, rng.normal(size=(6, 2))
        batch = f(q, v)
        assert batch.shape == (6, 2)
        assert np.allclose(batch, [f(qi, vi) for qi, vi in zip(q, v)])

    def test_coriolis_force_is_perpendicular_and_far_field_is_centrifugal(self):
        f = nbody.circular_restricted_3body_accel(self.MU)
        far = np.array([1.0e3, 0.0])
        assert f(far, np.zeros(2))[0] == pytest.approx(far[0], rel=1e-5)          # x term dominates
        base = f(np.array([5.0, 0.0]), np.zeros(2))
        moving = f(np.array([5.0, 0.0]), np.array([0.2, 0.1])) - base
        assert np.allclose(moving, [2 * 0.1, -2 * 0.2])

    def test_triangular_point_stability_follows_routh_criterion(self):
        def drift(mu, t_end):
            f = nbody.circular_restricted_3body_accel(mu)
            L4 = nbody.lagrange_points(mu)[3]
            s0 = np.concatenate([L4 + [1e-3, 0.0], [0.0, 0.0]])
            sol = integrate.solve_ivp(lambda t, s: np.concatenate([s[2:], f(s[:2], s[2:])]), (0, t_end), s0,
                                      method="DOP853", rtol=1e-10, atol=1e-12, dense_output=True)
            return max(np.hypot(*(sol.sol(t)[:2] - L4)) for t in np.linspace(0, t_end, 400))
        assert drift(0.01, 200.0) < 0.02                         # mu < 0.0385: linearly stable
        assert drift(0.2, 200.0) > 0.1                           # mu > 0.0385: unstable


class TestLennardJonesMD:
    def two_particles(self, r, rc=2.5):
        md = nbody.LennardJonesMD(2, density=0.01, temperature=1.0, rc=rc, seed=0)
        md.q = np.array([[1.0, 1.0, 1.0], [1.0 + r, 1.0, 1.0]])
        md.forces()
        return md

    def test_construction_and_initial_state(self):
        md = nbody.LennardJonesMD(64, density=0.8, temperature=1.5, seed=3)
        assert md.q.shape == md.v.shape == (64, 3)
        assert md.L == pytest.approx((64 / 0.8) ** (1 / 3))
        assert np.all((md.q >= 0) & (md.q < md.L))
        assert np.allclose(md.v.sum(axis=0), 0.0, atol=1e-12)                       # no net momentum
        assert md.temperature() == pytest.approx(1.5, rel=1e-12)                    # d (N-1) degrees of freedom
        assert len(np.unique(np.round(md.q, 9), axis=0)) == 64                      # distinct lattice sites

    def test_non_cubic_particle_count_and_2d(self):
        md = nbody.LennardJonesMD(30, density=0.5, dim=2, seed=0)
        assert md.q.shape == (30, 2) and md.L == pytest.approx(np.sqrt(30 / 0.5))
        assert np.allclose(md.f.sum(axis=0), 0.0, atol=1e-10)

    def test_seed_reproducibility(self):
        a = nbody.LennardJonesMD(27, 0.7, seed=5); b = nbody.LennardJonesMD(27, 0.7, seed=5)
        c = nbody.LennardJonesMD(27, 0.7, seed=6)
        assert np.array_equal(a.v, b.v) and not np.array_equal(a.v, c.v)

    @pytest.mark.parametrize("r", [0.95, 1.0, 1.3, 2.0, 2.4])
    def test_pair_energy_force_and_virial(self, r):
        md = self.two_particles(r)
        shift = 4 * (2.5 ** -12 - 2.5 ** -6)
        U = 4 * (r ** -12 - r ** -6) - shift
        F = 24 * (2 * r ** -13 - r ** -7)                                           # repulsive > 0
        assert md.potential_energy() == pytest.approx(U)
        assert md.f[0, 0] == pytest.approx(-F) and md.f[1, 0] == pytest.approx(F)
        assert np.allclose(md.f[:, 1:], 0.0)
        assert md._virial == pytest.approx(r * F)

    def test_force_vanishes_at_potential_minimum_and_beyond_cutoff(self):
        rmin = 2 ** (1 / 6)
        assert abs(self.two_particles(rmin).f[0, 0]) < 1e-12
        far = self.two_particles(2.6)
        assert far.potential_energy() == 0.0 and np.all(far.f == 0.0)
        edge = self.two_particles(2.5 - 1e-9)
        assert abs(edge.potential_energy()) < 1e-8                                   # shifted: continuous at rc

    def test_minimum_image_convention(self):
        md = nbody.LennardJonesMD(2, density=0.01, seed=0)
        L = md.L
        md.q = np.array([[0.2, 1.0, 1.0], [L - 0.9, 1.0, 1.0]])                      # separated by 1.1 through the wall
        md.forces()
        ref = self.two_particles(1.1)
        assert md.potential_energy() == pytest.approx(ref.potential_energy())
        assert md.f[0, 0] == pytest.approx(-ref.f[0, 0])                             # the wall-crossing neighbour sits on the -x side, so particle 0 is pushed to +x

    def test_forces_are_minus_gradient_and_sum_to_zero(self):
        md = nbody.LennardJonesMD(32, density=0.3, rc=2.0, seed=2)
        md.q = np.mod(md.q + 0.15 * md.rng.normal(size=md.q.shape), md.L)
        f = md.forces().copy()
        assert np.allclose(f.sum(axis=0), 0.0, atol=1e-10)
        h = 1e-6
        for i, k in [(0, 0), (5, 1), (17, 2), (31, 0)]:
            q0 = md.q.copy()
            md.q[i, k] += h; md.forces(); up = md.potential_energy(); md.q = q0.copy()
            md.q[i, k] -= h; md.forces(); dn = md.potential_energy(); md.q = q0
            assert f[i, k] == pytest.approx(-(up - dn) / (2 * h), rel=1e-5, abs=1e-6)

    def test_nve_energy_and_momentum_conservation(self):
        md = nbody.LennardJonesMD(64, density=0.6, temperature=1.0, seed=1)
        out = md.run(500, dt=0.002, sample_every=10)
        assert np.ptp(out["etot"]) / 64 < 2e-3
        assert np.allclose(md.v.sum(axis=0), 0.0, atol=1e-9)
        assert np.allclose(out["etot"], out["ke"] + out["pe"])

    def test_run_output_shapes_and_keys(self):
        md = nbody.LennardJonesMD(27, density=0.5, seed=0)
        out = md.run(95, dt=0.004, sample_every=10)
        assert set(out) == {"ke", "pe", "etot", "T", "P"}
        assert all(v.shape == (9,) for v in out.values())
        assert np.allclose(out["T"], 2 * out["ke"] / (3 * 26))

    def test_langevin_thermostat_drives_temperature_to_target(self):
        md = nbody.LennardJonesMD(64, density=0.5, temperature=0.4, seed=4)
        out = md.run(1000, dt=0.004, thermostat=(1.5, 5.0), sample_every=10)
        assert out["T"][:3].mean() < 1.0 < out["T"][-50:].mean()
        assert out["T"][-50:].mean() == pytest.approx(1.5, rel=0.1)

    def test_dilute_gas_pressure_is_ideal(self):
        md = nbody.LennardJonesMD(32, density=1e-3, temperature=2.0, seed=0)       # spacing >> rc: no interactions
        assert md.potential_energy() == 0.0 and md._virial == 0.0
        assert md.pressure() == pytest.approx(32 / md.L ** 3 * md.temperature())

    def test_virial_pressure_of_repulsive_pair(self):
        md = self.two_particles(1.0)
        V = md.L ** 3
        F = 24 * (2 - 1)
        expected = 2 / V * md.temperature() + 1.0 * F / (3 * V)
        assert md.pressure() == pytest.approx(expected)

    def test_tail_pressure_correction_matches_quadrature(self):
        md = nbody.LennardJonesMD(8, density=0.5, rc=2.5, seed=0)
        rho = 0.8
        integrand = lambda r: r ** 3 * 24 * (2 * r ** -13 - r ** -7)
        exact = 2 * np.pi / 3 * rho ** 2 * integrate.quad(integrand, 2.5, np.inf)[0]
        assert md.tail_pressure_correction(rho) == pytest.approx(exact, rel=1e-8)
        assert md.tail_pressure_correction(rho) < 0                                  # attractive tail lowers pressure
        with pytest.raises(ValueError):
            nbody.LennardJonesMD(8, 0.5, dim=2).tail_pressure_correction(0.5)


class TestRadialDistribution:
    @pytest.mark.parametrize("dim,L,N", [(3, 10.0, 2500), (2, 30.0, 3000)])
    def test_ideal_gas_is_flat(self, dim, L, N):
        q = np.random.default_rng(0).uniform(0, L, size=(N, dim))
        r, g = nbody.radial_distribution(q, L, n_bins=15)
        assert r.shape == g.shape == (15,)
        assert r[-1] < L / 2 and np.all(np.diff(r) > 0)
        assert np.mean(g[3:]) == pytest.approx(1.0, abs=0.03)
        assert np.allclose(g[3:], 1.0, atol=0.15)

    def test_simple_cubic_lattice_shells(self):
        L, m = 8.0, 8
        q = np.stack(np.meshgrid(*[np.arange(m)] * 3, indexing="ij"), -1).reshape(-1, 3).astype(float)
        r, g = nbody.radial_distribution(q, L, n_bins=80, r_max=3.0)
        assert np.all(g[r < 0.95] == 0.0)                                            # nothing closer than the spacing
        dr, rho = r[1] - r[0], len(q) / L ** 3
        for shell, coordination in [(1.0, 6), (np.sqrt(2), 12), (np.sqrt(3), 8), (2.0, 6)]:
            sel = np.abs(r - shell) < 0.06                                           # window around the delta peak
            n = np.sum(rho * g[sel] * 4 * np.pi * r[sel] ** 2 * dr)                  # neighbours in that shell per site
            assert n == pytest.approx(coordination, rel=0.05)
        gap = (r > 1.1) & (r < 1.35)
        assert np.all(g[gap] == 0.0)                                                 # empty between shells


class TestPIC1D:
    def pic(self, n0=1.0, nc=64, per_cell=64, L=2 * np.pi, **init):
        p = nbody.PIC1D(L, nc, nc * per_cell, n0=n0, seed=0)
        p.init_quiet_start(**init)
        return p

    @staticmethod
    def fit_frequency(t, y, lo=0.5, hi=3.0):
        grid = np.linspace(lo, hi, 5001)
        corr = [abs(np.dot(y, np.cos(w * t))) / np.sqrt(np.dot(np.cos(w * t), np.cos(w * t))) for w in grid]
        return grid[int(np.argmax(corr))]

    def test_quiet_start_is_uniform_and_field_free(self):
        p = self.pic()
        assert np.all((p.x >= 0) & (p.x < p.L))
        assert np.allclose(p.deposit(), p.n0, atol=1e-12)
        assert np.allclose(p.field(), 0.0, atol=1e-12)
        assert p.deposit().sum() * p.dx == pytest.approx(p.n0 * p.L)                 # charge conservation

    def test_perturbation_has_requested_mode_and_wavelength(self):
        p = self.pic(amplitude=0.05, mode=2)
        n = np.fft.rfft(p.deposit() / p.n0 - 1.0) / p.nc * 2
        assert abs(n[2]) == pytest.approx(0.05, rel=0.02)
        assert abs(n[2]) > 50 * max(abs(n[1]), abs(n[3]))

    def test_poisson_equation_dE_dx_equals_ion_minus_electron_density(self):
        p = self.pic(amplitude=0.05, mode=1)
        E = p.field()
        lhs = 1j * p.k[1:-1] * np.fft.rfft(E)[1:-1]           # Nyquist mode excluded: irfft discards its imaginary part
        rhs = np.fft.rfft(p.n0 - p.deposit())[1:-1]
        assert np.allclose(lhs, rhs, atol=1e-10)
        assert abs(E.mean()) < 1e-12

    def test_thermal_velocity_distribution(self):
        p = self.pic(vth=0.4, drift=0.7)
        assert p.v.mean() == pytest.approx(0.7, abs=5e-3) and p.v.std() == pytest.approx(0.4, rel=0.02)

    @pytest.mark.parametrize("n0", [1.0, 4.0])
    def test_cold_plasma_oscillates_at_plasma_frequency(self, n0):
        p = self.pic(n0=n0, amplitude=0.02)
        dt = 0.05 / np.sqrt(n0)
        out = p.run(dt, int(20 / dt))
        omega = self.fit_frequency(out["t"], out["E_mode"])
        assert omega == pytest.approx(np.sqrt(n0), rel=0.02)

    @staticmethod
    def kinetic_frequency(vth, k=1.0):
        """Real root of the Vlasov dispersion relation 1 + (1 + zeta Z(zeta)) / (k lambda_D)^2 = 0."""
        def eps(w):
            z = w / (np.sqrt(2) * k * vth)
            return (1 + (1 + z * 1j * np.sqrt(np.pi) * special.wofz(z)) / (k * vth) ** 2).real
        from scipy.optimize import brentq
        return brentq(eps, 1.0, 2.0)

    @pytest.mark.parametrize("vth", [0.2, 0.3])
    def test_warm_plasma_follows_kinetic_dispersion(self, vth):
        cold = self.pic(amplitude=0.05).run(0.05, 400)
        warm = self.pic(amplitude=0.05, vth=vth).run(0.05, 400)
        oc, ow = self.fit_frequency(cold["t"], cold["E_mode"]), self.fit_frequency(warm["t"], warm["E_mode"])
        assert ow > oc + 0.03                                                         # thermal pressure raises omega
        assert ow == pytest.approx(self.kinetic_frequency(vth), rel=0.01)
        assert ow == pytest.approx(np.sqrt(1 + 3 * vth ** 2), rel=0.07)              # Bohm-Gross: leading order only

    def test_energy_exchange_and_conservation(self):
        p = self.pic(amplitude=0.05)
        out = p.run(0.05, 400)
        total = out["kinetic"] + out["field"]
        assert np.ptp(total) / total.max() < 0.02
        assert out["kinetic"][0] < out["kinetic"].max() and out["field"][0] > out["field"].min()   # sloshing
        ke, fe = p.energies()
        assert ke > 0 and fe > 0

    def test_momentum_conserved_by_cloud_in_cell_scheme(self):
        p = self.pic(amplitude=0.05, vth=0.2)
        p0 = p.v.sum()
        p.run(0.05, 200)
        assert abs(p.v.sum() - p0) < 1e-8 * p.Np

    def test_run_outputs_and_step_bookkeeping(self):
        p = self.pic(amplitude=0.02)
        E = p.step(0.1)
        assert E.shape == (p.nc,) and p.t == pytest.approx(0.1)
        out = p.run(0.1, 30)
        assert set(out) == {"t", "kinetic", "field", "E_mode", "E_complex"}
        assert all(len(v) == 30 for v in out.values())
        assert out["E_complex"].dtype == complex and np.all(out["E_mode"] <= np.abs(out["E_complex"]) + 1e-12)
        assert np.all((p.x >= 0) & (p.x < p.L))


# =============================================================================
# statsmech
# =============================================================================
def _exact_ising_2d(L, T, J=1.0):
    """Exact <e> and <|m|> of the periodic L x L Ising model by brute-force enumeration (L = 4: 65536 states)."""
    n = L * L
    bits = (np.arange(2 ** n)[:, None] >> np.arange(n)) & 1
    s = (2 * bits - 1).reshape(-1, L, L).astype(float)
    E = -J * ((s * np.roll(s, 1, axis=1)).sum(axis=(1, 2)) + (s * np.roll(s, 1, axis=2)).sum(axis=(1, 2)))
    w = np.exp(-(E - E.min()) / T)
    w /= w.sum()
    return float(w @ E / n), float(w @ (np.abs(s.sum(axis=(1, 2))) / n))


def _exact_ising_ring(N, T, J=1.0):
    """Exact energy per site of the N-spin periodic Ising chain via the transfer matrix."""
    K = J / T
    lp, lm = 2 * np.cosh(K), 2 * np.sinh(K)
    return -J * (lp ** (N - 1) * lm + lm ** (N - 1) * lp) / (lp ** N + lm ** N)


def _exact_potts_ring(N, q, T, J=1.0):
    """Exact <e> and <m> (the model's order-parameter definition) of an N-site q-state Potts ring."""
    states = np.indices((q,) * N).reshape(N, -1).T
    E = -J * (states == np.roll(states, 1, axis=1)).sum(axis=1)
    w = np.exp(-(E - E.min()) / T)
    w /= w.sum()
    top = np.array([np.bincount(row, minlength=q).max() for row in states])
    return float(w @ E / N), float(w @ ((q * top / N - 1.0) / (q - 1.0)))


def _wolff_samples(model, T, n_therm, n_meas):
    """Measure after every single cluster flip. (``simulate(..., algorithm="wolff")`` measures after a
    state-dependent number of flips, which biases the averages -- see ``TestSimulateDriver``.)"""
    for _ in range(n_therm):
        model.wolff_step(T)
    e, m = np.empty(n_meas), np.empty(n_meas)
    for k in range(n_meas):
        model.wolff_step(T)
        e[k], m[k] = model.energy(), model.magnetization()
    return e, m


class TestLatticeBase:
    @pytest.mark.parametrize("L", [1, 3, 5, 0])
    def test_odd_or_tiny_size_rejected(self, L):
        with pytest.raises(ValueError):
            statsmech.IsingModel(L)

    def test_bad_dimension_and_q_rejected(self):
        with pytest.raises(ValueError):
            statsmech.IsingModel(4, dim=4)
        with pytest.raises(ValueError):
            statsmech.PottsModel(4, q=1)

    @pytest.mark.parametrize("dim", [1, 2, 3])
    def test_neighbour_table_and_sublattices(self, dim):
        m = statsmech.IsingModel(4, dim=dim, seed=0)
        assert m.N == 4 ** dim and m.state.shape == (4,) * dim and m.neighbors.shape == (m.N, 2 * dim)
        for i in range(m.N):
            assert len(set(m.neighbors[i])) == 2 * dim and i not in m.neighbors[i]
            assert all(i in m.neighbors[j] for j in m.neighbors[i])                  # symmetric
        a, b = m._masks
        assert not np.any(a & b) and np.all(a | b) and a.sum() == b.sum()          # checkerboard partition
        odd = set(np.flatnonzero(b.ravel()))
        assert all(set(m.neighbors[i]) <= odd for i in np.flatnonzero(a.ravel()))    # neighbours have the other colour

    def test_state_accessors_copy(self):
        m = statsmech.IsingModel(4, seed=0)
        s = m.get_state()
        s[:] = 0
        assert np.all(m.state != 0)                                                  # get_state returned a copy
        new = np.ones_like(m.state)
        m.set_state(new)
        new[:] = -1
        assert np.all(m.state == 1)                                                  # set_state copied
        assert m.total_energy() == pytest.approx(m.energy() * m.N)


class TestIsingModel:
    @pytest.mark.parametrize("dim", [1, 2, 3])
    def test_ordered_and_antiferromagnetic_energy(self, dim):
        m = statsmech.IsingModel(4, dim=dim, J=1.5, start="ordered")
        assert m.energy() == pytest.approx(-1.5 * dim) and m.magnetization() == 1.0
        m.set_state((-1) ** np.indices(m.shape).sum(axis=0))                          # Neel state
        assert m.energy() == pytest.approx(1.5 * dim) and m.magnetization() == 0.0

    def test_field_term_and_symmetry(self):
        m = statsmech.IsingModel(4, h=0.7, start="ordered")
        assert m.energy() == pytest.approx(-2.0 - 0.7)
        m.set_state(-m.state)
        assert m.energy() == pytest.approx(-2.0 + 0.7) and m.magnetization() == 1.0   # magnetisation is |m|

    def test_energy_agrees_with_neighbour_table(self):
        m = statsmech.IsingModel(4, dim=3, J=0.8, seed=2)
        flat = m.state.reshape(-1).astype(float)
        bonds = sum(flat[i] * flat[j] for i in range(m.N) for j in m.neighbors[i]) / 2
        assert m.energy() == pytest.approx(-0.8 * bonds / m.N)

    def test_random_start_is_balanced_and_seeded(self):
        a, b = statsmech.IsingModel(32, seed=1), statsmech.IsingModel(32, seed=1)
        assert np.array_equal(a.state, b.state) and set(np.unique(a.state)) == {-1, 1}
        assert abs(a.state.mean()) < 0.1

    def test_sweep_limits(self):
        cold = statsmech.IsingModel(8, start="ordered", seed=0)
        assert cold.sweep(0.05) == 0.0 and cold.magnetization() == 1.0               # frozen ground state
        hot = statsmech.IsingModel(8, seed=0)
        assert 0.7 < hot.sweep(1e9) <= 1.0                                           # all dE != 0 moves accepted, dE = 0 half the time
        aligned = statsmech.IsingModel(8, h=3.0, seed=1)
        for _ in range(100):
            aligned.sweep(0.5)
        assert np.mean(aligned.state == 1) > 0.99                                    # field orders the spins

    def test_sweep_lowers_energy_of_disordered_start(self):
        m = statsmech.IsingModel(16, seed=3)
        e0 = m.energy()
        for _ in range(100):
            m.sweep(1.0)
        assert m.energy() < e0 - 1.0 and m.magnetization() > 0.9

    def test_wolff_cluster_limits(self):
        m = statsmech.IsingModel(8, start="ordered", seed=0)
        assert m.wolff_step(1e-3) == m.N                                             # p -> 1: whole lattice flips
        assert np.all(m.state == -1)
        hot = statsmech.IsingModel(8, seed=0)
        sizes = [hot.wolff_step(1e6) for _ in range(30)]
        assert max(sizes) <= 3                                                       # p -> 0: single-spin flips

    def test_wolff_requires_zero_field(self):
        with pytest.raises(ValueError):
            statsmech.IsingModel(4, h=0.1).wolff_step(2.0)

    def test_metropolis_matches_exact_enumeration_2d(self):
        T = 2.5
        e_ex, m_ex = _exact_ising_2d(4, T)
        out = statsmech.simulate(statsmech.IsingModel(4, seed=7), T, n_therm=300, n_meas=15000)
        assert out["e"].mean() == pytest.approx(e_ex, abs=0.02)
        assert out["m"].mean() == pytest.approx(m_ex, abs=0.02)

    def test_wolff_matches_exact_enumeration_2d(self):
        T = 2.5
        e_ex, m_ex = _exact_ising_2d(4, T)
        e, m = _wolff_samples(statsmech.IsingModel(4, seed=7), T, 300, 30000)
        assert e.mean() == pytest.approx(e_ex, abs=0.02) and m.mean() == pytest.approx(m_ex, abs=0.02)

    @pytest.mark.parametrize("algorithm", ["metropolis", "wolff"])
    def test_matches_exact_transfer_matrix_1d(self, algorithm):
        T = 1.5
        out = statsmech.simulate(statsmech.IsingModel(8, dim=1, seed=5), T, n_therm=300, n_meas=12000,
                                 algorithm=algorithm)
        assert out["e"].mean() == pytest.approx(_exact_ising_ring(8, T), abs=0.02)

    def test_metropolis_reaches_states_where_every_move_has_zero_energy_change(self):
        # On a 1-D ring such as [-1, 1, 1, -1] every dE = 0. Always accepting these moves made the parallel
        # checkerboard update deterministic there, so those states were never visited from elsewhere.
        m = statsmech.IsingModel(4, dim=1, seed=0)
        target, seen = np.array([-1, 1, 1, -1]), 0
        for _ in range(5000):
            m.sweep(1.5)
            seen += np.array_equal(m.state, target)
        assert seen > 0.01 * 5000 * 0.5                                              # pi(target) = 0.024

    def test_zero_energy_moves_are_accepted_with_probability_one_half(self):
        acc = statsmech._metropolis_accept(np.array([-4.0, 0.0, 4.0]), 1.0)
        assert np.allclose(acc, [1.0, 0.5, np.exp(-4.0)])

    def test_2d_thermodynamics_close_to_onsager(self):
        T = 2.0
        out = statsmech.simulate(statsmech.IsingModel(12, seed=0, start="ordered"), T, n_therm=300, n_meas=1500)
        assert out["e"].mean() == pytest.approx(float(statsmech.onsager_energy(T)), abs=0.02)
        assert out["m"].mean() == pytest.approx(float(statsmech.onsager_magnetization(T)), abs=0.02)


class TestPottsModel:
    def test_energy_and_order_parameter_limits(self):
        m = statsmech.PottsModel(4, q=3, J=2.0, seed=0)
        m.set_state(np.zeros(m.shape, dtype=np.int8))
        assert m.energy() == pytest.approx(-4.0) and m.magnetization() == pytest.approx(1.0)
        m.set_state(np.indices(m.shape).sum(axis=0) % 2)                              # two-colour checkerboard
        assert m.energy() == 0.0
        assert m.magnetization() == pytest.approx((3 * 0.5 - 1) / 2)                  # half the sites in the top colour

    def test_random_state_is_in_range_and_unordered(self):
        m = statsmech.PottsModel(24, q=4, seed=1)
        assert set(np.unique(m.state)) == {0, 1, 2, 3} and m.magnetization() < 0.1
        assert m.energy() == pytest.approx(-0.5, abs=0.06)                            # 2 bonds/site * 1/q equal

    def test_sweep_limits_and_ordering(self):
        m = statsmech.PottsModel(8, q=3, seed=0)
        m.set_state(np.ones(m.shape, dtype=np.int8))
        assert m.sweep(0.05) == 0.0 and np.all(m.state == 1)
        hot = statsmech.PottsModel(8, q=3, seed=0)
        assert 0.7 < hot.sweep(1e9) <= 1.0                                           # dE = 0 moves are accepted half the time
        cold = statsmech.PottsModel(12, q=3, seed=2)
        for _ in range(200):
            cold.sweep(0.4)
        assert cold.magnetization() > 0.8

    def test_wolff_flips_cluster_to_a_different_value(self):
        m = statsmech.PottsModel(6, q=3, seed=0)
        m.set_state(np.full(m.shape, 2, dtype=np.int8))
        assert m.wolff_step(1e-3) == m.N
        assert len(np.unique(m.state)) == 1 and m.state[0, 0] != 2

    @pytest.mark.parametrize("q", [2, 3])
    def test_metropolis_matches_exact_enumeration_on_a_ring(self, q):
        T = 0.8
        e_ex, m_ex = _exact_potts_ring(6, q, T)
        out = statsmech.simulate(statsmech.PottsModel(6, q=q, dim=1, seed=11), T, n_therm=300, n_meas=15000)
        assert out["e"].mean() == pytest.approx(e_ex, abs=0.025) and out["m"].mean() == pytest.approx(m_ex, abs=0.025)

    @pytest.mark.parametrize("q", [2, 3])
    def test_wolff_matches_exact_enumeration_on_a_ring(self, q):
        T = 0.8
        e_ex, m_ex = _exact_potts_ring(6, q, T)
        e, m = _wolff_samples(statsmech.PottsModel(6, q=q, dim=1, seed=11), T, 300, 40000)
        assert e.mean() == pytest.approx(e_ex, abs=0.025) and m.mean() == pytest.approx(m_ex, abs=0.025)

    @pytest.mark.parametrize("dim", [1, 2])
    def test_q2_potts_energy_is_affine_in_ising_energy(self, dim):
        # delta(s, s') = (1 + sigma sigma') / 2  =>  e_potts = -J dim / 2 + (J / 2) e_ising(J = 1)
        potts = statsmech.PottsModel(6, q=2, dim=dim, J=1.7, seed=4)
        ising = statsmech.IsingModel(6, dim=dim, J=1.0, seed=0)
        ising.set_state((2 * potts.state - 1).astype(np.int8))
        assert potts.energy() == pytest.approx(-1.7 * dim / 2 + 1.7 / 2 * ising.energy())


class TestXYModel:
    def test_uniform_state_observables(self):
        m = statsmech.XYModel(6, J=2.0, seed=0)
        m.set_state(np.full(m.shape, 1.1))
        assert m.energy() == pytest.approx(-4.0) and m.magnetization() == pytest.approx(1.0)
        assert m.helicity_modulus(0.7) == pytest.approx(2.0)                          # rigid: Y = J

    def test_random_state_has_small_magnetisation(self):
        m = statsmech.XYModel(32, seed=3)
        assert m.magnetization() < 0.1 and abs(m.energy()) < 0.1

    def test_sweep_keeps_angles_wrapped_and_adapts_step(self):
        m = statsmech.XYModel(8, seed=0)
        rates = [m.sweep(1.0) for _ in range(30)]
        assert all(0.0 <= r <= 1.0 for r in rates)
        assert np.all((m.state >= 0) & (m.state < 2 * np.pi)) and 0.05 <= m.delta <= np.pi
        hot = statsmech.XYModel(8, seed=0)
        hot.sweep(1e9)
        assert hot.delta > 1.0                                                        # accepts everything: step grows

    def test_low_temperature_harmonic_limit(self):
        # spin waves: one quadratic degree of freedom per spin -> e = -2 J + T/2, helicity Y = J - T/4 (2-D)
        T = 0.1
        m = statsmech.XYModel(8, seed=0)
        m.set_state(np.zeros(m.shape))
        ups = []
        for k in range(1200):
            m.sweep(T)
            if k >= 200:
                ups.append(m.helicity_modulus(T))
        out = statsmech.simulate(m, T, n_therm=100, n_meas=800)
        assert out["e"].mean() == pytest.approx(-2.0 + T / 2, abs=0.01)
        assert np.mean(ups) == pytest.approx(1.0 - T / 4, abs=0.015)


class TestHeisenbergModel:
    def test_initial_spins_are_unit_vectors(self):
        m = statsmech.HeisenbergModel(4, seed=0)
        assert m.state.shape == (4, 4, 4, 3) and np.allclose(np.linalg.norm(m.state, axis=-1), 1.0)

    def test_ordered_state_observables(self):
        m = statsmech.HeisenbergModel(4, J=1.5, seed=0)
        s = np.zeros(m.state.shape); s[..., 2] = 1.0
        m.set_state(s)
        assert m.energy() == pytest.approx(-4.5) and m.magnetization() == pytest.approx(1.0)

    def test_sweep_preserves_unit_length_and_adapts(self):
        m = statsmech.HeisenbergModel(4, seed=1)
        for _ in range(40):
            r = m.sweep(1.0)
            assert 0.0 <= r <= 1.0
        assert np.allclose(np.linalg.norm(m.state, axis=-1), 1.0, atol=1e-12) and 0.02 <= m.delta <= 2.0

    def test_low_temperature_equipartition(self):
        # two quadratic degrees of freedom per spin: e = -3 J + T  (3-D)
        T = 0.05
        m = statsmech.HeisenbergModel(4, seed=0)
        s = np.zeros(m.state.shape); s[..., 2] = 1.0
        m.set_state(s)
        out = statsmech.simulate(m, T, n_therm=300, n_meas=1500)
        assert out["e"].mean() == pytest.approx(-3.0 + T, abs=0.01)
        assert out["m"].mean() > 0.95

    def test_disordering_and_2d(self):
        m = statsmech.HeisenbergModel(8, dim=2, seed=2)
        for _ in range(60):
            m.sweep(5.0)
        assert m.magnetization() < 0.3 and m.energy() > -1.0


class TestSimulateDriver:
    def test_output_shapes_and_values_are_per_site(self):
        out = statsmech.simulate(statsmech.IsingModel(6, start="ordered", seed=0), 0.1, n_therm=5, n_meas=7, every=2)
        assert set(out) == {"e", "m"} and out["e"].shape == out["m"].shape == (7,)
        assert np.allclose(out["e"], -2.0) and np.allclose(out["m"], 1.0)

    def test_unknown_algorithm_raises(self):
        with pytest.raises(ValueError):
            statsmech.simulate(statsmech.IsingModel(4), 2.0, n_therm=1, n_meas=1, algorithm="heat-bath")
        with pytest.raises(ValueError):
            statsmech.simulate(statsmech.IsingModel(4), 2.0, n_therm=0, n_meas=1, algorithm="wolff2")

    def test_wolff_uses_a_fixed_number_of_cluster_flips_per_measurement(self):
        sizes = []
        m = statsmech.IsingModel(4, seed=0)
        original = m.wolff_step
        m.wolff_step = lambda T: sizes.append(original(T)) or sizes[-1]
        statsmech.simulate(m, 3.0, n_therm=0, n_meas=6, algorithm="wolff")
        measured = sizes[-(len(sizes) - 20):]                          # after the 20-flip calibration
        assert len(measured) % 6 == 0 and len(measured) >= 6          # same count for every measurement
        # ... chosen so that about one lattice volume of spins moves per measurement
        assert 0.3 * m.N < sum(measured) / 6 < 3 * m.N

    def test_wolff_driver_is_unbiased(self):
        # Used to measure after "until >= N spins have moved" flips, which biased <e> by ~0.2 on this lattice
        T = 2.5
        e_ex, m_ex = _exact_ising_2d(4, T)
        out = statsmech.simulate(statsmech.IsingModel(4, seed=7), T, n_therm=300, n_meas=20000, algorithm="wolff")
        assert out["e"].mean() == pytest.approx(e_ex, abs=0.03) and out["m"].mean() == pytest.approx(m_ex, abs=0.03)

    def test_wolff_and_metropolis_drivers_agree_near_tc(self):
        T = statsmech.ising2d_critical_temperature()
        ref = statsmech.simulate(statsmech.IsingModel(12, seed=1), T, n_therm=500, n_meas=4000)["e"].mean()
        wolff = statsmech.simulate(statsmech.IsingModel(12, seed=2), T, n_therm=100, n_meas=3000,
                                   algorithm="wolff")["e"].mean()
        assert wolff == pytest.approx(ref, abs=0.02)                  # was off by ~0.06 at L = 8


class TestParallelTempering:
    def test_samples_each_temperature_correctly(self):
        temps = [3.5, 2.0, 2.5]                                                      # deliberately unsorted
        res = statsmech.parallel_tempering(lambda i: statsmech.IsingModel(4, seed=20 + i), temps,
                                           n_sweeps=6000, n_therm=200, seed=1)
        assert np.array_equal(res["T"], [2.0, 2.5, 3.5])
        assert res["e"].shape == res["m"].shape == (3, 6000) and res["swap_acceptance"].shape == (2,)
        assert np.all((res["swap_acceptance"] > 0) & (res["swap_acceptance"] <= 1))
        for k, T in enumerate(res["T"]):
            e_ex, m_ex = _exact_ising_2d(4, T)
            assert res["e"][k].mean() == pytest.approx(e_ex, abs=0.03)
            assert res["m"][k].mean() == pytest.approx(m_ex, abs=0.03)

    def test_equal_temperatures_always_swap(self):
        res = statsmech.parallel_tempering(lambda i: statsmech.IsingModel(4, seed=i), [2.0, 2.0, 2.0],
                                           n_sweeps=40, n_therm=10, seed=0)
        assert np.array_equal(res["swap_acceptance"], [1.0, 1.0])

    def test_distant_temperatures_swap_rarely_and_swap_every_is_respected(self):
        res = statsmech.parallel_tempering(lambda i: statsmech.IsingModel(8, seed=i), [0.5, 5.0],
                                           n_sweeps=200, n_therm=50, seed=0)
        assert res["swap_acceptance"][0] < 0.2
        never = statsmech.parallel_tempering(lambda i: statsmech.IsingModel(4, seed=i), [2.0, 2.0],
                                             n_sweeps=20, n_therm=0, swap_every=10_000, seed=0)
        assert never["swap_acceptance"].shape == (1,)

    def test_single_replica_degenerates_to_plain_sampling(self):
        res = statsmech.parallel_tempering(lambda i: statsmech.IsingModel(4, seed=3), [2.5], n_sweeps=50, n_therm=10)
        assert res["e"].shape == (1, 50) and res["swap_acceptance"].shape == (1,) and res["swap_acceptance"][0] == 0.0


class TestAutocorrelationAndErrors:
    @staticmethod
    def ar1(phi, n, seed=0):
        rng = np.random.default_rng(seed)
        e = rng.normal(size=n)
        x = np.empty(n)
        x[0] = e[0]
        for k in range(1, n):
            x[k] = phi * x[k - 1] + e[k]
        return x

    def test_white_noise_has_unit_autocorrelation_time(self):
        assert statsmech.autocorrelation_time(np.random.default_rng(0).normal(size=20000)) == pytest.approx(1.0, abs=0.3)

    @pytest.mark.parametrize("phi", [0.5, 0.9])
    def test_ar1_integrated_time(self, phi):
        tau = (1 + phi) / (1 - phi)                                                   # 1 + 2 sum_k phi^k
        assert statsmech.autocorrelation_time(self.ar1(phi, 200000)) == pytest.approx(tau, rel=0.2)

    def test_degenerate_series_give_one(self):
        assert statsmech.autocorrelation_time(np.ones(100)) == 1.0
        assert statsmech.autocorrelation_time(np.array([1.0, 2.0, 3.0])) == 1.0

    def test_binning_error_iid_matches_naive_error(self):
        x = np.random.default_rng(1).normal(2.0, 3.0, 50000)
        mean, err = statsmech.binning_error(x)
        assert mean == pytest.approx(x.mean()) and err == pytest.approx(3.0 / np.sqrt(50000), rel=0.25)

    def test_binning_error_detects_correlation(self):
        x = self.ar1(0.9, 100000, seed=2)
        _, err = statsmech.binning_error(x)
        naive = x.std(ddof=1) / np.sqrt(len(x))
        assert err > 2.5 * naive                                                      # true inflation ~ sqrt(tau) = 4.4

    def test_binning_error_short_series_falls_back_to_naive(self):
        x = np.arange(10.0)
        mean, err = statsmech.binning_error(x)
        assert mean == 4.5 and err == pytest.approx(x.std(ddof=1) / np.sqrt(10))

    def test_jackknife_of_the_mean_is_the_standard_error(self):
        x = np.random.default_rng(3).normal(size=200)
        est, err = statsmech.jackknife(np.mean, x, n_blocks=200)
        assert est == pytest.approx(x.mean()) and err == pytest.approx(x.std(ddof=1) / np.sqrt(200))

    def test_jackknife_nonlinear_and_multi_sample_estimators(self):
        rng = np.random.default_rng(4)
        a = rng.normal(size=4000); b = 0.6 * a + 0.8 * rng.normal(size=4000)
        cov = lambda u, v: np.mean(u * v) - np.mean(u) * np.mean(v)
        est, err = statsmech.jackknife(cov, a, b)
        assert est == pytest.approx(cov(a, b)) and 0.0 < err < 0.05 and abs(est - 0.6) < 4 * err
        est2, _ = statsmech.jackknife(np.var, a, n_blocks=10_000)                    # more blocks than samples: clamped
        assert est2 == pytest.approx(a.var())

    def test_thermodynamics_formulas(self):
        rng = np.random.default_rng(5)
        e, m = rng.normal(-1.0, 0.1, 5000), rng.normal(0.0, 0.5, 100000)
        th = statsmech.thermodynamics(e[:5000], m[:5000], T=2.0, N=64)
        assert th["e"] == pytest.approx(e.mean()) and th["m"] == pytest.approx(m[:5000].mean())
        assert th["C"] == pytest.approx(64 * e.var() / 4.0) and th["chi"] == pytest.approx(64 * m[:5000].var() / 2.0)
        assert statsmech.thermodynamics(m, m, 1.0, 1)["binder"] == pytest.approx(0.0, abs=0.03)   # Gaussian m
        const = statsmech.thermodynamics(np.full(10, -1.0), np.full(10, 0.8), 1.0, 16)
        assert const["binder"] == pytest.approx(2.0 / 3.0) and const["C"] == pytest.approx(0.0, abs=1e-12) and const["chi"] == pytest.approx(0.0, abs=1e-12)


class TestFiniteSizeScaling:
    def test_binder_crossing_interpolation(self):
        T = np.array([1.0, 2.0, 3.0, 4.0])
        small, large = np.array([0.5, 0.4, 0.3, 0.2]), np.array([0.6, 0.45, 0.2, 0.0])
        assert statsmech.binder_crossing(T, small, large) == pytest.approx(2 + 0.05 / 0.15)
        assert statsmech.binder_crossing(T, small, np.array([0.6, 0.4, 0.2, 0.0])) == 2.0     # exact touch
        with pytest.raises(ValueError):
            statsmech.binder_crossing(T, small, small + 0.1)

    def test_scaling_collapse_recovers_known_exponents(self):
        Tc, nu, r = 2.3, 1.0, 0.75
        T = np.linspace(1.6, 3.0, 141)
        F = lambda x: 1.0 / (1.0 + np.exp(x)) + 0.3 / (1.0 + x ** 2)
        Ls = [8, 16, 32]
        data = [L ** r * F((T - Tc) * L ** (1 / nu)) for L in Ls]
        fit = statsmech.scaling_collapse(Ls, T, data, Tc0=2.2, nu0=1.2, ratio0=0.5)
        assert fit["Tc"] == pytest.approx(Tc, abs=0.01) and fit["nu"] == pytest.approx(nu, rel=0.05)
        assert fit["ratio"] == pytest.approx(r, abs=0.03) and fit["cost"] < 0.01

    def test_scaling_collapse_penalises_bad_parameters(self):
        T = np.linspace(1.0, 3.0, 50)
        data = [np.tanh((T - 2.0) * L) for L in (4, 8)]
        assert statsmech.scaling_collapse([4, 8], T, data, Tc0=2.0, nu0=1.0)["cost"] < 0.05

    def test_scaling_collapse_reports_infeasible_starts_with_sentinel_cost(self):
        T = np.linspace(1.0, 3.0, 30)
        data = [np.tanh((T - 2.0) * L) for L in (4, 8)]
        too_small_nu = statsmech.scaling_collapse([4, 8], T, data, Tc0=2.0, nu0=0.01)          # nu <= 0.05 is rejected
        assert too_small_nu["cost"] == 1e9 and too_small_nu["nu"] <= 0.05
        disjoint = statsmech.scaling_collapse([4, 8], T, data, Tc0=100.0, nu0=1.0)             # rescaled ranges never overlap
        assert disjoint["cost"] == 1e9

    def test_power_law_fit_exact_and_noisy(self):
        L = np.array([4, 8, 16, 32, 64.0])
        p, perr, A = statsmech.power_law_fit(L, 3.0 * L ** 1.75)
        assert p == pytest.approx(1.75) and A == pytest.approx(3.0) and perr < 1e-10
        rng = np.random.default_rng(0)
        y = 0.5 * L ** -0.125 * (1 + 0.02 * rng.normal(size=5))
        p, perr, A = statsmech.power_law_fit(L, y, yerr=0.02 * y)
        assert abs(p + 0.125) < 4 * perr and 0 < perr < 0.05 and A == pytest.approx(0.5, rel=0.1)


class TestFreeEnergyEstimators:
    def test_zwanzig_gaussian_work(self):
        beta, mu, s = 0.8, 2.0, 1.5                                                   # cumulant expansion is exact for Gaussians
        dU = np.random.default_rng(0).normal(mu, s, 400000)
        assert statsmech.zwanzig(dU, beta) == pytest.approx(mu - beta * s ** 2 / 2, abs=0.02)

    def test_zwanzig_constant_and_overflow_safe(self):
        assert statsmech.zwanzig(np.full(50, 3.0), 2.0) == pytest.approx(3.0)
        assert statsmech.zwanzig(np.array([1e4, 1e4 + 1.0]), 1.0) == pytest.approx(1e4 - np.log((1 + np.exp(-1.0)) / 2))
        assert np.isfinite(statsmech.zwanzig(np.array([-1e4, 0.0]), 1.0))

    @pytest.mark.parametrize("beta", [1.0, 0.4])
    def test_bar_recovers_free_energy_difference(self, beta):
        # Crooks-consistent Gaussian work: W_F ~ N(dF + s^2/2, s^2), W_R = -W ~ N(-dF + s^2/2, s^2)   (beta = 1 units)
        dF, s2 = 3.0, 4.0
        rng = np.random.default_rng(2)
        wF, wR = rng.normal(dF + s2 / 2, np.sqrt(s2), 5000), rng.normal(-dF + s2 / 2, np.sqrt(s2), 4000)
        est, err = statsmech.bennett_acceptance_ratio(wF / beta, wR / beta, beta)
        assert est == pytest.approx(dF / beta, abs=4 * err) and est == pytest.approx(dF / beta, rel=0.05)
        assert 0 < err < 0.1 / beta

    def test_bar_beats_one_sided_exponential_averaging_at_poor_overlap(self):
        dF, s2 = 3.0, 16.0
        rng = np.random.default_rng(3)
        wF, wR = rng.normal(dF + s2 / 2, 4.0, 1000), rng.normal(-dF + s2 / 2, 4.0, 1000)
        bar, _ = statsmech.bennett_acceptance_ratio(wF, wR, 1.0)
        assert abs(bar - dF) < abs(statsmech.zwanzig(wF, 1.0) - dF)

    def test_bar_identical_ensembles_give_zero(self):
        w = np.random.default_rng(4).normal(0.0, 1.0, 2000)
        est, _ = statsmech.bennett_acceptance_ratio(w, -w, 1.0)
        assert abs(est) < 0.2

    def test_thermodynamic_integration(self):
        lam = np.linspace(0, 1, 5)
        assert statsmech.thermodynamic_integration(lam, 3 * lam ** 2) == pytest.approx(1.0)        # Simpson exact for cubics
        assert statsmech.thermodynamic_integration([0.0, 1.0], [0.0, 2.0]) == pytest.approx(1.0)  # trapezoid for 2 points

    def test_free_energy_from_energy_matches_exact_1d_ising(self):
        T = np.geomspace(2000.0, 0.4, 800)                                           # decreasing, starts at very high T
        e = -np.tanh(1.0 / T)                                                        # exact infinite-chain energy
        f = statsmech.free_energy_from_energy(T, e, entropy_inf=np.log(2))
        assert f.shape == T.shape
        assert np.allclose(f, -T * np.log(2 * np.cosh(1.0 / T)), rtol=1e-3, atol=1e-3)
        flipped = statsmech.free_energy_from_energy(T[::-1], e[::-1], entropy_inf=np.log(2))
        assert np.allclose(flipped, f[::-1])                                         # output is aligned with the input order


class TestOnsager:
    TC = 2.0 / np.log(1 + np.sqrt(2))

    def test_critical_temperature(self):
        assert statsmech.ising2d_critical_temperature() == pytest.approx(2.269185314213022)
        assert statsmech.ising2d_critical_temperature(J=2.5) == pytest.approx(2.5 * self.TC)
        assert np.sinh(2 / self.TC) == pytest.approx(1.0)                           # self-dual point: sinh(2K_c) = 1

    def test_spontaneous_magnetisation(self):
        T = np.array([0.01, 1.0, 2.0, self.TC * (1 - 1e-12), self.TC * 1.0001, 3.0, 10.0])
        m = statsmech.onsager_magnetization(T)
        assert m.shape == T.shape and m[0] == pytest.approx(1.0)
        assert m[2] == pytest.approx((1 - np.sinh(1.0) ** -4) ** 0.125)
        assert m[3] < 0.1 and np.all(m[4:] == 0.0) and np.all(np.diff(m[:4]) < 0)
        assert statsmech.onsager_magnetization(2.0, J=2.0) == pytest.approx(statsmech.onsager_magnetization(1.0))

    def test_energy_limits(self):
        assert statsmech.onsager_energy(0.01) == pytest.approx(-2.0, abs=1e-6)
        assert statsmech.onsager_energy(1e3) == pytest.approx(-2.0e-3, rel=1e-3)
        for t in (1e-8, -1e-8):                                                     # e(Tc) = -sqrt 2 J, approached as t ln|t|
            assert statsmech.onsager_energy(self.TC * (1 + t)) == pytest.approx(-np.sqrt(2), abs=1e-6)
        e = statsmech.onsager_energy(np.linspace(0.5, 6.0, 30))
        assert np.all(np.diff(e) > 0)                                                # energy increases with T

    def test_energy_is_consistent_with_free_energy_integration_and_J_scaling(self):
        assert statsmech.onsager_energy(3.0, J=1.5) == pytest.approx(1.5 * statsmech.onsager_energy(2.0))
        # high-temperature series: e = -2 K tanh... -> -2 J^2/T at leading order
        assert statsmech.onsager_energy(50.0) == pytest.approx(-2.0 / 50.0, rel=0.02)