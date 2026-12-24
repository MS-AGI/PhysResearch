"""tests/test_domains_spectral.py

Tests for ``physresearch.domains.spectral``: Chebyshev / Fourier / Legendre tools, Sturm-Liouville and DVR
eigenproblems, spectral counting (Weyl, heat trace), level statistics and Green functions.
Every oracle is a closed form (Bessel zeros, Airy zeros, oscillator levels, Weyl asymptotics) or an exact quadrature.
"""
import numpy as np
import pytest
from scipy.special import jn_zeros

from physresearch.domains import spectral as sp


class TestQuadratureAndDifferentiation:
    def test_clenshaw_curtis_integrates_exponential(self):
        x, w = sp.chebyshev_nodes(16, (0, 1)), sp.clenshaw_curtis(16, (0, 1))
        assert w @ np.exp(x) == pytest.approx(np.e - 1, abs=1e-13)

    def test_gauss_lobatto_weights_and_derivative(self):
        x, w, D = sp.legendre_gauss_lobatto(8)
        assert w.sum() == pytest.approx(2.0, abs=1e-13)
        assert np.abs(D @ x ** 3 - 3 * x ** 2).max() < 1e-12

    def test_fourier_second_derivative(self):
        D, x = sp.fourier_diff(16, 2)
        assert np.abs(D @ np.sin(x) + np.sin(x)).max() < 1e-12
        assert np.abs(D - D.T).max() < 1e-12              # even-order operator is symmetric

    def test_chebyshev_interpolation_spectral(self):
        D, x = sp.cheb(24)
        f = np.exp(np.sin(2 * x))
        xx = np.linspace(-1, 1, 17)
        assert np.abs(sp.chebyshev_interpolate(f, xx) - np.exp(np.sin(2 * xx))).max() < 1e-10


class TestSturmLiouville:
    def test_dirichlet_levels_are_squares(self):
        r = sp.sturm_liouville(bounds=(0, np.pi), N=32, n_eigs=5)
        assert np.abs(r.values - np.arange(1, 6) ** 2).max() < 1e-9

    def test_neumann_has_zero_mode(self):
        r = sp.sturm_liouville(bounds=(0, np.pi), N=32, bc="neumann", n_eigs=4)
        assert np.abs(r.values - np.array([0, 1, 4, 9])).max() < 1e-9

    def test_periodic_pairs(self):
        r = sp.sturm_liouville(bounds=(0, 2 * np.pi), N=32, bc="periodic", n_eigs=5)
        assert np.abs(r.values - np.array([0, 0, 1, 1, 4])).max() < 1e-9      # 0, then n^2 twice (sin and cos)

    def test_airy_zeros(self):
        r = sp.sturm_liouville(q=lambda x: x, bounds=(0, 40), N=120, n_eigs=2)
        assert r.values == pytest.approx([2.338107410459767, 4.087949444130970], abs=1e-6)

    def test_harmonic_oscillator(self):
        r = sp.sturm_liouville(p=0.5, q=lambda x: 0.5 * x ** 2, bounds=(-12, 12), N=120, n_eigs=5)
        assert np.abs(r.values - (np.arange(5) + 0.5)).max() < 1e-8

    def test_eigenfunction_interpolation(self):
        r = sp.sturm_liouville(bounds=(0, np.pi), N=32, n_eigs=3)
        xx = np.linspace(0, np.pi, 7)
        f = np.abs(r.evaluate(0, xx))
        assert np.abs(f / f.max() - np.sin(xx)).max() < 1e-10


class TestDVR:
    def test_2d_oscillator_degeneracies(self):
        r = sp.schrodinger_dvr(lambda X: 0.5 * (X ** 2).sum(1), [(-8, 8)] * 2, n=40, n_states=10)
        assert np.abs(r.values - [1, 2, 2, 3, 3, 3, 4, 4, 4, 4]).max() < 1e-8

    def test_3d_oscillator(self):
        r = sp.schrodinger_dvr(lambda X: 0.5 * (X ** 2).sum(1), [(-7, 7)] * 3, n=24, n_states=4)
        assert np.abs(r.values - [1.5, 2.5, 2.5, 2.5]).max() < 1e-6

    def test_matrix_free_path_keeps_every_degenerate_copy(self):
        """Regression: a plain Lanczos run returned [1.5, 2.5, 2.5, 3.5] here (one 2.5 copy lost)."""
        r = sp.schrodinger_dvr(lambda X: 0.5 * (X ** 2).sum(1), [(-7, 7)] * 3, n=24, n_states=11, dense_limit=10)
        assert np.abs(r.values - [1.5] - np.array([0, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3])).max() < 1e-6


@pytest.fixture(scope="module")
def disk():
    z = []
    for m in range(0, 60):
        z += list(jn_zeros(m, 40) ** 2) * (1 if m == 0 else 2)
    return np.sort(z)


class TestCounting:
    def test_counting_function_and_weyl(self, disk):
        lam = disk[300]
        n = float(sp.counting_function(disk, lam))
        assert n == pytest.approx(301, abs=1)
        # two-term Weyl law (area, perimeter) is within 2% at N ~ 300
        assert float(sp.weyl_law(np.pi, lam, 2, 2 * np.pi)) == pytest.approx(n, rel=0.02)

    def test_heat_trace_three_term_expansion(self, disk):
        t = 0.01
        exact = float(sp.heat_trace(disk[disk < 4000], t))
        asymp = np.pi / (4 * np.pi * t) - 2 * np.pi / (8 * np.sqrt(np.pi * t)) + 1 / 6   # area, perimeter, curvature
        assert exact == pytest.approx(asymp, rel=1e-3)


class TestLevelStatistics:
    def test_poisson_and_goe_are_told_apart(self):
        rng = np.random.default_rng(1)
        pois = sp.level_statistics(np.sort(rng.uniform(0, 1000, 800)))
        assert pois.ensemble == "poisson" and pois.brody < 0.2
        A = rng.normal(size=(600, 600))
        goe = sp.level_statistics(np.linalg.eigvalsh((A + A.T) / 2))
        assert goe.ensemble == "goe" and goe.brody > 0.7

    def test_mean_spacing_ratio_of_goe(self):
        rng = np.random.default_rng(1)
        rs = []
        for _ in range(30):
            A = rng.normal(size=(300, 300))
            rs += list(sp.spacing_ratios(np.linalg.eigvalsh((A + A.T) / 2)[75:225]))
        assert np.mean(rs) == pytest.approx(0.531, abs=0.02)


class TestGreenFunction:
    def test_resolvent_identity(self):
        rng = np.random.default_rng(0)
        A = rng.normal(size=(40, 40)); H = (A + A.T) / 2
        import scipy.sparse as sps
        G = sp.green_function(sps.csc_matrix(H), 0.3, eta=0.05)
        assert np.abs((0.3 + 0.05j) * np.eye(40) @ G - H @ G - np.eye(40)).max() < 1e-10


class TestEigshComplete:
    def test_recovers_all_copies_of_a_degenerate_level(self):
        import scipy.sparse as sps
        d = np.repeat([1.0, 2.0, 3.0, 4.0], 3)                       # every level triply degenerate
        A = sps.diags(np.concatenate([d, np.linspace(5, 50, 600)])).tocsc()
        w, U = sp.eigsh_complete(A, 5, which="SA", tol=1e-12)
        assert np.abs(w - [1, 1, 1, 2, 2]).max() < 1e-9
        assert np.abs(U.T @ U - np.eye(5)).max() < 1e-9

    def test_shift_invert_interior(self):
        import scipy.sparse as sps
        d = np.concatenate([np.repeat([10.0], 4), np.linspace(20, 100, 800), np.linspace(-90, 0, 500)])
        w, _ = sp.eigsh_complete(sps.diags(d).tocsc(), 4, sigma=10.2, tol=1e-12)
        assert np.abs(w - 10.0).max() < 1e-9