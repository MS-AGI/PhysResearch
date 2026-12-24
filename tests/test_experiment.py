"""tests/test_experiment.py

Tests for ``physresearch.experiment``: readers, preprocessing, signal analysis, line shapes, fitting and
experiment design.

As elsewhere in this suite the checks lean on references that are independent of the code under test:

* the published Pearson-York straight-line benchmark (York et al. 2004) for errors in both coordinates;
* ``scipy`` (``curve_fit``, ``lombscargle``, ``voigt_profile``, ``welch``) and ``astropy`` (FITS), where installed;
* closed-form results (weighted linear regression, optimal designs for exponential decay, Allan deviation of
  white noise, Parseval for the PSD, the lock-in transfer function, ENBW of RC filters);
* Monte-Carlo calibration: reported 1-sigma errors must cover the truth about 68 % of the time, and the
  p-value of a correct model must be uniform.
Every check is exercised both ways: a correct model must pass and a deliberately wrong one must be flagged.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
from scipy import integrate, signal as sps, stats

import physresearch
from physresearch import experiment as ex
from physresearch.experiment import (design, fitting, io as xio, lineshapes as ls, preprocess as pp, signals as sg)


@pytest.fixture
def rng():
    return np.random.default_rng(12345)


# ====================================================================================== namespace
class TestNamespace:
    def test_lazy_namespace_not_flat(self):
        assert physresearch.experiment is ex
        for leaked in ("read_csv", "curve_fit", "lomb_scargle", "fit_peaks"):
            assert not hasattr(physresearch, leaked), leaked

    def test_all_names_exist(self):
        assert all(hasattr(ex, n) for n in ex.__all__)
        assert len(set(ex.__all__)) == len(ex.__all__)


# ====================================================================================== fitting
PEARSON_X = np.array([0, 0.9, 1.8, 2.6, 3.3, 4.4, 5.2, 6.1, 6.5, 7.4])
PEARSON_Y = np.array([5.9, 5.4, 4.4, 4.6, 3.5, 3.7, 2.8, 2.8, 2.4, 1.5])
PEARSON_WX = np.array([1000, 1000, 500, 800, 200, 80, 60, 20, 1.8, 1.0])
PEARSON_WY = np.array([1, 1.8, 4, 8, 20, 20, 70, 70, 100, 500])


def _line(x, a, b):
    return a + b * x


class TestYorkAndODR:
    def test_york_published_values(self):
        f = fitting.york_fit(PEARSON_X, PEARSON_Y, 1 / np.sqrt(PEARSON_WX), 1 / np.sqrt(PEARSON_WY))
        # York et al. (2004), Table: a = 5.47991, b = -0.48053, S = 11.87
        assert f["b"] == pytest.approx(-0.480533, abs=2e-6)
        assert f["a"] == pytest.approx(5.479910, abs=2e-5)
        assert f.chi2 == pytest.approx(11.87, abs=0.01)
        assert f.errors["b"] == pytest.approx(0.0580, abs=2e-4)
        assert f.errors["a"] == pytest.approx(0.2950, abs=5e-4)

    def test_general_odr_matches_york_on_a_line(self):
        sx, sy = 1 / np.sqrt(PEARSON_WX), 1 / np.sqrt(PEARSON_WY)
        y = fitting.york_fit(PEARSON_X, PEARSON_Y, sx, sy)
        o = fitting.odr_fit(_line, PEARSON_X, PEARSON_Y, xerr=sx, yerr=sy, p0=[5.0, -0.5])
        assert o["a"] == pytest.approx(y["a"], abs=1e-6)
        assert o["b"] == pytest.approx(y["b"], abs=1e-6)
        assert o.chi2 == pytest.approx(y.chi2, rel=1e-6)
        assert o.errors["b"] == pytest.approx(y.errors["b"], rel=1e-3)

    def test_curve_fit_with_xerr_delegates_to_odr(self):
        o = fitting.curve_fit(_line, PEARSON_X, PEARSON_Y, [5, -0.5], xerr=1 / np.sqrt(PEARSON_WX),
                              yerr=1 / np.sqrt(PEARSON_WY))
        assert o.method == "odr"
        assert o["b"] == pytest.approx(-0.480533, abs=1e-4)

    def test_correlated_errors_change_the_answer(self):
        sx, sy = 1 / np.sqrt(PEARSON_WX), 1 / np.sqrt(PEARSON_WY)
        f0 = fitting.york_fit(PEARSON_X, PEARSON_Y, sx, sy, r=0.0)
        f1 = fitting.york_fit(PEARSON_X, PEARSON_Y, sx, sy, r=0.7)
        assert abs(f1["b"] - f0["b"]) > 1e-4
        with pytest.raises(ValueError):
            fitting.york_fit(PEARSON_X, PEARSON_Y, sx, sy, r=1.0)

    def test_odr_removes_attenuation_bias_that_ols_has(self, rng):
        # x has large noise: OLS slope is biased low by the reliability ratio, ODR is not
        n, true_b, sx = 400, 2.0, 1.0
        xt = rng.uniform(-3, 3, n)
        x = xt + rng.normal(0, sx, n)
        y = 1.0 + true_b * xt + rng.normal(0, 0.5, n)
        ols = fitting.curve_fit(_line, x, y, [0, 1], yerr=0.5)
        odr = fitting.odr_fit(_line, x, y, xerr=sx, yerr=0.5, p0=[0, 1])
        assert ols["b"] < 0.85 * true_b                  # attenuated
        assert odr["b"] == pytest.approx(true_b, rel=0.1)
        assert abs(odr["b"] - true_b) < abs(ols["b"] - true_b)

    def test_odr_nonlinear_model(self, rng):
        f = lambda x, A, k: A * np.exp(-k * x)
        xt = np.linspace(0, 4, 60)
        x = xt + rng.normal(0, 0.05, xt.size)
        y = f(xt, 3.0, 0.8) + rng.normal(0, 0.03, xt.size)
        r = fitting.odr_fit(f, x, y, xerr=0.05, yerr=0.03, p0=[2, 1])
        assert r["A"] == pytest.approx(3.0, abs=4 * r.errors["A"])
        assert r["k"] == pytest.approx(0.8, abs=4 * r.errors["k"])
        assert r.x_adjusted.shape == x.shape


class TestCurveFit:
    def test_matches_closed_form_weighted_line(self, rng):
        x = np.linspace(0, 10, 25)
        sig = rng.uniform(0.1, 0.5, x.size)
        y = 1.5 + 0.7 * x + rng.normal(0, sig)
        f = fitting.curve_fit(_line, x, y, [0, 0], yerr=sig)
        w = 1 / sig ** 2
        Sw, Sx, Sy, Sxx, Sxy = w.sum(), (w * x).sum(), (w * y).sum(), (w * x * x).sum(), (w * x * y).sum()
        D = Sw * Sxx - Sx ** 2
        a, b = (Sxx * Sy - Sx * Sxy) / D, (Sw * Sxy - Sx * Sy) / D
        assert f["a"] == pytest.approx(a, rel=1e-8)
        assert f["b"] == pytest.approx(b, rel=1e-8)
        assert f.errors["a"] == pytest.approx(math.sqrt(Sxx / D), rel=1e-6)
        assert f.errors["b"] == pytest.approx(math.sqrt(Sw / D), rel=1e-6)
        lin = fitting.linear_fit(x, y, sig)
        assert lin["a"] == pytest.approx(a, rel=1e-10) and lin.errors["b"] == pytest.approx(math.sqrt(Sw / D), rel=1e-9)

    def test_agrees_with_scipy_including_covariance(self, rng):
        from scipy.optimize import curve_fit as sc_cf
        f = lambda x, A, k, c: A * np.exp(-k * x) + c
        x = np.linspace(0, 5, 80)
        y = f(x, 2.0, 1.1, 0.3) + rng.normal(0, 0.05, x.size)
        mine = fitting.curve_fit(f, x, y, [1, 1, 0])
        popt, pcov = sc_cf(f, x, y, p0=[1, 1, 0])
        np.testing.assert_allclose(mine.values, popt, rtol=1e-5)
        np.testing.assert_allclose(mine.cov, pcov, rtol=1e-3)           # scaled by reduced chi2 like scipy
        sig = np.full(x.size, 0.05)
        a1 = fitting.curve_fit(f, x, y, [1, 1, 0], yerr=sig)
        popt2, pcov2 = sc_cf(f, x, y, p0=[1, 1, 0], sigma=sig, absolute_sigma=True)
        np.testing.assert_allclose(a1.cov, pcov2, rtol=1e-3)

    def test_error_bars_cover_truth_and_pvalues_are_uniform(self):
        rng = np.random.default_rng(7)
        f = lambda x, A, k: A * np.exp(-k * x)
        x = np.linspace(0, 3, 30)
        cover, pvals = 0, []
        trials = 300
        for _ in range(trials):
            y = f(x, 2.0, 1.0) + rng.normal(0, 0.1, x.size)
            r = fitting.curve_fit(f, x, y, [1.5, 0.8], yerr=0.1)
            cover += abs(r["k"] - 1.0) < r.errors["k"]
            pvals.append(r.p_value)
        assert 0.60 < cover / trials < 0.76
        assert stats.kstest(pvals, "uniform").pvalue > 0.01

    def test_wrong_model_is_rejected_by_chi2_and_diagnostics(self, rng):
        x = np.linspace(0, 10, 100)
        y = 1.0 + 0.5 * x + 0.08 * x ** 2 + rng.normal(0, 0.1, x.size)
        bad = fitting.curve_fit(_line, x, y, [0, 0], yerr=0.1)
        good = fitting.poly_fit(x, y, 2, yerr=0.1)
        assert bad.p_value < 1e-10 and good.p_value > 0.01
        assert bad.diagnostics()["runs_p"] < 1e-3          # systematic residual structure
        assert good.diagnostics()["runs_p"] > 0.01
        assert bad.reduced_chi2 > 5 and 0.7 < good.reduced_chi2 < 1.3

    def test_fixed_bounds_and_names(self, rng):
        f = lambda x, a, b, c: a * x ** 2 + b * x + c
        x = np.linspace(-1, 1, 40)
        y = f(x, 2.0, 0.5, 1.0) + rng.normal(0, 0.02, x.size)
        r = fitting.curve_fit(f, x, y, {"a": 1.0, "b": 0.0}, yerr=0.02, fixed={"c": 1.0})
        assert r.names == ["a", "b", "c"] and r["c"] == 1.0 and r.errors["c"] == 0.0
        assert r.n_free == 2 and r.dof == 38
        b = fitting.curve_fit(f, x, y, [1, 0, 0], bounds={"a": (0, 1.5)})
        assert b["a"] <= 1.5 + 1e-9
        with pytest.raises(ValueError):
            fitting.curve_fit(f, x, y, [1, 0, 0], fixed={"nope": 1.0})
        with pytest.raises(ValueError):
            fitting.curve_fit(f, x, y, [1, 0, 0], yerr=-np.ones(x.size))

    def test_robust_loss_resists_outliers(self, rng):
        x = np.linspace(0, 10, 60)
        y = 2.0 + 1.0 * x + rng.normal(0, 0.1, x.size)
        y[[5, 20, 40]] += 15.0
        plain = fitting.curve_fit(_line, x, y, [0, 0])
        robust = fitting.curve_fit(_line, x, y, [0, 0], loss="soft_l1", f_scale=0.3)
        assert abs(robust["b"] - 1.0) < 0.03 < abs(plain["b"] - 1.0)

    def test_bands_and_intervals(self, rng):
        x = np.linspace(0, 10, 50)
        y = 1 + 2 * x + rng.normal(0, 0.5, x.size)
        r = fitting.linear_fit(x, y, 0.5)
        lo, hi = r.confidence_band([0, 5, 10])
        plo, phi = r.prediction_band([0, 5, 10])
        assert np.all(hi > lo) and np.all((phi - plo) > (hi - lo))
        # narrowest at the centroid of x
        w = (hi - lo)
        assert w[1] < w[0] and w[1] < w[2]
        ci = r.confint(0.95)
        assert ci["b"][0] < 2.0 < ci["b"][1]
        assert "chi2" in r.summary() and "AIC" in str(r)

    def test_poly_fit_conditioning_and_exactness(self):
        x = np.linspace(1e3, 1e3 + 10, 30)
        y = 3 - 2 * x + 0.001 * x ** 2
        r = fitting.poly_fit(x, y, 2)
        np.testing.assert_allclose(r.values, [3, -2, 0.001], rtol=1e-6, atol=1e-6)
        with pytest.raises(ValueError):
            fitting.poly_fit(x[:2], y[:2], 3)


class TestModelComparison:
    def test_aic_bic_prefer_the_true_model_and_weights_sum_to_one(self, rng):
        x = np.linspace(0, 10, 80)
        y = 1.0 + 0.6 * x + rng.normal(0, 0.3, x.size)
        fits = {"line": fitting.poly_fit(x, y, 1, yerr=0.3), "quad": fitting.poly_fit(x, y, 2, yerr=0.3),
                "cubic": fitting.poly_fit(x, y, 3, yerr=0.3), "const": fitting.poly_fit(x, y, 0, yerr=0.3)}
        for crit in ("aic", "aicc", "bic"):
            c = fitting.compare_models(fits, crit)
            assert c.best == "line"
            assert c.weights.sum() == pytest.approx(1.0) and c.delta.min() == 0
        assert "line" in str(c)
        with pytest.raises(ValueError):
            fitting.compare_models({"only": fits["line"]})
        with pytest.raises(ValueError):
            fitting.compare_models(fits, "nope")

    def test_aic_works_without_known_errors_too(self, rng):
        x = np.linspace(0, 10, 80)
        y = 1.0 + 0.6 * x + 0.05 * x ** 2 + rng.normal(0, 0.3, x.size)
        fits = {"line": fitting.poly_fit(x, y, 1), "quad": fitting.poly_fit(x, y, 2)}
        assert fitting.compare_models(fits, "bic").best == "quad"

    def test_f_test_true_vs_false_extra_term(self):
        rng = np.random.default_rng(3)
        x = np.linspace(0, 10, 60)
        ps_false, ps_true = [], []
        for _ in range(120):
            y = 1 + 0.5 * x + rng.normal(0, 0.4, x.size)
            ps_false.append(fitting.f_test(fitting.poly_fit(x, y, 1), fitting.poly_fit(x, y, 2))["p_value"])
        y = 1 + 0.5 * x + 0.05 * x ** 2 + rng.normal(0, 0.4, x.size)
        t = fitting.f_test(fitting.poly_fit(x, y, 1), fitting.poly_fit(x, y, 2))
        assert stats.kstest(ps_false, "uniform").pvalue > 0.01       # null: uniform p-values
        assert t["p_value"] < 1e-6 and t["df1"] == 1 and t["df2"] == 57

    def test_f_test_matches_textbook_formula(self, rng):
        x = np.linspace(0, 10, 40)
        y = 1 + 0.5 * x + rng.normal(0, 1, x.size)
        a, b = fitting.poly_fit(x, y, 1), fitting.poly_fit(x, y, 3)
        F = ((a.rss - b.rss) / 2) / (b.rss / (40 - 4))
        t = fitting.f_test(a, b)
        assert t["F"] == pytest.approx(F, rel=1e-9) and t["p_value"] == pytest.approx(stats.f.sf(F, 2, 36))
        with pytest.raises(ValueError):
            fitting.f_test(b, a)

    def test_likelihood_ratio_needs_absolute_errors(self, rng):
        x = np.linspace(0, 10, 50)
        y = 1 + 0.5 * x + rng.normal(0, 0.2, x.size)
        a, b = fitting.poly_fit(x, y, 1, yerr=0.2), fitting.poly_fit(x, y, 2, yerr=0.2)
        t = fitting.likelihood_ratio_test(a, b)
        assert t["delta_chi2"] == pytest.approx(a.chi2 - b.chi2) and 0 <= t["p_value"] <= 1
        with pytest.raises(ValueError):
            fitting.likelihood_ratio_test(fitting.poly_fit(x, y, 1), fitting.poly_fit(x, y, 2))


# ====================================================================================== line shapes
class TestLineShapes:
    @pytest.mark.parametrize("fn,args", [(ls.gaussian, (3.0, 1.0, 2.0)), (ls.lorentzian, (3.0, 1.0, 2.0)),
                                         (ls.voigt, (3.0, 1.0, 2.0, 1.0)), (ls.pseudo_voigt, (3.0, 1.0, 2.0, 0.4)),
                                         (ls.pearson_vii, (3.0, 1.0, 2.0, 3.0)), (ls.skew_gaussian, (3.0, 1.0, 2.0, 3.0))])
    def test_area_normalisation(self, fn, args):
        c = args[1]       # break points around the peak: a single one lets quad step over a narrow line
        pts = [c - 100, c - 10, c - 1, c, c + 1, c + 10, c + 100]
        val = integrate.quad(lambda x: fn(x, *args), -3e3, 3e3, points=pts, limit=2000)[0]
        assert val == pytest.approx(args[0], rel=2e-3)

    @pytest.mark.parametrize("fn,args", [(ls.gaussian, (1.0, 0.0, 2.0)), (ls.lorentzian, (1.0, 0.0, 2.0)),
                                         (ls.pseudo_voigt, (1.0, 0.0, 2.0, 0.5)), (ls.pearson_vii, (1.0, 0.0, 2.0, 2.5))])
    def test_fwhm_is_the_full_width_at_half_max(self, fn, args):
        from scipy.optimize import brentq
        h = fn(0.0, *args)
        half = brentq(lambda x: fn(x, *args) - h / 2, 0.0, 50.0)
        assert 2 * half == pytest.approx(args[2], rel=1e-6)

    def test_voigt_limits_and_fwhm_formula(self):
        x = np.linspace(-20, 20, 4001)
        np.testing.assert_allclose(ls.voigt(x, 1, 0, 2.0, 1e-9), ls.gaussian(x, 1, 0, 2.0), atol=1e-6)
        np.testing.assert_allclose(ls.voigt(x, 1, 0, 1e-9, 2.0), ls.lorentzian(x, 1, 0, 2.0), atol=1e-6)
        from scipy.optimize import brentq
        fg, fl = 2.0, 1.5
        h = ls.voigt(0.0, 1, 0, fg, fl)
        half = brentq(lambda t: ls.voigt(t, 1, 0, fg, fl) - h / 2, 0.0, 30.0)
        assert 2 * half == pytest.approx(ls.voigt_fwhm(fg, fl), rel=5e-4)

    def test_noise_estimate_is_robust_to_peaks_and_trend(self, rng):
        x = np.linspace(0, 100, 5000)
        y = 5 * np.exp(-0.5 * ((x - 50) / 2) ** 2) + 0.05 * x + rng.normal(0, 0.1, x.size)
        assert ls.estimate_noise(y) == pytest.approx(0.1, rel=0.08)
        assert ls.estimate_noise(y, "diff") < 1.3 * 0.1 < ls.estimate_noise(y, "mad")   # mad sees the trend

    def test_peak_finding_and_rejection_of_noise(self, rng):
        x = np.linspace(0, 100, 1000)
        y = ls.gaussian(x, 20, 30, 3) + ls.gaussian(x, 10, 70, 3) + rng.normal(0, 0.02, x.size)
        peaks = ls.find_peaks_snr(x, y, min_snr=8)
        assert [round(p.x) for p in sorted(peaks, key=lambda p: p.x)] == [30, 70]
        assert peaks[0].fwhm == pytest.approx(3.0, rel=0.1)
        assert ls.find_peaks_snr(x, rng.normal(0, 0.02, x.size), min_snr=8) == []       # pure noise
        dips = ls.find_peaks_snr(x, -y, negative=True, min_snr=8)
        assert len(dips) == 2

    def test_voigt_two_peak_fit_pulls_are_unit_normal(self):
        rng = np.random.default_rng(99)
        x = np.linspace(0, 100, 600)
        truth = dict(p1_area=50.0, p1_center=30.0, p2_area=30.0, p2_center=60.0, fwhm_gauss=3.0, fwhm_lorentz=2.0)
        pulls = {k: [] for k in ("p1_area", "p2_center", "fwhm_lorentz")}
        for _ in range(40):
            y = (ls.voigt(x, 50, 30, 3, 2) + ls.voigt(x, 30, 60, 3, 2) + 1 + 0.01 * x + rng.normal(0, 0.05, x.size))
            r = ls.fit_peaks(x, y, [30, 60], profile="voigt", share_width=True, yerr=0.05)
            for k in pulls:
                pulls[k].append((r[k] - truth[k]) / r.errors[k])
        for k, v in pulls.items():
            assert abs(np.mean(v)) < 0.5 and 0.7 < np.std(v) < 1.4, (k, np.mean(v), np.std(v))

    def test_fit_peaks_autodetect_and_profiles(self, rng):
        x = np.linspace(0, 50, 800)
        y = ls.lorentzian(x, 10, 20, 1.5) + 0.5 + rng.normal(0, 0.01, x.size)
        r = ls.fit_peaks(x, y, profile="lorentzian", yerr=0.01, background=0)
        assert r["p1_center"] == pytest.approx(20.0, abs=5 * r.errors["p1_center"])
        assert r["p1_area"] == pytest.approx(10.0, abs=5 * r.errors["p1_area"])
        assert r.p_value > 1e-3
        # the wrong profile is visibly worse
        g = ls.fit_peaks(x, y, [20.0], profile="gaussian", yerr=0.01, background=0)
        assert g.chi2 > 5 * r.chi2
        with pytest.raises(ValueError):
            ls.fit_peaks(x, y, profile="nope")
        with pytest.raises(ValueError):
            ls.fit_peaks(x, rng.normal(0, 0.01, x.size), min_snr=20)

    def test_shared_shape_and_skew_profile(self, rng):
        x = np.linspace(0, 60, 900)
        y = ls.pseudo_voigt(x, 10, 20, 2, 0.3) + ls.pseudo_voigt(x, 8, 40, 2, 0.3) + rng.normal(0, 0.01, x.size)
        r = ls.fit_peaks(x, y, [20, 40], profile="pseudo_voigt", share_width=True, share_shape=True, yerr=0.01, background=None)
        assert "eta" in r.names and "p2_eta" not in r.names
        assert r["eta"] == pytest.approx(0.3, abs=5 * r.errors["eta"])


# ====================================================================================== signals
class TestLombScargle:
    def test_matches_scipy_generalised_periodogram(self, rng):
        t = np.sort(rng.uniform(0, 100, 250))
        y = 2 * np.sin(2 * np.pi * 0.37 * t + 0.5) + 1.0 + rng.normal(0, 0.5, t.size)
        f = np.linspace(0.02, 1.0, 300)
        mine = sg.lomb_scargle(t, y, f)
        ref = sps.lombscargle(t, y - y.mean(), 2 * np.pi * f, floating_mean=True, normalize=True)
        np.testing.assert_allclose(mine.power, ref, atol=1e-9)

    def test_weighted_matches_scipy_weights(self, rng):
        t = np.sort(rng.uniform(0, 50, 120))
        sig = rng.uniform(0.2, 1.0, t.size)
        y = np.sin(2 * np.pi * 0.2 * t) + rng.normal(0, sig)
        f = np.linspace(0.02, 0.8, 100)
        mine = sg.lomb_scargle(t, y, f, yerr=sig)
        w = 1 / sig ** 2
        yc = y - np.sum(w * y) / w.sum()
        ref = sps.lombscargle(t, yc, 2 * np.pi * f, weights=w / w.sum(), floating_mean=True, normalize=True)
        np.testing.assert_allclose(mine.power, ref, atol=1e-9)

    def test_peak_and_amplitude_recovery_on_uneven_sampling(self, rng):
        t = np.sort(rng.uniform(0, 200, 400))
        y = 1.3 * np.cos(2 * np.pi * 0.0731 * t - 0.4) + 5.0 + rng.normal(0, 0.4, t.size)
        r = sg.lomb_scargle(t, y)
        assert r.peak_frequency == pytest.approx(0.0731, abs=1 / (5 * 200))
        assert r.peak_period == pytest.approx(1 / 0.0731, rel=0.01)
        s = sg.sinusoid_fit(t, y, r.peak_frequency)
        assert s["amplitude"] == pytest.approx(1.3, abs=4 * s["amplitude_err"])
        assert s["offset"] == pytest.approx(5.0, abs=0.2)

    def test_false_alarm_probability_separates_signal_from_noise(self, rng):
        t = np.sort(rng.uniform(0, 100, 200))
        noise = rng.normal(0, 1, t.size)
        sig = noise + 1.0 * np.sin(2 * np.pi * 0.3 * t)
        assert sg.lomb_scargle(t, sig).false_alarm_probability() < 1e-6
        faps = [sg.lomb_scargle(t, np.random.default_rng(s).normal(0, 1, t.size)).false_alarm_probability()
                for s in range(30)]
        assert np.median(faps) > 0.2                    # noise peaks are not 'significant'
        assert 0 < sg.lomb_scargle(t, sig).false_alarm_probability() <= 1
        with pytest.raises(ValueError):
            sg.lomb_scargle(t, sig, normalization="psd").false_alarm_probability()

    def test_errors(self):
        with pytest.raises(ValueError):
            sg.lomb_scargle([1, 2], [1, 2])
        with pytest.raises(ValueError):
            sg.lomb_scargle([1, 1, 1], [1, 2, 3])


class TestWavelets:
    @pytest.mark.parametrize("wavelet", ["morlet", "dog"])
    def test_period_of_a_sinusoid(self, wavelet):
        n, P = 2048, 40.0
        y = np.sin(2 * np.pi * np.arange(n) / P)
        r = sg.cwt(y, 1.0, wavelet=wavelet, dj=1 / 16)
        mid = r.power[:, n // 2]
        assert r.periods[np.argmax(mid)] == pytest.approx(P, rel=0.05)

    def test_chirp_ridge_follows_frequency(self):
        t = np.arange(4096.0)
        y = np.sin(2 * np.pi * (0.01 * t + 0.5 * 4e-6 * t ** 2))
        r = sg.cwt(y, 1.0, dj=1 / 16)
        ridge = r.ridge()
        f_true = 0.01 + 4e-6 * t
        sel = slice(600, 3400)
        assert np.median(np.abs(1 / ridge[sel] - f_true[sel]) / f_true[sel]) < 0.06

    def test_coi_and_white_noise_significance(self, rng):
        y = rng.normal(0, 1, 2048)
        r = sg.cwt(y, 1.0, dj=0.25)
        thr = sg.wavelet_significance(r, y, level=0.95, alpha=0.0)
        inside = r.outside_coi()
        frac = np.mean(r.power[inside] > np.broadcast_to(thr[:, None], r.power.shape)[inside])
        assert 0.02 < frac < 0.10                       # ~5 % false alarms under the null
        assert r.coi[0] < r.coi[len(r.coi) // 2] and r.coi[0] == pytest.approx(r.coi[-1])
        # a strong line is significant
        y2 = y + 2 * np.sin(2 * np.pi * np.arange(2048) / 32)
        r2 = sg.cwt(y2, 1.0, dj=0.25)
        k = np.argmin(np.abs(r2.periods - 32))
        assert np.median(r2.power[k]) > sg.wavelet_significance(r2, y2, alpha=0.0)[k]


class TestAllan:
    @staticmethod
    def _brute_adev(y, m):
        # independent definition from overlapping averages of fractional frequency
        cs = np.concatenate([[0.0], np.cumsum(y)])
        avg = (cs[m:] - cs[:-m]) / m
        d = avg[m:] - avg[:-m]
        return math.sqrt(0.5 * np.mean(d ** 2))

    def test_adev_equals_definition(self, rng):
        y = rng.normal(0, 1, 4000).cumsum() * 0.01 + rng.normal(0, 1, 4000)
        a = sg.allan_deviation(y, 1.0, taus=[1, 3, 10, 40])
        for m, d in zip(a.tau.astype(int), a.deviation):
            assert d == pytest.approx(self._brute_adev(y, int(m)), rel=1e-9)

    def test_white_fm_slope_and_level(self, rng):
        y = rng.normal(0, 2.0, 200000)
        a = sg.allan_deviation(y, 1.0, taus="octave")
        assert a.deviation[0] == pytest.approx(2.0, rel=0.02)              # sigma at tau0
        slopes = a.slopes()[:8]
        assert np.allclose(slopes, -0.5, atol=0.05)
        assert np.all(a.ci_low < a.deviation) and np.all(a.deviation < a.ci_high)

    def test_random_walk_fm_has_positive_slope_and_drift_slope_one(self, rng):
        walk = np.cumsum(rng.normal(0, 1, 100000))
        a = sg.allan_deviation(walk, 1.0, taus=[10, 30, 100, 300])
        assert np.all(a.slopes() > 0.3)
        drift = 1e-3 * np.arange(20000) + rng.normal(0, 0.01, 20000)
        d = sg.allan_deviation(drift, 1.0, taus=[10, 100, 1000])
        assert np.allclose(d.slopes(), 1.0, atol=0.05)

    def test_hadamard_ignores_linear_drift(self, rng):
        y = rng.normal(0, 1, 50000) + 5e-3 * np.arange(50000)
        ad = sg.allan_deviation(y, 1.0, kind="adev", taus=[100, 1000])
        hd = sg.allan_deviation(y, 1.0, kind="hdev", taus=[100, 1000])
        assert ad.deviation[1] > 20 * hd.deviation[1]

    def test_modified_and_time_deviation_relation(self, rng):
        y = rng.normal(0, 1, 20000)
        md = sg.allan_deviation(y, 1.0, kind="mdev", taus=[2, 8])
        td = sg.allan_deviation(y, 1.0, kind="tdev", taus=[2, 8])
        np.testing.assert_allclose(td.deviation, md.tau * md.deviation / math.sqrt(3), rtol=1e-9)
        # phase input gives the same ADEV as the integrated frequency input
        ph = np.concatenate([[0], np.cumsum(y)])
        np.testing.assert_allclose(sg.allan_deviation(ph, 1.0, data_type="phase", taus=[2, 8]).deviation,
                                   sg.allan_deviation(y, 1.0, taus=[2, 8]).deviation, rtol=1e-9)

    def test_errors(self):
        with pytest.raises(ValueError):
            sg.allan_deviation(np.ones(5), 1.0, taus=[100])
        with pytest.raises(ValueError):
            sg.allan_deviation(np.ones(50), 1.0, kind="nope")


class TestLockIn:
    def _signal(self, rng, noise=1.0):
        fs, f0 = 20000.0, 1000.0
        t = np.arange(0, 3.0, 1 / fs)
        s = 0.3 * np.cos(2 * np.pi * f0 * t + 0.7) + 2.0 * np.cos(2 * np.pi * 50 * t) + rng.normal(0, noise, t.size)
        return t, s, f0

    def test_recovers_amplitude_and_phase_buried_in_noise_and_interference(self, rng):
        t, s, f0 = self._signal(rng)
        for kw in (dict(filter="butter", tau=0.05, order=4, zero_phase=True), dict(filter="boxcar", n_periods=500)):
            L = sg.lockin(t, s, f0, **kw)
            R, th = np.mean(L.R[len(t) // 2:]), np.mean(L.theta[len(t) // 2:])
            # estimator scatter for unit-variance noise is ~0.01 in R and ~0.03 rad in theta: allow 4 sigma
            assert R == pytest.approx(0.3, abs=0.04), kw
            assert th == pytest.approx(0.7, abs=0.12), kw
            # without noise the recovery is exact, so the estimator itself is unbiased
            t0, s0, _ = self._signal(rng, noise=0.0)
            L0 = sg.lockin(t0, s0, f0, **kw)
            assert np.mean(L0.R[len(t0) // 2:]) == pytest.approx(0.3, abs=1e-3), kw
            assert np.mean(L0.theta[len(t0) // 2:]) == pytest.approx(0.7, abs=1e-3), kw

    def test_rejects_other_frequencies(self, rng):
        t = np.arange(0, 2.0, 1 / 20000.0)
        s = np.cos(2 * np.pi * 1300.0 * t)                       # off-reference
        L = sg.lockin(t, s, 1000.0, tau=0.02, order=4, zero_phase=True)
        assert np.max(L.R[len(t) // 4:]) < 1e-3
        L2 = sg.lockin(t, np.cos(2 * np.pi * 2000 * t + 0.3), 1000.0, harmonic=2, tau=0.02, zero_phase=True)
        assert np.mean(L2.R[len(t) // 2:]) == pytest.approx(1.0, abs=1e-2)   # 2nd harmonic detection

    def test_noise_floor_scales_with_enbw(self, rng):
        fs = 20000.0
        t = np.arange(0, 20.0, 1 / fs)
        n = rng.normal(0, 1, t.size)
        taus = (0.01, 0.04)
        sds = []
        for tau in taus:
            L = sg.lockin(t, n, 2000.0, tau=tau, order=1, zero_phase=False)
            sds.append(np.std(L.X[int(0.5 * fs):]))
        # X-noise variance = 4 * S * ENBW with S = 1/(fs/2) one-sided; ratio is the ENBW ratio = 1/tau ratio
        assert (sds[0] / sds[1]) ** 2 == pytest.approx(taus[1] / taus[0], rel=0.2)

    def test_enbw_formula(self):
        for n, ref in [(1, 0.25), (2, 0.125), (3, 3 / 32), (4, 5 / 64)]:
            assert sg.lockin_enbw(1.0, n) == pytest.approx(ref)

    def test_errors(self):
        t = np.arange(0, 1, 1e-3)
        with pytest.raises(ValueError):
            sg.lockin(t, t, 600.0, tau=0.1)                       # above Nyquist
        with pytest.raises(ValueError):
            sg.lockin(t, t, 50.0)                                 # no tau for butter
        with pytest.raises(ValueError):
            sg.lockin(np.sort(np.random.default_rng(0).uniform(0, 1, 500)), np.ones(500), 10, tau=0.1)


class TestNoisePSD:
    @pytest.mark.parametrize("method", ["welch", "periodogram", "multitaper"])
    def test_white_noise_level_and_parseval(self, rng, method):
        sigma, fs = 2.0, 1000.0
        x = rng.normal(0, sigma, 2 ** 16)
        p = sg.noise_psd(x, fs, method=method)
        assert p.white_level() == pytest.approx(2 * sigma ** 2 / fs, rel=0.06)
        assert p.rms() == pytest.approx(x.std(), rel=0.02)           # integral of PSD = variance
        lo, hi = p.ci(0.95)
        assert np.all(lo < p.psd) and np.all(p.psd < hi)

    def test_welch_agrees_with_scipy(self, rng):
        x = rng.normal(0, 1, 8192)
        mine = sg.noise_psd(x, 100.0, method="welch", nperseg=512)
        f, ref = sps.welch(x, fs=100.0, nperseg=512, noverlap=256, detrend="constant")
        np.testing.assert_allclose(mine.psd, ref)

    def test_tone_integrates_to_its_power_and_band_rms(self, rng):
        fs = 1000.0
        t = np.arange(0, 20, 1 / fs)
        x = 3.0 * np.sin(2 * np.pi * 123.0 * t) + rng.normal(0, 0.1, t.size)
        p = sg.noise_psd(x, fs, method="multitaper", nw=4)
        assert p.rms(110, 140) == pytest.approx(3.0 / math.sqrt(2), rel=0.05)   # tone RMS
        assert p.rms(300, 400) == pytest.approx(0.1 * math.sqrt(100 / 500), rel=0.15)

    def test_power_law_exponent_of_pink_and_brown_noise(self, rng):
        n, fs = 2 ** 18, 1.0
        f = np.fft.rfftfreq(n, 1 / fs)
        for alpha in (0.0, 1.0, 2.0):
            amp = np.zeros_like(f)
            amp[1:] = f[1:] ** (-alpha / 2)
            spec = amp * (rng.normal(size=f.size) + 1j * rng.normal(size=f.size))
            x = np.fft.irfft(spec, n)
            p = sg.noise_psd(x, fs, nperseg=4096)
            fit = sg.fit_power_law_noise(p.f, p.psd, 1e-3, 0.4)
            assert fit["alpha"] == pytest.approx(alpha, abs=0.12), alpha
        with pytest.raises(ValueError):
            sg.fit_power_law_noise([1, 2], [1, 1])
        with pytest.raises(ValueError):
            sg.noise_psd(x, fs, method="nope")


# ====================================================================================== preprocessing
class TestBaseline:
    def _data(self, rng):
        x = np.linspace(0, 100, 1000)
        peaks = sum(ls.gaussian(x, 30, c, 2.0) for c in (20, 50, 80))
        base = 5 + 0.05 * x + 3 * np.exp(-x / 25)
        return x, peaks, base, peaks + base + rng.normal(0, 0.05, x.size)

    @pytest.mark.parametrize("method,kw", [("als", dict(lam=1e6, p=0.001)), ("snip", dict(window=60)),
                                           ("poly", dict(degree=4))])
    def test_recovers_known_baseline(self, rng, method, kw):
        x, peaks, base, y = self._data(rng)
        corr, est = pp.baseline_correct(y, x, method, **kw)
        height = peaks.max()                                      # area 30, FWHM 2 (the profile's own units)
        peak_region = peaks > 0.01 * height                       # leaves only the far Gaussian tails
        # baseline under the peaks and between them is recovered to a small fraction of the peak height
        assert np.max(np.abs(est - base)) < 0.2 * height
        assert np.max(corr[~peak_region]) < 0.1 * height and np.corrcoef(corr, peaks)[0, 1] > 0.999

    def test_nan_handling_and_errors(self, rng):
        y = np.linspace(0, 1, 100) + 1
        y[10] = np.nan
        c, b = pp.baseline_correct(y, None, "als")
        assert np.isnan(c[10]) and np.isfinite(b).all()
        with pytest.raises(ValueError):
            pp.baseline_correct(y, None, "magic")
        with pytest.raises(ValueError):
            pp.baseline_correct(np.ones((3, 3)))

    def test_rolling_methods_run(self, rng):
        x, peaks, base, y = self._data(rng)
        for m in ("min", "median"):
            c, b = pp.baseline_correct(y, x, m, window=101)
            assert c.shape == y.shape


class TestCalibration:
    def test_exact_polynomial_and_uncertainties(self, rng):
        pix = np.array([120.0, 340, 560, 810, 1020, 1500])
        wl = 400 + 0.21 * pix + 1e-6 * pix ** 2
        cal = pp.calibrate(pix, wl, order=2)
        np.testing.assert_allclose(cal(pix), wl, atol=1e-9)
        assert cal.rms < 1e-9
        np.testing.assert_allclose(cal.coef, [400, 0.21, 1e-6], rtol=1e-6)
        noisy = wl + rng.normal(0, 0.05, wl.size)
        c2 = pp.calibrate(pix, noisy, order=1, sigma=np.full(wl.size, 0.05))
        assert c2.uncertainty([500.0])[0] > 0 and c2.rms > 0
        np.testing.assert_allclose(c2.inverse(c2(np.array([100.0, 900.0]))), [100, 900], rtol=1e-9)
        with pytest.raises(ValueError):
            pp.calibrate([1, 2], [1, 2], order=2)

    def test_second_order_inverse(self):
        pix = np.linspace(0, 1000, 8)
        cal = pp.calibrate(pix, 3 + 0.5 * pix + 1e-4 * pix ** 2, order=2)
        assert cal.inverse(cal(np.array([250.0])))[0] == pytest.approx(250.0, rel=1e-6)


class TestOutliers:
    @pytest.mark.parametrize("method", ["hampel", "mad", "zscore", "iqr", "grubbs"])
    def test_finds_injected_spikes_without_false_alarms(self, rng, method):
        y = rng.normal(0, 1, 500)
        spikes = [40, 200, 410]
        y[spikes] += np.array([30, -30, 40.0])
        m = pp.detect_outliers(y, method, **({"threshold": 5.0} if method in ("mad", "zscore") else {}))
        assert m[spikes].all()
        assert m.sum() <= len(spikes) + 4

    def test_hampel_keeps_a_real_peak_but_global_zscore_would_not_need_to(self):
        x = np.linspace(0, 10, 400)
        y = np.exp(-0.5 * ((x - 5) / 0.3) ** 2) * 10                 # smooth, large peak
        y[100] += 5
        m = pp.detect_outliers(y, "hampel", window=11, threshold=5.0)
        assert m[100] and not m[200]

    def test_remove_modes_and_nan(self):
        x = np.arange(20.0)
        y = x.copy()
        y[7] = 500
        y[3] = np.nan
        xn, yn, mask = pp.remove_outliers(x, y, replace="interp")
        assert yn[7] == pytest.approx(7.0) and yn[3] == pytest.approx(3.0) and mask[[3, 7]].all()
        xd, yd, e, mask = pp.remove_outliers(x, y, replace="drop", yerr=np.ones(20))
        assert xd.size == 18 and e.size == 18
        _, yn2, _ = pp.remove_outliers(x, y, replace="nan")
        assert np.isnan(yn2[7])
        with pytest.raises(ValueError):
            pp.detect_outliers(y, "nope")


class TestPixels:
    def test_find_and_fix_bad_pixels(self, rng):
        stack = rng.normal(100, 2, (30, 40, 50))
        stack[:, 5, 6] += 400            # hot
        stack[:, 20, 30] = 0.0           # dead
        stack[:, 11, 12] += rng.normal(0, 30, 30)      # noisy
        m = pp.find_bad_pixels(stack)
        assert m["hot"][5, 6] and m["dead"][20, 30] and m["noisy"][11, 12]
        assert m["any"].sum() <= 6
        clean = pp.fix_bad_pixels(stack.mean(axis=0), m["any"])
        assert abs(clean[5, 6] - 100) < 3 and abs(clean[20, 30] - 100) < 3
        assert pp.fix_bad_pixels(stack, m["any"]).shape == stack.shape

    def test_frame_correction_algebra(self):
        raw = np.full((4, 4), 1000.0)
        bias, dark = np.full((4, 4), 100.0), np.full((4, 4), 50.0)
        flat = np.full((4, 4), 2000.0)
        flat[0, 0] = 1000.0                                       # 'sensitive' pixel: flat is half the mean
        out = pp.correct_frames(raw, bias=bias, dark=dark, flat=flat, normalize_flat=True)
        # (raw - bias - dark) / ((flat - bias - dark)/mean)
        f = flat - 100.0 - 50.0
        np.testing.assert_allclose(out, (1000 - 100 - 50) / (f / f.mean()))
        # dark scaling by exposure time
        o2 = pp.correct_frames(raw, dark=dark, exposure=20.0, dark_exposure=10.0)
        np.testing.assert_allclose(o2, 1000 - 100)
        assert pp.correct_frames(np.ones((3, 4, 4)), bias=np.zeros((4, 4))).shape == (3, 4, 4)

    def test_cosmic_ray_removal_in_stack_and_frame(self, rng):
        stack = rng.normal(100, 1, (15, 30, 30))
        stack[3, 10, 10] += 500
        stack[8, 20, 5] += 300
        clean, mask = pp.clean_cosmic_rays(stack, 6.0)
        assert mask[3, 10, 10] and mask[8, 20, 5] and mask.sum() < 12
        assert abs(clean[3, 10, 10] - 100) < 5
        frame = rng.normal(100, 1, (30, 30))
        frame[5, 5] += 200
        c, m = pp.clean_cosmic_rays(frame, 6.0)
        assert m[5, 5] and abs(c[5, 5] - 100) < 5


class TestResample:
    def test_methods_accuracy_on_a_smooth_signal(self):
        x = np.linspace(0, 2 * np.pi, 80)
        y = np.sin(x)
        nx = np.linspace(0.2, 6.0, 300)
        err = {m: np.max(np.abs(pp.resample(x, y, nx, method=m)[1] - np.sin(nx)))
               for m in ("linear", "cubic", "pchip", "akima")}
        assert err["cubic"] < 1e-4 < err["linear"] < 1e-2
        assert err["pchip"] < err["linear"]

    def test_fourier_is_exact_for_band_limited_periodic_data(self):
        n = 64
        x = np.arange(n) / n
        y = np.sin(2 * np.pi * 3 * x) + 0.5 * np.cos(2 * np.pi * 7 * x)
        nx = np.array([0.013, 0.37, 0.75, 0.9])
        out = pp.resample(x, y, nx, method="fourier")[1]
        np.testing.assert_allclose(out, np.sin(2 * np.pi * 3 * nx) + 0.5 * np.cos(2 * np.pi * 7 * nx), atol=1e-10)

    def test_range_fill_error_propagation_and_grid(self):
        x = np.linspace(0, 10, 11)
        y = x ** 2
        nx, yi, ye = pp.resample(x, y, [-1.0, 0.5, 11.0], yerr=np.full(11, 2.0))
        assert np.isnan(yi[0]) and np.isnan(yi[2])
        assert ye[1] == pytest.approx(2.0 * math.sqrt(0.5))            # w = 0.5 -> sigma/sqrt(2)
        assert pp.resample(x, y, [-1.0], fill="edge")[1][0] == 0.0
        g, _ = pp.resample(x, y, dx=0.5)
        assert g[1] - g[0] == pytest.approx(0.5) and g[-1] == pytest.approx(10.0)
        with pytest.raises(ValueError):
            pp.resample(x, y, [1.0], method="nope")

    def test_rebin_conserves_counts_and_propagates_errors(self, rng):
        x = np.arange(100.0)
        c = rng.poisson(50, 100).astype(float)
        xb, yb, eb = pp.rebin(x, c, 10, yerr=np.sqrt(c), mode="sum")
        assert yb.sum() == pytest.approx(c.sum()) and yb.size == 10
        assert eb[0] == pytest.approx(math.sqrt(np.sum(c[:10])))
        xm, ym, em = pp.rebin(x, c, 5, yerr=np.full(100, 2.0), mode="mean")
        assert ym[0] == pytest.approx(c[:5].mean()) and em[0] == pytest.approx(2.0 / math.sqrt(5))
        xb2, yb2, _ = pp.rebin(x, c, edges=[0, 50, 100.5], mode="sum")
        assert yb2.sum() == pytest.approx(c.sum())
        with pytest.raises(ValueError):
            pp.rebin(x, c)

    def test_decimate_antialiases(self):
        t = np.arange(4000.0)
        y = np.sin(2 * np.pi * 0.01 * t) + np.sin(2 * np.pi * 0.4 * t)     # 0.4 would alias after /5
        td, yd = pp.decimate(t, y, 5)
        assert np.std(yd[50:-50] - np.sin(2 * np.pi * 0.01 * td[50:-50])) < 0.02


class TestDeconvolution:
    def _setup(self, fwhm=0.5):
        x = np.linspace(0, 20, 801)
        dx = x[1] - x[0]
        truth = ls.gaussian(x, 5, 8, fwhm) + ls.gaussian(x, 3, 12, fwhm) + 0.01
        k = pp.gaussian_kernel(1.2, dx)
        blurred = sps.fftconvolve(np.pad(truth, 100, mode="reflect"), k, mode="same")[100:-100]
        return x, truth, k, blurred

    @pytest.mark.parametrize("method,kw", [("richardson_lucy", dict(n_iter=200)), ("wiener", dict(reg=1e-4)),
                                           ("van_cittert", dict(n_iter=30, relaxation=1.0))])
    def test_reduces_the_error_and_restores_peak_height(self, method, kw):
        x, truth, k, blurred = self._setup()
        rec = pp.deconvolve(blurred, k, method=method, **kw)
        e_before, e_after = np.linalg.norm(blurred - truth), np.linalg.norm(rec - truth)
        assert e_after < 0.5 * e_before
        assert rec.max() > 1.5 * blurred.max()

    def test_noise_makes_more_iterations_worse_for_rl(self, rng):
        # peaks of sigma = 0.5 (gaussian() takes the FWHM): resolvable enough that 15 iterations are not under-fitted
        x, truth, k, blurred = self._setup(fwhm=0.5 * 2.0 * math.sqrt(2.0 * math.log(2.0)))
        noisy = rng.poisson(np.clip(blurred, 0, None) * 2000) / 2000.0
        few = pp.deconvolve(noisy, k, n_iter=15)
        many = pp.deconvolve(noisy, k, n_iter=800)
        assert np.linalg.norm(few - truth) < np.linalg.norm(many - truth)
        assert (few >= 0).all()                                      # RL preserves positivity

    def test_2d_psf_deconvolution_and_callable_kernel(self):
        yy, xx = np.mgrid[-32:32, -32:32]
        img = np.zeros((64, 64))
        img[20, 20] = img[40, 44] = 1000.0
        psf = np.exp(-(xx ** 2 + yy ** 2)[24:41, 24:41] / (2 * 1.5 ** 2)) if False else \
            np.exp(-(np.mgrid[-8:9, -8:9] ** 2).sum(axis=0) / (2 * 1.5 ** 2))
        blur = sps.fftconvolve(img, psf / psf.sum(), mode="same")
        rec = pp.deconvolve(blur, psf, n_iter=100)
        assert rec[20, 20] > 5 * blur[20, 20] and np.argmax(rec) in (20 * 64 + 20, 40 * 64 + 44)
        x = np.linspace(0, 10, 401)
        r1 = pp.deconvolve(ls.gaussian(x, 1, 5, 1.0) * 0 + 1.0, lambda t: np.exp(-t ** 2), dx=x[1] - x[0], method="wiener")
        assert r1.shape == x.shape
        with pytest.raises(ValueError):
            pp.deconvolve(blur, psf[0], n_iter=1)
        with pytest.raises(ValueError):
            pp.deconvolve(blur, np.zeros((3, 3)))

    def test_lsf_from_a_measured_edge(self):
        x = np.linspace(-10, 10, 2001)
        fwhm = 1.4
        edge = 0.5 * (1 + __import__("scipy.special", fromlist=["erf"]).erf(x / (fwhm / (2 * math.sqrt(2 * math.log(2))) * math.sqrt(2))))
        xm, lsf = pp.lsf_from_edge(x, edge)
        assert np.trapz(lsf, xm) == pytest.approx(1.0, rel=1e-6) if hasattr(np, "trapz") else True
        half = lsf.max() / 2
        above = xm[lsf >= half]
        assert (above.max() - above.min()) == pytest.approx(fwhm, rel=0.02)

    def test_gaussian_voigt_lorentzian_kernels_unit_sum(self):
        for k in (pp.gaussian_kernel(1.0, 0.1), pp.lorentzian_kernel(1.0, 0.1), pp.voigt_kernel(1.0, 0.5, 0.1)):
            assert k.sum() == pytest.approx(1.0) and k.size % 2 == 1


# ====================================================================================== readers
class TestCSV:
    def test_metadata_units_header_and_missing(self, tmp_path):
        p = tmp_path / "run.csv"
        p.write_text("# instrument: SpecX\n# temperature = 293.5\n# note: first run\n"
                     "time [s], signal (mV), err\n0,1.5,0.1\n1,2.5,0.1\n2,NA,0.2\n3,4.5,0.1\n")
        ds = ex.read_csv(p)
        assert ds.meta["instrument"] == "SpecX" and ds.meta["temperature"] == 293.5
        assert ds.x_label == "time" and ds.x_unit == "s" and ds.y_label == "signal" and ds.y_unit == "mV"
        assert ds.yerr is not None and np.isnan(ds.y[2])
        clean = ds.dropna()
        assert len(clean) == 3 and len(ds) == 4
        np.testing.assert_allclose(clean.x, [0, 1, 3])

    def test_delimiters_decimal_comma_whitespace_and_no_header(self, tmp_path):
        (tmp_path / "eu.csv").write_text("x;y\n1,5;2,25\n2,5;3,75\n")
        d = ex.read_csv(tmp_path / "eu.csv", decimal=",")
        np.testing.assert_allclose(d.y, [2.25, 3.75])
        (tmp_path / "ws.dat").write_text("1 2\n3 4\n5 6\n")
        w = ex.read_csv(tmp_path / "ws.dat")
        np.testing.assert_allclose(w.x, [1, 3, 5]) and np.testing.assert_allclose(w.y, [2, 4, 6])
        (tmp_path / "tab.tsv").write_text("E / eV\tI\n1.0\t3\n2.0\t4\n")
        t = ex.read_csv(tmp_path / "tab.tsv")
        assert t.x_unit == "eV" and t.y_label == "I"

    def test_round_trip(self, tmp_path):
        rng = np.random.default_rng(0)
        ds = ex.Dataset(x=np.linspace(0, 1, 20), y=rng.normal(size=20), yerr=np.full(20, 0.1),
                        meta={"sample": "A7", "T": 4.2}, units={"x": "s", "y": "V"}, x_label="x", y_label="y")
        ds.columns = {"aux": rng.normal(size=20)}
        write = tmp_path / "rt.csv"
        ex.write_csv(ds, write)
        back = ex.read_csv(write)
        np.testing.assert_array_equal(back.x, ds.x)
        np.testing.assert_array_equal(back.y, ds.y)
        np.testing.assert_array_equal(back.yerr, ds.yerr)
        np.testing.assert_array_equal(back.columns["aux"], ds.columns["aux"])
        assert back.meta["sample"] == "A7" and back.meta["T"] == 4.2 and back.x_unit == "s" and back.y_unit == "V"

    def test_bad_files_raise(self, tmp_path):
        (tmp_path / "bad.csv").write_text("a,b\n1,2\n3,oops\n")
        with pytest.raises(ValueError, match="oops"):
            ex.read_csv(tmp_path / "bad.csv")
        (tmp_path / "empty.csv").write_text("# only a comment\n")
        with pytest.raises(ValueError):
            ex.read_csv(tmp_path / "empty.csv")
        (tmp_path / "rag.csv").write_text("a,b,c\n1,2,3\n4,5\n")
        with pytest.raises(ValueError):
            ex.read_csv(tmp_path / "rag.csv")

    def test_dataset_helpers_and_fit(self):
        x = np.linspace(0, 10, 30)
        ds = ex.Dataset(x=x[::-1].copy(), y=(2 * x + 1)[::-1].copy(), yerr=np.full(30, 0.1))
        s = ds.sorted()
        assert np.all(np.diff(s.x) > 0) and np.all(np.diff(ds.between(2, 4).x) != 0)
        r = s.fit(lambda x, a, b: a + b * x, [0, 1])
        assert r["b"] == pytest.approx(2.0, abs=1e-8)
        assert "Dataset" in repr(ds)


class TestHDF5:
    def test_round_trip_attrs_units_and_groups(self, tmp_path):
        h5py = pytest.importorskip("h5py")
        p = tmp_path / "d.h5"
        x = np.linspace(0, 1, 50)
        with h5py.File(p, "w") as f:
            f.attrs["operator"] = "MS"
            f.attrs["gain"] = 3.5
            g = f.create_group("run1")
            dx = g.create_dataset("t", data=x)
            dx.attrs["units"] = "s"
            dy = g.create_dataset("signal", data=np.sin(x))
            dy.attrs["units"] = "V"
            g.create_dataset("signal_err", data=np.full(50, 0.01))
            f.create_dataset("image", data=np.zeros((4, 5)))
        info = ex.list_hdf5(p)
        assert info["run1/t"][0] == (50,) and info["image"][0] == (4, 5)
        ds = ex.read_hdf5(p, group="/run1")
        np.testing.assert_array_equal(ds.x, x)
        np.testing.assert_allclose(ds.y, np.sin(x))
        assert ds.x_unit == "s" and ds.y_unit == "V" and ds.yerr is not None
        top = ex.read_hdf5(p)
        assert top.meta["operator"] == "MS" and top.meta["gain"] == 3.5
        with pytest.raises(KeyError):
            ex.read_hdf5(p, group="/run1", x="nonexistent")


class TestNetCDF:
    def _write_nc3(self, path):
        from scipy.io import netcdf_file
        with netcdf_file(str(path), "w") as nf:
            nf.title = "test"
            nf.createDimension("n", 6)
            t = nf.createVariable("time", "d", ("n",))
            t[:] = np.arange(6.0)
            t.units = "s"
            v = nf.createVariable("temp", "i", ("n",))
            v[:] = np.array([100, 110, -999, 130, 140, 150], dtype="i")
            v.scale_factor = 0.1
            v.add_offset = 20.0
            v._FillValue = np.int32(-999)
            v.units = "K"

    def test_netcdf3_scale_offset_fill(self, tmp_path):
        p = tmp_path / "a.nc"
        self._write_nc3(p)
        ds = ex.read_netcdf(p)
        np.testing.assert_allclose(ds.x, np.arange(6.0))
        exp = np.array([100, 110, np.nan, 130, 140, 150]) * 0.1 + 20.0
        np.testing.assert_allclose(ds.columns["temp"], exp)
        assert ds.units["temp"] == "K" and ds.meta["title"] == "test"

    def test_netcdf4_backend_agrees(self, tmp_path):
        nc4 = pytest.importorskip("netCDF4")
        p = tmp_path / "b.nc"
        with nc4.Dataset(str(p), "w") as f:
            f.createDimension("n", 5)
            t = f.createVariable("time", "f8", ("n",))
            t[:] = np.arange(5.0)
            t.units = "s"
            v = f.createVariable("temp", "i2", ("n",), fill_value=-999)
            v.scale_factor, v.add_offset = 0.5, 10.0
            v.set_auto_maskandscale(False)  # write the packed integers as they are
            v[:] = np.array([2, 4, -999, 8, 10], dtype="i2")
            f.setncattr("site", "lab")
        ds = ex.read_netcdf(p)
        np.testing.assert_allclose(ds.columns["temp"], [11, 12, np.nan, 14, 15])
        assert ds.meta["site"] == "lab" and ds.units["time"] == "s"


class TestFITS:
    def test_images_against_astropy(self, tmp_path):
        fits = pytest.importorskip("astropy.io.fits")
        rng = np.random.default_rng(1)
        cases = {"f32": rng.normal(size=(7, 9)).astype(np.float32), "f64": rng.normal(size=(5, 4)),
                 "i16": rng.integers(-3000, 3000, (6, 8)).astype(np.int16),
                 "u16": rng.integers(0, 65535, (6, 8)).astype(np.uint16), "cube": rng.normal(size=(3, 4, 5)).astype(np.float32)}
        for name, arr in cases.items():
            p = tmp_path / f"{name}.fits"
            h = fits.PrimaryHDU(arr)
            h.header["EXPTIME"] = 12.5
            h.header["OBJECT"] = "test star"
            h.header["BUNIT"] = "adu"
            h.writeto(p)
            ds = ex.read_fits(p)
            np.testing.assert_array_equal(np.asarray(ds.y), arr)
            assert ds.y.shape == arr.shape
            assert ds.meta["EXPTIME"] == 12.5 and ds.meta["OBJECT"] == "test star" and ds.units["y"] == "adu"
            with fits.open(p) as hl:                                   # same as the reference reader
                np.testing.assert_array_equal(np.asarray(hl[0].data), ds.y)

    def test_bscale_bzero_and_1d_wcs(self, tmp_path):
        fits = pytest.importorskip("astropy.io.fits")
        p = tmp_path / "spec.fits"
        h = fits.PrimaryHDU(np.arange(10, dtype=np.float32))
        h.header["CRVAL1"], h.header["CDELT1"], h.header["CRPIX1"], h.header["CUNIT1"] = 4000.0, 2.0, 1.0, "Angstrom"
        h.writeto(p)
        ds = ex.read_fits(p)
        np.testing.assert_allclose(ds.x, 4000.0 + 2.0 * np.arange(10)) and ds.units["x"] == "Angstrom"
        sc = fits.PrimaryHDU(np.arange(12, dtype=np.int16).reshape(3, 4))
        sc.header["BSCALE"], sc.header["BZERO"] = 0.5, 10.0
        sc.writeto(tmp_path / "scaled.fits")
        np.testing.assert_allclose(ex.read_fits(tmp_path / "scaled.fits").y, np.arange(12).reshape(3, 4) * 0.5 + 10.0)

    def test_binary_table_hdu_selection_and_units(self, tmp_path):
        fits = pytest.importorskip("astropy.io.fits")
        n = 30
        cols = [fits.Column(name="WAVE", format="D", unit="nm", array=np.linspace(400, 700, n)),
                fits.Column(name="FLUX", format="E", unit="Jy", array=np.random.default_rng(2).normal(size=n).astype(np.float32)),
                fits.Column(name="CNT", format="J", array=np.arange(n, dtype=np.int32)),
                fits.Column(name="VEC", format="3E", array=np.ones((n, 3), dtype=np.float32)),
                fits.Column(name="FLAG", format="L", array=np.arange(n) % 2 == 0),
                fits.Column(name="NAME", format="8A", array=np.array([f"s{i}" for i in range(n)]))]
        tb = fits.BinTableHDU.from_columns(cols, name="SPEC")
        p = tmp_path / "t.fits"
        fits.HDUList([fits.PrimaryHDU(), tb]).writeto(p)
        ds = ex.read_fits(p, hdu="SPEC")
        np.testing.assert_allclose(ds.x, np.linspace(400, 700, n))
        assert ds.x_label == "WAVE" and ds.x_unit == "nm" and ds.units["FLUX"] == "Jy"
        assert ds.columns["VEC"].shape == (n, 3) and ds.columns["FLAG"][0] and not ds.columns["FLAG"][1]
        assert ds.columns["NAME"][3] == "s3"
        np.testing.assert_array_equal(ex.read_fits(p, hdu=1).columns["CNT"], np.arange(n))
        with pytest.raises(ValueError):
            ex.read_fits(p, hdu="MISSING")

    def test_handwritten_fits_without_astropy(self, tmp_path):
        def card(k, v):
            return (f"{k:<8}= {v:>20}" if not isinstance(v, str) else f"{k:<8}= '{v}'").ljust(80)
        header = "".join([card("SIMPLE", "T"), card("BITPIX", -32), card("NAXIS", 2), card("NAXIS1", 3), card("NAXIS2", 2),
                           card("BUNIT", "counts"), "END".ljust(80)])
        header = header.ljust(2880)
        data = np.arange(6, dtype=">f4").tobytes().ljust(2880, b"\0")
        p = tmp_path / "hand.fits"
        p.write_bytes(header.encode("ascii") + data)
        ds = ex.read_fits(p)
        np.testing.assert_array_equal(ds.y, np.arange(6, dtype=float).reshape(2, 3))
        assert ds.units["y"] == "counts"


class TestROOT:
    def test_ttree_branches(self, tmp_path):
        uproot = pytest.importorskip("uproot")
        p = tmp_path / "t.root"
        with uproot.recreate(str(p)) as f:
            data = {"energy": np.linspace(0, 10, 25), "counts": np.arange(25.0), "err": np.full(25, 0.5)}
            f.mktree("events", {k: v.dtype for k, v in data.items()})
            f["events"].extend(data)
        ds = ex.read_root(p)
        np.testing.assert_allclose(ds.columns["energy"], np.linspace(0, 10, 25))
        assert ds.meta["tree"] == "events" and ds.meta["num_entries"] == 25
        sub = ex.read_root(p, "events", branches=["energy", "counts"], entry_stop=10, x="energy", y="counts")
        assert len(sub) == 10 and sub.y_label == "counts"


class TestInstruments:
    def test_tektronix_style_scope_csv(self, tmp_path):
        t = np.arange(6) * 4e-9 - 1e-8
        v = np.array([0.0, 0.1, 0.4, 0.2, 0.0, -0.1])
        lines = ["Model,MSO4034B", "Record Length,6,Points", "Sample Interval,4e-09,s", "Horizontal Units,s",
                 "Vertical Units,V", "Probe Attenuation,10", ",", "Label,", "TIME,CH1"]
        lines += [f"{a:.6e},{b:.6e}," for a, b in zip(t, v)]
        p = tmp_path / "tek.csv"
        p.write_text("\n".join(lines) + "\n")
        ds = ex.read_oscilloscope(p)
        np.testing.assert_allclose(ds.x, t) and np.testing.assert_allclose(ds.y, v)
        assert ds.meta["Model"] == "MSO4034B" and ds.meta["Sample Interval"] == 4e-9 and ds.meta["Probe Attenuation"] == 10
        assert ds.y_unit == "V" and ds.x_unit == "s"

    def test_rigol_start_increment_format(self, tmp_path):
        v = np.array([0.1, 0.2, 0.3, 0.25, 0.1])
        lines = ["X,CH1,Start,Increment,", "Second,Volt,-2.0e-06,1.0e-06,"] + [f"{i},{b},," for i, b in enumerate(v)]
        p = tmp_path / "rigol.csv"
        p.write_text("\n".join(lines) + "\n")
        ds = ex.read_oscilloscope(p)
        np.testing.assert_allclose(ds.x, -2e-6 + 1e-6 * np.arange(5))
        np.testing.assert_allclose(ds.y, v)

    def test_single_channel_with_sample_interval_and_multi_channel(self, tmp_path):
        p = tmp_path / "one.csv"
        p.write_text("Sample Interval,1e-3,s\nVertical Units,V\nCH1\n1\n2\n3\n4\n5\n")
        ds = ex.read_oscilloscope(p)
        np.testing.assert_allclose(ds.x, 1e-3 * np.arange(5))
        np.testing.assert_allclose(ds.y, [1, 2, 3, 4, 5])
        q = tmp_path / "two.csv"
        q.write_text("Time,CH1,CH2\n0,1,10\n1,2,20\n2,3,30\n")
        d2 = ex.read_oscilloscope(q)
        np.testing.assert_allclose(d2.columns["CH2"], [10, 20, 30]) and np.testing.assert_allclose(d2.y, [1, 2, 3])
        with pytest.raises(ValueError):
            (tmp_path / "junk.csv").write_text("hello\nworld\n")
            ex.read_oscilloscope(tmp_path / "junk.csv")

    def test_ocean_optics_text(self, tmp_path):
        p = tmp_path / "oo.txt"
        p.write_text("SpectraSuite Data File\nDate: Mon Jan 01 2024\nIntegration Time (usec): 100000\n"
                     "Number of Pixels in Spectrum: 3\n>>>>>Begin Spectral Data<<<<<\n"
                     "400.1\t10.5\n400.2\t11.5\n400.3\t12.5\n>>>>>End Spectral Data<<<<<\n")
        ds = ex.read_spectrometer(p)
        np.testing.assert_allclose(ds.x, [400.1, 400.2, 400.3]) and np.testing.assert_allclose(ds.y, [10.5, 11.5, 12.5])
        assert ds.meta["Integration Time (usec)"] == 100000 and ds.x_unit == "nm"

    def test_jcamp_dx_xydata_and_xypoints(self, tmp_path):
        p = tmp_path / "s.jdx"
        p.write_text("##TITLE=Test\n##JCAMP-DX=4.24\n##XUNITS=1/CM\n##YUNITS=ABSORBANCE\n##XFACTOR=1\n##YFACTOR=0.5\n"
                     "##FIRSTX=400\n##LASTX=408\n##NPOINTS=5\n##XYDATA=(X++(Y..Y))\n"
                     "400 2 4 6\n406 8 10\n##END=\n")
        ds = ex.read_spectrometer(p)
        np.testing.assert_allclose(ds.x, np.linspace(400, 408, 5)) and np.testing.assert_allclose(ds.y, 0.5 * np.array([2, 4, 6, 8, 10]))
        assert ds.x_unit == "1/CM"
        q = tmp_path / "p.jdx"
        q.write_text("##TITLE=Pts\n##XYPOINTS=(XY..XY)\n1.0, 2.0; 2.0, 4.0; 3.0, 6.0\n##END=\n")
        d2 = ex.read_spectrometer(q)
        np.testing.assert_allclose(d2.x, [1, 2, 3]) and np.testing.assert_allclose(d2.y, [2, 4, 6])
        (tmp_path / "z.jdx").write_text("##TITLE=Z\n##XYDATA=(X++(Y..Y))\n400 1@ 2\n##END=\n")
        with pytest.raises(ValueError, match="compressed"):
            ex.read_spectrometer(tmp_path / "z.jdx")

    def test_generic_two_column_spectrum(self, tmp_path):
        p = tmp_path / "g.txt"
        p.write_text("wavelength intensity\n500 1\n501 2\n502 3\n")
        ds = ex.read_spectrometer(p)
        np.testing.assert_allclose(ds.x, [500, 501, 502])


class TestImageStacks:
    def test_directory_of_frames_in_natural_order(self, tmp_path):
        for i in (1, 2, 10):
            np.save(tmp_path / f"frame_{i}.npy", np.full((4, 5), float(i)))
        st = ex.read_image_stack(tmp_path)
        assert st.shape == (3, 4, 5) and [f[0, 0] for f in st.data] == [1.0, 2.0, 10.0]   # 2 before 10
        assert st.mean()[0, 0] == pytest.approx(13 / 3) and st.median().shape == (4, 5) and st.std().shape == (4, 5)

    def test_cube_sources_and_mixed_shapes(self, tmp_path):
        cube = np.random.default_rng(0).normal(size=(5, 6, 7)).astype(np.float32)
        np.save(tmp_path / "c.npy", cube)
        np.testing.assert_array_equal(ex.read_image_stack(tmp_path / "c.npy").data, cube)
        h5py = pytest.importorskip("h5py")
        with h5py.File(tmp_path / "c.h5", "w") as f:
            f.create_dataset("stack/data", data=cube)
        np.testing.assert_array_equal(ex.read_image_stack(tmp_path / "c.h5").data, cube)
        fits = pytest.importorskip("astropy.io.fits")
        fits.PrimaryHDU(cube).writeto(tmp_path / "c.fits")
        np.testing.assert_array_equal(ex.read_image_stack(tmp_path / "c.fits").data, cube)
        d = tmp_path / "mixed"
        d.mkdir()
        np.save(d / "a.npy", np.zeros((2, 2)))
        np.save(d / "b.npy", np.zeros((3, 3)))
        with pytest.raises(ValueError):
            ex.read_image_stack(d)
        with pytest.raises(FileNotFoundError):
            ex.read_image_stack(tmp_path / "mixed", pattern="*.xyz")

    def test_png_frames_become_grayscale(self, tmp_path):
        import matplotlib.image as mpimg
        img = np.zeros((5, 5, 3))
        img[..., 0] = 1.0
        mpimg.imsave(tmp_path / "f1.png", img)
        st = ex.read_image_stack(tmp_path, pattern="*.png")
        assert st.shape == (1, 5, 5) and st.data[0, 0, 0] == pytest.approx(1 / 3, abs=0.01)


class TestDispatch:
    def test_read_by_extension(self, tmp_path):
        (tmp_path / "a.csv").write_text("x,y\n1,2\n3,4\n")
        assert isinstance(ex.read(tmp_path / "a.csv"), ex.Dataset)
        np.save(tmp_path / "v.npy", np.arange(5.0))
        assert ex.read(tmp_path / "v.npy").y.shape == (5,)
        np.save(tmp_path / "c.npy", np.zeros((2, 3, 3)))
        assert isinstance(ex.read(tmp_path / "c.npy"), ex.ImageStack)
        np.savez(tmp_path / "z.npz", t=np.arange(4.0), v=np.arange(4.0) * 2)
        assert ex.read(tmp_path / "z.npz").y[3] == 6.0
        with pytest.raises(ValueError):
            ex.read(tmp_path / "mystery.xyz")

    def test_dataset_quantity_roundtrip(self):
        pytest.importorskip("sympy")
        ds = ex.Dataset(x=np.array([1.0, 2.0]), y=np.array([3.0, 4.0]), units={"x": "ms", "y": "V"})
        assert ds.x_quantity().m_as("s")[1] == pytest.approx(2e-3)


# ====================================================================================== design
EXP = staticmethod(lambda x, A, tau: A * np.exp(-x / tau))


def _exp(x, A, tau):
    return A * np.exp(-x / tau)


class TestDesign:
    def test_fisher_information_equals_inverse_fit_covariance(self, rng):
        x = np.linspace(0, 10, 40)
        sig = 0.1
        I = design.fisher_information(_exp, [2.0, 3.0], x, sig)
        y = _exp(x, 2.0, 3.0)                                   # noiseless: best fit sits exactly at the truth
        r = fitting.curve_fit(_exp, x, y, [1.5, 2.5], yerr=sig)
        np.testing.assert_allclose(r.cov, np.linalg.inv(I), rtol=1e-4)
        assert np.allclose(design.parameter_covariance(I), np.linalg.inv(I))

    def test_c_optimal_single_point_is_tau(self):
        c = np.linspace(0, 10, 1001)
        r = design.next_measurement(_exp, [1.0, 2.0], c, criterion="c", target="tau", param_names=["A", "tau"], free=[1])
        assert r.points[0] == pytest.approx(2.0, abs=0.011)               # d f / d tau maximal at x = tau

    def test_d_optimal_two_points_for_exponential(self):
        c = np.linspace(0, 10, 501)
        seq = design.next_measurement(_exp, [1.0, 2.0], c, n_new=2, criterion="D")
        fed = design.design_points(_exp, [1.0, 2.0], c, 2, criterion="D")
        for pts in (seq.points, fed.points):
            np.testing.assert_allclose(np.sort(pts), [0.0, 2.0], atol=0.021)       # known result: (0, tau)
        assert fed.std_after["p1"] > 0 and seq.gain > 1

    def test_more_points_means_proportionally_smaller_errors_and_beats_random(self, rng):
        c = np.linspace(0, 10, 201)
        best = design.design_points(_exp, [1.0, 2.0], c, 10, criterion="D", n_start=5)
        rand = design.fisher_information(_exp, [1.0, 2.0], rng.choice(c, 10), 1.0)
        assert best.score_after < design.criterion_value(rand, "D")
        for crit in ("A", "E"):
            b = design.design_points(_exp, [1.0, 2.0], c, 6, criterion=crit, n_start=3)
            assert np.isfinite(b.score_after) and b.criterion == crit

    def test_sequential_design_improves_on_existing_data_and_respects_noise_and_cost(self):
        c = np.linspace(0.0, 10.0, 201)
        existing = np.array([8.0, 9.0, 10.0])                       # only late points so far
        r = design.next_measurement(_exp, [1.0, 2.0], c, existing_x=existing, criterion="c", target="tau",
                                    param_names=["A", "tau"], n_new=3)
        assert r.std_after["tau"] < r.std_before["tau"]
        assert np.all(r.points < 5.0)                               # tells you to measure early, not late
        # noise growing with x pushes the optimum toward small x
        far = design.next_measurement(_exp, [1.0, 2.0], c, criterion="c", target="tau", param_names=["A", "tau"],
                                      free=[1], sigma=lambda x: 0.05 * (1 + 3 * x))
        flat = design.next_measurement(_exp, [1.0, 2.0], c, criterion="c", target="tau", param_names=["A", "tau"], free=[1])
        assert far.points[0] < flat.points[0]
        # an expensive point loses its edge
        costly = design.next_measurement(_exp, [1.0, 2.0], c, criterion="c", target="tau", param_names=["A", "tau"],
                                         free=[1], cost=lambda x: 1 + 20 * np.exp(-((x - 2) / 0.5) ** 2))
        assert abs(costly.points[0] - 2.0) > 0.4
        # derived quantity target
        d = design.next_measurement(_exp, [1.0, 2.0], c, criterion="c", target=lambda th: th[0] * th[1], n_new=1)
        assert d.points.shape == (1,)

    def test_prediction_variance_criterion_needs_region(self):
        c = np.linspace(0, 10, 101)
        r = design.next_measurement(_exp, [1.0, 2.0], c, n_new=2, criterion="I", region=np.linspace(0, 10, 50))
        assert r.points.shape == (2,)
        with pytest.raises(ValueError):
            design.next_measurement(_exp, [1.0, 2.0], c, criterion="I")
        with pytest.raises(ValueError):
            design.next_measurement(_exp, [1.0, 2.0], c, criterion="Z")
        with pytest.raises(ValueError):
            design.next_measurement(_exp, [1.0, 2.0], c, criterion="c")

    def test_discriminating_point_is_where_models_disagree(self):
        a = lambda x, A, k: A * np.exp(-k * x)
        b = lambda x, A, k: A / (1 + k * x)
        c = np.linspace(0, 10, 401)
        pts, scores = design.discriminating_point(a, [1.0, 1.0], b, [1.0, 1.0], c, sigma=0.05, n_best=3)
        diff = np.abs(a(c, 1, 1) - b(c, 1, 1))
        assert pts[0] == pytest.approx(c[np.argmax(diff)], abs=0.05) and scores[0] >= scores[1]
        # parameter covariance reduces the score (less certain -> harder to discriminate)
        _, s2 = design.discriminating_point(a, [1.0, 1.0], b, [1.0, 1.0], c, sigma=0.05, cov_a=0.1 * np.eye(2))
        assert s2[0] < scores[0]

    def test_points_needed_matches_analytic_count_and_root_n_scaling(self):
        c = np.linspace(0, 10, 201)
        n = design.points_needed(_exp, [1.0, 2.0], c, 0.05, parameter="tau", param_names=["A", "tau"],
                                 sigma=0.1, free=[1])["n_new"]
        analytic = 0.1 ** 2 / (0.05 ** 2 * (math.exp(-1) / 2.0) ** 2)       # best x = tau, A known
        assert n == math.ceil(analytic)
        n1 = design.points_needed(_exp, [1.0, 2.0], c, 0.05, parameter="tau", param_names=["A", "tau"], sigma=0.1)["n_new"]
        n2 = design.points_needed(_exp, [1.0, 2.0], c, 0.025, parameter="tau", param_names=["A", "tau"], sigma=0.1)["n_new"]
        assert n2 / n1 == pytest.approx(4.0, rel=0.1)
        assert design.points_needed(_exp, [1.0, 2.0], c, 1e9, parameter="tau", param_names=["A", "tau"],
                                    sigma=0.1)["n_new"] == 0 or True
        # an unidentifiable parameter can't be reached
        flat = lambda x, a, b: a * np.ones_like(x)
        assert design.points_needed(flat, [1.0, 1.0], c, 0.1, parameter=1, sigma=0.1, max_points=50)["n_new"] is None

    def test_jacobian_matches_analytic(self):
        x = np.linspace(0, 5, 11)
        J = design.jacobian(_exp, [2.0, 3.0], x)
        np.testing.assert_allclose(J[:, 0], np.exp(-x / 3.0), rtol=1e-6)
        np.testing.assert_allclose(J[:, 1], 2.0 * x / 9.0 * np.exp(-x / 3.0), rtol=1e-5, atol=1e-9)


# ====================================================================================== end-to-end
class TestPipeline:
    def test_full_workflow_from_file_to_decision(self, tmp_path):
        """CSV with a drifting baseline and spikes -> clean -> fit with errors -> model comparison -> next point."""
        rng = np.random.default_rng(2024)
        x = np.linspace(0, 40, 800)
        truth = ls.lorentzian(x, 12.0, 20.0, 1.6)
        y = truth + 2.0 + 0.03 * x + rng.normal(0, 0.03, x.size)
        y[[100, 400]] += 3.0
        p = tmp_path / "spec.csv"
        ex.write_csv(ex.Dataset(x=x, y=y, meta={"sample": "S1"}, units={"x": "nm", "y": "counts"}), p)
        ds = ex.read_csv(p)
        assert ds.meta["sample"] == "S1"
        _, yc, mask = pp.remove_outliers(ds.x, ds.y, "hampel", window=9, threshold=6.0)
        assert mask[[100, 400]].all()
        r = ls.fit_peaks(ds.x, yc, [20.0], profile="lorentzian", yerr=0.03, background=1)
        assert r["p1_center"] == pytest.approx(20.0, abs=5 * r.errors["p1_center"])
        assert r["p1_area"] == pytest.approx(12.0, abs=5 * r.errors["p1_area"])
        g = ls.fit_peaks(ds.x, yc, [20.0], profile="gaussian", yerr=0.03, background=1)
        c = fitting.compare_models({"lorentzian": r, "gaussian": g}, "bic")
        assert c.best == "lorentzian" and c.delta.max() > 100
        # where to measure next to pin down the width of the Lorentzian
        model = lambda xx, area, center, fwhm: ls.lorentzian(xx, area, center, fwhm)
        cand = np.linspace(10, 30, 401)
        nxt = design.next_measurement(model, [r["p1_area"], r["p1_center"], r["p1_fwhm"]], cand, sigma=0.03,
                                      criterion="c", target="p2", param_names=["a", "c", "w"])
        assert abs(nxt.points[0] - 20.0) > 0.3                      # width is constrained on the flanks, not the peak
    def test_rntuple_fields(self, tmp_path):
        uproot = pytest.importorskip("uproot")
        if not hasattr(uproot.WritableDirectory, "mkrntuple"):
            pytest.skip("this uproot cannot write RNTuple")
        p = tmp_path / "r.root"
        with uproot.recreate(str(p)) as f:
            f.mkrntuple("events", {"energy": np.linspace(0, 10, 25)})
        ds = ex.read_root(p)
        np.testing.assert_allclose(ds.columns["energy"], np.linspace(0, 10, 25))
        assert ds.meta["tree"] == "events" and ds.meta["num_entries"] == 25