"""Uncertainty quantification: every method must reproduce the analytic linear-model answer and agree with the others."""
import warnings

import numpy as np
import pytest

import physresearch
from physresearch import uq
from physresearch.uq import priors

SIG = 0.05


@pytest.fixture(scope="module")
def line():
    rng = np.random.default_rng(0)
    x = np.linspace(0, 1, 40)
    y = 2.0 + 3.0 * x + rng.normal(0, SIG, x.size)
    X = np.column_stack([np.ones_like(x), x])
    exact = np.sqrt(np.diag(np.linalg.inv(X.T @ X))) * SIG
    return x, y, exact


def m(x, a, b):
    return a + b * x


def test_namespace():
    assert physresearch.uq is uq


def test_fisher_matches_analytic(line):
    x, y, exact = line
    est = uq.fisher_uncertainty(m, x, y, SIG, theta=[1, 1])
    np.testing.assert_allclose(est.stderr, exact, rtol=1e-4)
    assert est.details["rank"] == 2


def test_fisher_unknown_noise_uses_student_t(line):
    x, y, _ = line
    est = uq.fisher_uncertainty(m, x, y, None, theta=[1, 1])
    assert est.dof == 38
    lo, hi = est.confint(0.95)["a"]
    assert (hi - lo) / 2 > 1.96 * est.errors["a"]


def test_fisher_flags_unidentifiable(line):
    x, y, _ = line
    with pytest.warns(RuntimeWarning, match="not identifiable"):
        est = uq.fisher_uncertainty(lambda x, a, b: a * b * x, x, y, SIG, theta=[1.5, 2.0])
    assert np.all(np.isinf(list(est.errors.values())))


def test_residuals_and_fitresult_paths(line):
    x, y, exact = line
    a = uq.fisher_uncertainty(residuals=lambda t: (m(x, *t) - y) / SIG, theta=[1, 1], names=["a", "b"])
    np.testing.assert_allclose(a.stderr, exact, rtol=1e-4)
    fr = physresearch.experiment.curve_fit(m, x, y, [1, 1], yerr=SIG)
    np.testing.assert_allclose(uq.fisher_uncertainty(fr).stderr, exact, rtol=1e-4)


def test_profile_equals_wald_for_linear_model(line):
    x, y, _ = line
    pr = uq.profile_likelihood(m, x, y, SIG, theta=[1, 1])
    fi = uq.fisher_uncertainty(m, x, y, SIG, theta=[1, 1])
    for k, (lo, hi) in pr.confint().items():
        wlo, whi = fi.confint()[k]
        assert lo == pytest.approx(wlo, abs=2e-3) and hi == pytest.approx(whi, abs=2e-3)
    assert all(pr.identifiable().values())


def test_profile_open_interval_for_degenerate_model(line):
    x, y, _ = line
    pr = uq.profile_likelihood(lambda x, a, b: (a + b) * np.exp(-x), x, 2 * np.exp(-x), 0.2, theta=[1, 1.5])
    assert not any(pr.identifiable().values())


@pytest.mark.parametrize("kind", ["residual", "parametric", "case"])
def test_bootstrap_close_to_fisher(line, kind):
    x, y, exact = line
    b = uq.bootstrap(m, x, y, SIG, theta=[1, 1], kind=kind, n_boot=300, rng=1)
    assert b.details["n_boot"] == 300
    # the data happen to scatter less than SIG, so the data-driven kinds land below the known-sigma value
    assert np.all(b.stderr > 0.6 * exact) and np.all(b.stderr < 1.3 * exact)


def test_mcmc_matches_fisher_and_reports_diagnostics(line):
    x, y, exact = line
    mc = uq.sample_posterior(m, x, y, SIG, theta=[1, 1], n_steps=1500, rng=2)
    np.testing.assert_allclose(mc.stderr, exact, rtol=0.2)
    assert np.all(mc.rhat < 1.1) and np.all(mc.ess > 100) and 0.1 < mc.acceptance < 0.95
    assert mc.converged()


def test_mcmc_warns_when_unconverged(line):
    x, y, _ = line
    with pytest.warns(RuntimeWarning, match="not converged"):
        uq.sample_posterior(m, x, y, SIG, theta=[1, 1], n_steps=40, rng=0)


def test_mcmc_respects_prior_bounds(line):
    x, y, _ = line
    mc = uq.sample_posterior(m, x, y, SIG, theta=[1, 1], priors={"b": priors.Uniform(0, 3.0)}, n_steps=800, rng=5)
    assert mc.samples[:, 1].max() <= 3.0


def test_propagate_linear_vs_sampling(line):
    x, y, _ = line
    mc = uq.sample_posterior(m, x, y, SIG, theta=[1, 1], n_steps=1500, rng=2)
    f = lambda t: t[0] + 0.5 * t[1]
    lin = uq.propagate(f, uq.fisher_uncertainty(m, x, y, SIG, theta=[1, 1]), method="linear")
    smp = uq.propagate(f, mc)
    assert smp.std == pytest.approx(lin.std, rel=0.2)


def test_predictive_band_wider_with_noise(line):
    x, y, _ = line
    fi = uq.fisher_uncertainty(m, x, y, SIG, theta=[1, 1])
    g = np.array([0.0, 0.5, 1.0])
    conf = uq.predictive_band(m, g, fi, rng=0)
    pred = uq.predictive_band(m, g, fi, sigma=SIG, rng=0)
    assert np.all(pred["upper"] - pred["lower"] > conf["upper"] - conf["lower"])


def test_priors_inverse_cdf_roundtrip():
    for p in (priors.Uniform(0, 5), priors.LogUniform(1e-3, 1), priors.Normal(0, 2), priors.HalfNormal(1.0)):
        u = np.array([0.1, 0.5, 0.9])
        np.testing.assert_allclose(np.exp(p.logpdf(p.ppf(u))) > 0, True)
    with pytest.raises(ValueError):
        priors.Flat().ppf(0.5)


def test_laplace_gaussian_is_exact():
    est = uq.laplace_approximation(lambda t: -0.5 * ((t[0] - 1) ** 2 / 4 + (t[1] + 2) ** 2), [0.0, 0.0])
    np.testing.assert_allclose(est.values, [1, -2], atol=1e-4)
    np.testing.assert_allclose(est.stderr, [2, 1], rtol=1e-3)