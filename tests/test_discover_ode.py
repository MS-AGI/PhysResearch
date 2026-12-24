"""Tests for physresearch.core.discovery_ode (NumPy / SciPy only; no ML backend).

Every case compares against a known analytic or reference-integrated system.
"""
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from physresearch.core.discover_ode import DiscoveredODE, discover_ode


def _lorenz_data(n=5001, T=10.0):
    def f(_, s, a=10.0, b=28.0, c=8.0 / 3.0):
        x, y, z = s
        return [a * (y - x), x * (b - z) - y, x * y - c * z]

    t = np.linspace(0, T, n)
    s = solve_ivp(f, (0, T), [-8.0, 7.0, 27.0], t_eval=t, rtol=1e-11, atol=1e-12, method="DOP853").y
    return t, s


def _coef(result, field, label):
    return result.coefficients()[field][label]


# ------------------------------------------------------------ first order
def test_exponential_decay_recovers_one_term():
    t = np.linspace(0, 5, 500)
    r = discover_ode(np.exp(-0.7 * t), t, max_power=2)
    assert isinstance(r, DiscoveredODE)
    assert r.coefficients() == {"x": pytest.approx({"x": -0.7}, rel=1e-3)}
    assert r.n_terms == 1 and r.cv_error < 1e-3
    assert r.equation().startswith("x_t = -0.7")


def test_logistic_growth_has_linear_and_quadratic_terms():
    t = np.linspace(0, 12, 1200)
    k, K = 0.8, 2.0
    x = K / (1 + (K / 0.1 - 1) * np.exp(-k * t))           # x' = k x (1 - x / K)
    r = discover_ode(x, t, max_power=3)
    c = r.coefficients()["x"]
    assert set(c) == {"x", "x^2"}
    assert c["x"] == pytest.approx(k, rel=2e-3)
    assert c["x^2"] == pytest.approx(-k / K, rel=2e-3)


def test_lorenz_system_is_recovered():
    t, s = _lorenz_data()
    r = discover_ode({"x": s[0], "y": s[1], "z": s[2]}, t, max_power=2)
    assert r.n_terms == 7
    assert _coef(r, "x", "x") == pytest.approx(-10.0, rel=1e-2)
    assert _coef(r, "x", "y") == pytest.approx(10.0, rel=1e-2)
    assert _coef(r, "y", "x") == pytest.approx(28.0, rel=1e-2)
    assert _coef(r, "y", "y") == pytest.approx(-1.0, rel=2e-2)
    assert _coef(r, "y", "x z") == pytest.approx(-1.0, rel=2e-2)
    assert _coef(r, "z", "z") == pytest.approx(-8.0 / 3.0, rel=1e-2)
    assert _coef(r, "z", "x y") == pytest.approx(1.0, rel=2e-2)
    assert r.cv_error < 1e-3


def test_input_forms_agree():
    t, s = _lorenz_data(n=2001, T=4.0)
    kw = dict(max_power=2, n_bootstrap=10)
    a = discover_ode({"x": s[0], "y": s[1], "z": s[2]}, t, **kw).coefficients()
    b = discover_ode([s[0], s[1], s[2]], t, fields=["x", "y", "z"], **kw).coefficients()
    c = discover_ode(s.T, t, fields=["x", "y", "z"], **kw).coefficients()
    assert a == b == c


def test_finite_difference_method_works_on_clean_data():
    t = np.linspace(0, 5, 2000)
    r = discover_ode(np.exp(-0.7 * t), t, max_power=2, derivative_method="fd")
    assert _coef(r, "x", "x") == pytest.approx(-0.7, rel=1e-3)


# ----------------------------------------------------------- second order
def test_damped_oscillator_needs_time_order_two():
    t = np.linspace(0, 20, 2001)
    s = solve_ivp(lambda _, y: [y[1], -2.0 * y[0] - 0.3 * y[1]], (0, 20), [1.0, 0.0],
                  t_eval=t, rtol=1e-11, atol=1e-12).y
    r = discover_ode(s[0], t, time_order=2, max_power=2)
    assert r.variables == ["x", "x_t"]
    assert _coef(r, "x", "x") == pytest.approx(-2.0, rel=1e-3)
    assert _coef(r, "x", "x_t") == pytest.approx(-0.3, rel=1e-3)
    assert r.equations[0].time_order == 2 and r.equation().startswith("x_tt =")


def test_duffing_cubic_term_is_found():
    t = np.linspace(0, 15, 3001)
    s = solve_ivp(lambda _, y: [y[1], -y[0] - 0.5 * y[0] ** 3 - 0.1 * y[1]], (0, 15), [1.0, 0.0],
                  t_eval=t, rtol=1e-11, atol=1e-12).y
    r = discover_ode(s[0], t, time_order=2, max_power=3)
    assert _coef(r, "x", "x^3") == pytest.approx(-0.5, rel=1e-2)
    assert _coef(r, "x", "x") == pytest.approx(-1.0, rel=1e-2)


# ---------------------------------------------------------------- noise
def test_one_percent_noise_still_finds_the_right_structure():
    rng = np.random.default_rng(3)
    t = np.linspace(0, 5, 2000)
    clean = 3.0 * np.exp(-0.7 * t)
    noisy = clean + 0.01 * rng.standard_normal(t.size)
    r = discover_ode(noisy, t, max_power=2, seed=1)
    assert set(r.coefficients()["x"]) == {"x"}
    assert _coef(r, "x", "x") == pytest.approx(-0.7, rel=0.1)
    assert r.noise_level[0] == pytest.approx(0.01, rel=0.35)


# ------------------------------------------------------ rollout / output
def test_simulate_reproduces_the_data():
    t = np.linspace(0, 5, 500)
    r = discover_ode(2.0 * np.exp(-0.7 * t), t, max_power=2)
    traj = r.simulate([2.0], t)
    np.testing.assert_allclose(traj[:, 0], 2.0 * np.exp(-0.7 * t), rtol=2e-3)


def test_simulate_second_order_uses_fields_then_velocities():
    t = np.linspace(0, 20, 2001)
    s = solve_ivp(lambda _, y: [y[1], -2.0 * y[0] - 0.3 * y[1]], (0, 20), [1.0, 0.0],
                  t_eval=t, rtol=1e-11, atol=1e-12).y
    r = discover_ode(s[0], t, time_order=2, max_power=2)
    traj = r.simulate([1.0, 0.0], t)
    assert traj.shape == (t.size, 2)
    np.testing.assert_allclose(traj[:, 0], s[0], atol=2e-3)


def test_rhs_shape_and_latex():
    t = np.linspace(0, 5, 500)
    r = discover_ode(np.exp(-0.7 * t), t, max_power=2)
    assert r.rhs([2.0]).shape == (1,)
    assert r.rhs(np.ones((4, 1))).shape == (4, 1)
    assert r.rhs([2.0])[0] == pytest.approx(-1.4, rel=1e-3)
    assert r.to_latex().startswith("x_{t} = -0.7")
    assert "x_t" in r.summary() and "cv.error" in r.summary()


# ------------------------------------------------------------ validation
def test_input_validation():
    t = np.linspace(0, 5, 200)
    x = np.exp(-t)
    with pytest.raises(ValueError, match="strictly increasing"):
        discover_ode(x, t[::-1])
    with pytest.raises(ValueError, match="strictly increasing"):
        discover_ode(x, np.r_[t[:-1], t[-2]])
    with pytest.raises(ValueError, match="at least 20"):
        discover_ode(x[:10], t[:10])
    with pytest.raises(ValueError, match="non-finite"):
        discover_ode(np.r_[x[:-1], np.nan], t)
    with pytest.raises(ValueError, match="samples"):
        discover_ode(x[:-1], t)
    with pytest.raises(ValueError, match="time_order"):
        discover_ode(x, t, time_order=3)
    with pytest.raises(ValueError, match="max_power"):
        discover_ode(x, t, max_power=0)
    with pytest.raises(ValueError, match="derivative_method"):
        discover_ode(x, t, derivative_method="spectral")
    with pytest.raises(ValueError, match="shape"):
        discover_ode(np.ones((3, 3, 3)), t)
    r = discover_ode(x, t, max_power=2)
    with pytest.raises(ValueError, match="state needs"):
        r.rhs([1.0, 2.0])
    with pytest.raises(ValueError, match="initial needs"):
        r.simulate([1.0, 2.0], t)


def test_constant_series_is_rejected_as_static():
    t = np.linspace(0, 5, 200)
    with pytest.raises(ValueError, match="static"):
        discover_ode(np.full_like(t, 2.0), t)