"""
tests/test_discovery.py

Data -> PDE discovery (physresearch.core.discovery).

Every dataset below is an *exact analytic solution* of a known PDE, sampled on a
grid and (optionally) corrupted with Gaussian noise, so the recovered equation can
be compared with ground truth:

  heat      u_t = 0.1 u_xx
  burgers   u_t = -u u_x + 0.1 u_xx          (Cole-Hopf, several modes -- a single
                                              mode is a one-parameter family that
                                              several different PDEs fit exactly)
  kdv       u_t = -6 u u_x - u_xxx           (two-soliton collision, for the same
                                              identifiability reason)
  wave      u_tt = 2.25 u_xx
  coupled   u_t = 0.8 v_x ,  v_t = 0.8 u_x
  kpz-like  u_t = 0.3 u_xx + 0.3 u_x^2       (non-conservative; strong form only)

The numerical-engine tests need only numpy/scipy.  The residual tests build the
discovered equation on the torch backend and check it vanishes on the exact
solution (float64 autodiff).

Run with: pytest tests/test_discovery.py -v
"""
import json
import warnings

import numpy as np
import pytest

from physresearch.core.discovery import (
    DiscoveredPDE,
    _expand_conservative,
    discover_pde,
    estimate_noise,
    smooth_derivative,
)

# ---------------------------------------------------------------------------
# Datasets (exact solutions)
# ---------------------------------------------------------------------------


def _noisy(u, rel, seed=1):
    rng = np.random.default_rng(seed)
    return u + rel * np.std(u) * rng.standard_normal(u.shape)


_HEAT_MODES = [(1.0, 1, 0.3), (0.7, 2, 1.1), (0.5, 3, 2.0)]


def heat_exact(P):
    X, T = P[..., 0], P[..., 1]
    return sum(a * np.exp(-0.1 * k * k * T) * np.sin(k * X + ph) for a, k, ph in _HEAT_MODES)


def heat_data(nx=128, nt=100, T=2.0):
    x = np.linspace(0, 2 * np.pi, nx, endpoint=False)
    t = np.linspace(0, T, nt)
    X, Tt = np.meshgrid(x, t, indexing="ij")
    return heat_exact(np.stack([X, Tt], -1)), [x, t]


_BURG_MODES = [(0.30, 1, 0.0), (0.22, 2, 1.0), (0.15, 3, 2.2), (0.10, 4, 0.5)]


def burgers_exact(P, nu=0.1):
    X, T = P[..., 0], P[..., 1]
    phi = 1 + sum(A * np.exp(-nu * k * k * T) * np.cos(k * X + p) for A, k, p in _BURG_MODES)
    phx = -sum(A * k * np.exp(-nu * k * k * T) * np.sin(k * X + p) for A, k, p in _BURG_MODES)
    return -2 * nu * phx / phi


def burgers_data(nx=256, nt=200, T=5.0):
    x = np.linspace(0, 2 * np.pi, nx, endpoint=False)
    t = np.linspace(0, T, nt)
    X, Tt = np.meshgrid(x, t, indexing="ij")
    return burgers_exact(np.stack([X, Tt], -1)), [x, t]


def kdv_exact(P):
    X, T = P[..., 0], P[..., 1]
    k1, k2, x1, x2 = 1.0, 1.6, -8.0, -14.0
    e1 = np.exp(k1 * (X - k1 ** 2 * T - x1))
    e2 = np.exp(k2 * (X - k2 ** 2 * T - x2))
    A = ((k1 - k2) / (k1 + k2)) ** 2
    f = 1 + e1 + e2 + A * e1 * e2
    fx = k1 * e1 + k2 * e2 + A * (k1 + k2) * e1 * e2
    fxx = k1 ** 2 * e1 + k2 ** 2 * e2 + A * (k1 + k2) ** 2 * e1 * e2
    return 2 * (f * fxx - fx ** 2) / f ** 2


def kdv_data(nx=300, nt=240, T=8.0):
    x = np.linspace(-20, 20, nx)
    t = np.linspace(0, T, nt)
    X, Tt = np.meshgrid(x, t, indexing="ij")
    return kdv_exact(np.stack([X, Tt], -1)), [x, t]


def wave_exact(P, c=1.5):
    X, T = P[..., 0], P[..., 1]
    return np.sin(X - c * T) + 0.5 * np.sin(2 * X + 2 * c * T) + 0.3 * np.cos(3 * X - 3 * c * T)


def wave_data(nx=128, nt=120, T=3.0):
    x = np.linspace(0, 2 * np.pi, nx, endpoint=False)
    t = np.linspace(0, T, nt)
    X, Tt = np.meshgrid(x, t, indexing="ij")
    return wave_exact(np.stack([X, Tt], -1)), [x, t]


_F = [(1, 1, 0.1), (0.6, 2, 1.2), (0.4, 3, 2.5)]
_G = [(0.9, 1, 0.9), (0.5, 2, 0.3), (0.3, 3, 1.7)]


def coupled_exact(P, c=0.8):
    X, T = P[..., 0], P[..., 1]
    f = sum(a * np.sin(k * (X + c * T) + p) for a, k, p in _F)
    g = sum(a * np.sin(k * (X - c * T) + p) for a, k, p in _G)
    return np.stack([f + g, f - g], axis=-1)


def coupled_data(nx=128, nt=120, T=3.0):
    x = np.linspace(0, 2 * np.pi, nx, endpoint=False)
    t = np.linspace(0, T, nt)
    X, Tt = np.meshgrid(x, t, indexing="ij")
    uv = coupled_exact(np.stack([X, Tt], -1))
    return {"u": uv[..., 0], "v": uv[..., 1]}, [x, t]


def kpz_data(nx=200, nt=160, T=2.0, nu=0.3):
    x = np.linspace(0, 2 * np.pi, nx, endpoint=False)
    t = np.linspace(0, T, nt)
    X, Tt = np.meshgrid(x, t, indexing="ij")
    phi = 1 + sum(A * np.exp(-nu * k * k * Tt) * np.cos(k * X + p)
                  for A, k, p in [(0.3, 1, 0.0), (0.2, 2, 1.0), (0.12, 3, 2.0)])
    return np.log(phi), [x, t]      # phi_t = nu phi_xx  =>  u_t = nu u_xx + nu u_x^2


def _coef(result, field, label):
    """Coefficient of the term with the given label in `field`'s equation (0 if absent)."""
    eq = next(e for e in result.equations if e.field == field)
    for t, c in zip(eq.terms, eq.coefficients):
        if t.label(result.fields, result.spatial_axes) == label:
            return float(c)
    return 0.0


def _labels(result, field):
    eq = next(e for e in result.equations if e.field == field)
    return sorted(t.label(result.fields, result.spatial_axes) for t in eq.terms)


# ---------------------------------------------------------------------------
# Noise estimation and denoising differentiation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rel", [0.02, 0.1, 0.3])
def test_estimate_noise_is_accurate(rel):
    u, _ = burgers_data()
    sigma_true = rel * np.std(u)
    est = estimate_noise(_noisy(u, rel, seed=5))
    assert abs(est - sigma_true) / sigma_true < 0.1


def test_estimate_noise_zero_for_clean_smooth_data():
    u, _ = heat_data()
    assert estimate_noise(u) < 1e-6


def test_smooth_derivative_beats_finite_differences_under_noise():
    x = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    clean = np.sin(x)
    noisy = _noisy(clean, 0.05, seed=2)
    exact = np.cos(x)
    err_fd = np.sqrt(np.mean((smooth_derivative(noisy, x, order=1, method="fd") - exact) ** 2))
    err_sg = np.sqrt(np.mean((smooth_derivative(noisy, x, order=1, method="savgol", periodic=True) - exact) ** 2))
    err_sp = np.sqrt(np.mean((smooth_derivative(noisy, x, order=1, method="spectral", periodic=True) - exact) ** 2))
    assert err_sg < 0.2 * err_fd
    assert err_sp < 0.2 * err_fd


def test_smooth_derivative_second_order_clean():
    x = np.linspace(0, 2 * np.pi, 300, endpoint=False)
    d2 = smooth_derivative(np.sin(2 * x), x, order=2, method="spectral", periodic=True)
    assert np.allclose(d2, -4 * np.sin(2 * x), atol=1e-6)


def test_smooth_derivative_nonuniform_grid():
    rng = np.random.default_rng(0)
    x = np.sort(rng.uniform(0, 2 * np.pi, 300))
    d = smooth_derivative(np.sin(x), x, order=1, method="savgol", window=15)
    assert np.max(np.abs(d[20:-20] - np.cos(x)[20:-20])) < 5e-2


def test_spectral_requires_periodic():
    x = np.linspace(0, 1, 64)
    with pytest.raises(ValueError, match="periodic"):
        smooth_derivative(np.sin(x), x, method="spectral")


# ---------------------------------------------------------------------------
# Weak form: recovery of known equations, clean and noisy
# ---------------------------------------------------------------------------


def test_heat_clean_exact():
    u, c = heat_data()
    r = discover_pde(u, c, periodic=True, method="weak")
    assert _labels(r, "u") == ["u_xx"]
    assert _coef(r, "u", "u_xx") == pytest.approx(0.1, rel=1e-3)
    assert r.equation().startswith("u_t = ")


@pytest.mark.parametrize("rel", [0.05, 0.10, 0.20])
def test_heat_noisy(rel):
    u, c = heat_data()
    r = discover_pde(_noisy(u, rel), c, periodic=True, method="weak")
    assert _labels(r, "u") == ["u_xx"]
    assert _coef(r, "u", "u_xx") == pytest.approx(0.1, rel=0.1)


def test_burgers_clean_exact():
    u, c = burgers_data()
    r = discover_pde(u, c, periodic=True, method="weak")
    assert _labels(r, "u") == ["u u_x", "u_xx"]
    assert _coef(r, "u", "u u_x") == pytest.approx(-1.0, rel=1e-2)
    assert _coef(r, "u", "u_xx") == pytest.approx(0.1, rel=1e-2)


@pytest.mark.parametrize("rel", [0.10, 0.20])
def test_burgers_noisy_with_default_adaptive_boxes(rel):
    u, c = burgers_data()
    r = discover_pde(_noisy(u, rel), c, periodic=True, method="weak")
    assert _labels(r, "u") == ["u u_x", "u_xx"]
    assert _coef(r, "u", "u u_x") == pytest.approx(-1.0, rel=0.06)
    assert _coef(r, "u", "u_xx") == pytest.approx(0.1, rel=0.06)


@pytest.mark.parametrize("rel", [0.0, 0.10, 0.20])
def test_kdv_third_derivative_survives_noise(rel):
    u, c = kdv_data()
    r = discover_pde(_noisy(u, rel) if rel else u, c, method="weak")
    assert _labels(r, "u") == ["u u_x", "u_xxx"]
    assert _coef(r, "u", "u u_x") == pytest.approx(-6.0, rel=0.03)
    assert _coef(r, "u", "u_xxx") == pytest.approx(-1.0, rel=0.03)


def test_wave_second_order_in_time():
    u, c = wave_data()
    r = discover_pde(_noisy(u, 0.10), c, periodic=True, method="weak", time_order=2)
    assert _labels(r, "u") == ["u_xx"]
    assert _coef(r, "u", "u_xx") == pytest.approx(2.25, rel=0.02)
    assert r.equation().startswith("u_tt = ")


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_coupled_system_two_fields(seed):
    data, c = coupled_data()
    noisy = {k: _noisy(v, 0.10, seed=seed + 10 * i) for i, (k, v) in enumerate(data.items())}
    r = discover_pde(noisy, c, periodic=True, method="weak", max_derivative=1, max_power=1)
    assert r.fields == ["u", "v"]
    assert _labels(r, "u") == ["v_x"] and _labels(r, "v") == ["u_x"]
    assert _coef(r, "u", "v_x") == pytest.approx(0.8, rel=0.03)
    assert _coef(r, "v", "u_x") == pytest.approx(0.8, rel=0.03)


def test_two_dimensional_heat():
    x = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    y = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    t = np.linspace(0, 3, 50)
    X, Y, T = np.meshgrid(x, y, t, indexing="ij")
    u = sum(a * np.exp(-0.05 * (kx ** 2 + ky ** 2) * T) * np.sin(kx * X + ky * Y + ph)
            for a, kx, ky, ph in [(1, 1, 0, 0.2), (0.8, 0, 2, 1.0), (0.6, 1, 1, 2.0), (0.5, 2, 1, 0.7)])
    r = discover_pde(_noisy(u, 0.10), [x, y, t], periodic=[True, True], method="weak",
                     max_derivative=2, max_power=2)
    assert _labels(r, "u") == ["u_xx", "u_yy"]
    assert _coef(r, "u", "u_xx") == pytest.approx(0.05, rel=0.05)
    assert _coef(r, "u", "u_yy") == pytest.approx(0.05, rel=0.05)


def test_nonuniform_spatial_grid_weak():
    rng = np.random.default_rng(3)
    _, (xu, t) = kdv_data()
    xs = np.sort(np.concatenate([[xu[0], xu[-1]], rng.choice(xu[1:-1], size=240, replace=False)]))
    X, T = np.meshgrid(xs, t, indexing="ij")
    u = kdv_exact(np.stack([X, T], -1))
    r = discover_pde(_noisy(u, 0.05), [xs, t], method="weak")
    assert _labels(r, "u") == ["u u_x", "u_xxx"]
    assert _coef(r, "u", "u u_x") == pytest.approx(-6.0, rel=0.03)


def test_known_noise_std_is_accepted():
    u, c = heat_data()
    sig = 0.1 * np.std(u)
    r = discover_pde(_noisy(u, 0.1), c, periodic=True, method="weak", noise_std=sig)
    assert r.noise_level == [pytest.approx(sig)]
    assert _labels(r, "u") == ["u_xx"]


def test_discovery_is_deterministic_given_seed():
    u, c = burgers_data()
    a = discover_pde(_noisy(u, 0.1), c, periodic=True, method="weak", seed=7)
    b = discover_pde(_noisy(u, 0.1), c, periodic=True, method="weak", seed=7)
    assert a.to_json() == b.to_json()


# ---------------------------------------------------------------------------
# Strong form and auto mode
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("deriv", ["savgol", "spectral"])
def test_burgers_strong_form_low_noise(deriv):
    u, c = burgers_data()
    r = discover_pde(_noisy(u, 0.005), c, periodic=True, method="strong",
                     derivative_method=deriv, max_derivative=2)
    assert _labels(r, "u") == ["u u_x", "u_xx"]
    assert _coef(r, "u", "u u_x") == pytest.approx(-1.0, rel=0.05)
    assert _coef(r, "u", "u_xx") == pytest.approx(0.1, rel=0.05)


def test_strong_form_finds_non_conservative_ux_squared():
    u, c = kpz_data()
    r = discover_pde(u, c, periodic=True, method="strong", derivative_method="spectral",
                     max_derivative=2, derivative_factors=2)
    assert _labels(r, "u") == ["u_x^2", "u_xx"]
    assert _coef(r, "u", "u_x^2") == pytest.approx(0.3, rel=1e-2)
    assert _coef(r, "u", "u_xx") == pytest.approx(0.3, rel=1e-2)


def test_auto_prefers_strong_for_clean_non_conservative_data():
    u, c = kpz_data()
    r = discover_pde(u, c, periodic=True, method="auto", derivative_method="spectral", max_derivative=2)
    assert r.method == "strong"
    assert _labels(r, "u") == ["u_x^2", "u_xx"]


def test_auto_uses_weak_for_noisy_data():
    u, c = burgers_data()
    r = discover_pde(_noisy(u, 0.10), c, periodic=True, method="auto")
    assert r.method == "weak"
    assert _labels(r, "u") == ["u u_x", "u_xx"]


def test_weak_form_warns_when_equation_is_outside_its_library():
    u, c = kpz_data()
    with pytest.warns(UserWarning, match="outside the library"):
        discover_pde(u, c, periodic=True, method="weak", max_derivative=2)


# ---------------------------------------------------------------------------
# Guard rails
# ---------------------------------------------------------------------------


def test_pure_noise_is_flagged_not_trusted():
    rs = np.random.default_rng(0).standard_normal((100, 80))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = discover_pde(rs, [np.linspace(0, 1, 100), np.linspace(0, 1, 80)], method="weak")
    assert r.cv_error > 0.5
    assert any("not in the library" in str(x.message) or "unreliable" in str(x.message) for x in w)


def test_static_field_raises():
    with pytest.raises(ValueError, match="static"):
        discover_pde(np.ones((50, 40)), [np.linspace(0, 1, 50), np.linspace(0, 1, 40)], method="weak")


def test_shape_mismatch_raises():
    with pytest.raises(ValueError, match="expected"):
        discover_pde(np.ones((50, 41)), [np.linspace(0, 1, 50), np.linspace(0, 1, 40)])


def test_nan_raises():
    u, c = heat_data()
    u = u.copy()
    u[3, 3] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        discover_pde(u, c)


def test_non_monotonic_axis_raises():
    u, c = heat_data()
    c[1] = c[1][::-1]
    with pytest.raises(ValueError, match="increasing"):
        discover_pde(u, c)


def test_bad_arguments_raise():
    u, c = heat_data()
    with pytest.raises(ValueError):
        discover_pde(u, c, method="bogus")
    with pytest.raises(ValueError):
        discover_pde(u, c, time_order=3)


# ---------------------------------------------------------------------------
# Term algebra and result object
# ---------------------------------------------------------------------------


def test_leibniz_expansion_second_derivative_of_square():
    # d_xx(u^2) = 2 u u_xx + 2 u_x^2
    got = _expand_conservative((2,), (2,))
    assert got == {((1,), ((0, (2,)),)): 2.0, ((0,), ((0, (1,)), (0, (1,)))): 2.0}


def test_leibniz_expansion_product_of_two_fields():
    # d_x(u v) = u_x v + u v_x
    got = _expand_conservative((1, 1), (1,))
    assert got == {((0, 1), ((0, (1,)),)): 1.0, ((1, 0), ((1, (1,)),)): 1.0}


def test_result_serialisation_roundtrip_and_text():
    u, c = burgers_data()
    r = discover_pde(_noisy(u, 0.10), c, periodic=True, method="weak")
    r2 = DiscoveredPDE.from_json(r.to_json())
    assert r2.equation() == r.equation()
    assert json.loads(r.to_json())["method"] == "weak"
    assert "u_{xx}" in r.to_latex() and "u u_{x}" in r.to_latex()
    assert "cv.error" in r.summary()
    names = r.coefficient_names()
    assert set(names) == {("u", "u u_x"), ("u", "u_xx")}


# ---------------------------------------------------------------------------
# PhysResearch integration: residual, registry (torch backend, float64 autodiff)
# ---------------------------------------------------------------------------

from physresearch.core.pde_residual import PDE_REGISTRY, build_residual, unregister_pde  # noqa: E402


@pytest.fixture
def torch_context():
    global torch, backend
    torch = pytest.importorskip("torch", reason="PyTorch is required for discovery integration tests")
    from physresearch.backends.torch_backend import TorchBackend
    backend = TorchBackend()


def _pts(lo, hi, n=24, seed=0):
    rng = np.random.default_rng(seed)
    cols = [rng.uniform(l, h, n) for l, h in zip(lo, hi)]
    return backend.tensor(np.column_stack(cols).astype(np.float64), dtype=torch.float64)


def _torch_model(np_fn):
    # Wrap an analytic numpy-style expression in torch so autodiff can differentiate it.
    return np_fn


def test_residual_vanishes_on_exact_heat_solution(torch_context):
    u, c = heat_data()
    r = discover_pde(u, c, periodic=True, method="weak")
    res = r.to_residual(backend)

    def model(P):
        X, T = P[..., 0], P[..., 1]
        return sum(a * torch.exp(-0.1 * k * k * T) * torch.sin(k * X + ph) for a, k, ph in _HEAT_MODES)[..., None]

    out = res(model, _pts([0.5, 0.3], [5.5, 1.7]))
    assert torch.max(torch.abs(out)) < 5e-4


def test_residual_vanishes_on_exact_wave_solution_time_order_two(torch_context):
    u, c = wave_data()
    r = discover_pde(u, c, periodic=True, method="weak", time_order=2)
    res = r.to_residual(backend)

    def model(P):
        X, T = P[..., 0], P[..., 1]
        return torch.sin(X - 1.5 * T) + 0.5 * torch.sin(2 * X + 3.0 * T) + 0.3 * torch.cos(3 * X - 4.5 * T)

    out = res(model, _pts([0.5, 0.3], [5.5, 2.5]))
    assert torch.max(torch.abs(out)) < 1e-3


def test_residual_for_coupled_system_stacks_fields(torch_context):
    data, c = coupled_data()
    r = discover_pde(data, c, periodic=True, method="weak", max_derivative=1, max_power=1)
    res = r.to_residual(backend)

    def model(P):
        X, T = P[..., 0], P[..., 1]
        f = sum(a * torch.sin(k * (X + 0.8 * T) + p) for a, k, p in _F)
        g = sum(a * torch.sin(k * (X - 0.8 * T) + p) for a, k, p in _G)
        return torch.stack([f + g, f - g], dim=-1)

    out = res(model, _pts([0.5, 0.3], [5.5, 2.5]))
    assert out.shape == (24, 2)
    assert torch.max(torch.abs(out)) < 1e-3


def test_residual_is_large_for_a_wrong_field(torch_context):
    u, c = heat_data()
    res = discover_pde(u, c, periodic=True, method="weak").to_residual(backend)
    wrong = lambda P: (torch.sin(3 * P[..., 0]) * torch.cos(P[..., 1]))[..., None]  # noqa: E731
    assert torch.max(torch.abs(res(wrong, _pts([1, 0.3], [5, 1.7])))) > 0.1


def test_residual_checks_point_columns(torch_context):
    u, c = heat_data()
    res = discover_pde(u, c, periodic=True, method="weak").to_residual(backend)
    with pytest.raises(ValueError, match="columns"):
        res(lambda P: P[..., 0], backend.zeros((4, 3), dtype=torch.float64))


def test_residual_coefficients_are_live_attributes_for_trainable_refinement(torch_context):
    u, c = heat_data()
    r = discover_pde(u, c, periodic=True, method="weak")
    res = r.to_residual(backend)
    attr = r.coefficient_names()[("u", "u_xx")]
    assert getattr(res, attr) == pytest.approx(0.1, rel=1e-3)
    model = lambda P: sum(a * torch.exp(-0.1 * k * k * P[..., 1]) * torch.sin(k * P[..., 0] + ph)  # noqa: E731
                          for a, k, ph in _HEAT_MODES)[..., None]
    pts = _pts([0.5, 0.3], [5.5, 1.7])
    before = torch.max(torch.abs(res(model, pts)))
    setattr(res, attr, 0.5)
    assert torch.max(torch.abs(res(model, pts))) > 100 * before


def test_register_makes_discovered_pde_available_by_name(torch_context):
    u, c = burgers_data()
    r = discover_pde(_noisy(u, 0.10), c, periodic=True, method="weak")
    name = "discovered_burgers_test"
    try:
        r.register(name, overwrite=True)
        assert name in PDE_REGISTRY
        res = build_residual(name, backend)
        assert hasattr(res, "c_0_0")
    finally:
        unregister_pde(name, missing_ok=True)


def test_discovered_residual_works_with_inverse_trainable_coefficient(torch_context):
    from physresearch.core.inverse import CoefficientSet, InverseResidual, TrainableCoefficient

    u, c = heat_data()
    r = discover_pde(u, c, periodic=True, method="weak")
    res = r.to_residual(backend)
    attr = r.coefficient_names()[("u", "u_xx")]
    cs = CoefficientSet(backend, [TrainableCoefficient(attr, initial=0.1, positive=True)], dtype="float64")
    wrapped = InverseResidual(res, cs)
    model = lambda P: sum(a * torch.exp(-0.1 * k * k * P[..., 1]) * torch.sin(k * P[..., 0] + ph)  # noqa: E731
                          for a, k, ph in _HEAT_MODES)[..., None]
    out = wrapped(model, _pts([0.5, 0.3], [5.5, 1.7]))
    assert torch.max(torch.abs(out)) < 5e-4
