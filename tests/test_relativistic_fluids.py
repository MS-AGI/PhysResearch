"""Exact-solution checks for the two relativistic fluid residuals (JAX)."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from physresearch.backends import get_backend
from physresearch.core.pde_residual import build_residual

C, W = 1.4, 0.3


def _pts(dim, seed=0):
    return jnp.array(np.random.default_rng(seed).uniform(0.5, 1.5, (12, dim)))


def _fluid(**kw):
    return build_residual("relativistic_fluid", get_backend("jax"), speed_of_light=C, eos_w=W, **kw)


def _diag(*entries):
    return jnp.stack(entries, -1)[..., None] * jnp.eye(len(entries))


def _max(r):
    return float(jnp.abs(r).max())


def test_hydrostatic_equilibrium_in_static_metric():
    lapse = lambda p: 1.0 + 0.3 * p[..., 0]
    metric = lambda p: _diag(jnp.ones_like(p[..., 0]), -(C * lapse(p)) ** 2)
    model = lambda p: jnp.stack([lapse(p) ** (-(1 + W) / W), 0 * p[..., 0]], -1)
    assert _max(_fluid(metric_fn=metric)(model, _pts(2))) < 1e-9


@pytest.mark.parametrize("d", [1, 2, 3])
def test_expanding_universe_dilution(d):
    a = lambda p: 1.0 + 0.4 * p[..., -1] ** 2
    one = lambda p: jnp.ones_like(p[..., 0])
    metric = lambda p: _diag(*([a(p) ** 2] * d), -C ** 2 * one(p))
    model = lambda p: jnp.stack([a(p) ** (-d * (1 + W))] + [0 * p[..., 0]] * d, -1)
    assert _max(_fluid(metric_fn=metric)(model, _pts(d + 1))) < 1e-9


def test_uniform_flow_in_polar_coordinates():
    one = lambda p: jnp.ones_like(p[..., 0])
    metric = lambda p: _diag(one(p), p[..., 0] ** 2, -C ** 2 * one(p))
    speed = 0.6 * C
    raw = np.arctanh(0.6)

    def model(p):
        phi = p[..., 1]
        return jnp.stack([one(p), raw * jnp.cos(phi), -raw * jnp.sin(phi)], -1)

    assert speed < C
    assert _max(_fluid(metric_fn=metric)(model, _pts(3))) < 1e-9


@pytest.mark.parametrize("d", [1, 2, 3])
def test_sound_speed_is_c_sqrt_w(d):
    k = np.array([2.0, 1.0, -1.5][:d])
    n, speed = k / np.linalg.norm(k), C * np.sqrt(W)
    worst = []
    for eps in (1e-2, 1e-3):
        def model(p, eps=eps):
            wave = jnp.cos(p[..., :-1] @ jnp.array(k) - np.linalg.norm(k) * speed * p[..., -1])
            u = speed * eps * wave / (1 + W)
            raw = jnp.arctanh(u / C)  # radial map: |raw| = atanh(|u|/c)
            return jnp.stack([1 + eps * wave] + [raw * ni for ni in n], -1)

        worst.append(_max(_fluid()(model, _pts(d + 1))))
    assert worst[1] < worst[0] / 50  # second order in the amplitude


@pytest.mark.parametrize("d", [1, 2, 3])
def test_klein_gordon_superposed_plane_waves(d):
    c, m, hb = 1.7, 1.3, 0.9
    k1 = np.array([0.4, -0.3, 0.2][:d])
    k2 = np.array([-0.9, 0.5, 0.7][:d])
    res = build_residual("quantum_relativistic_fluid", get_backend("jax"),
                         speed_of_light=c, mass=m, hbar=hb)

    def model(p):
        def wave(k):
            w = np.sqrt(c ** 2 * (k @ k) + (m * c * c / hb) ** 2)
            return jnp.exp(1j * (p[..., :-1] @ jnp.array(k) - w * p[..., -1])), w

        first, w1 = wave(k1)
        psi = first + 0.3 * wave(k2)[0]
        phase = p[..., :-1] @ jnp.array(k1) - w1 * p[..., -1] + jnp.angle(psi * jnp.conj(first))
        return jnp.stack([jnp.abs(psi), hb * phase], -1)

    assert _max(res(model, _pts(d + 1))) < 1e-9


def _plane_wave(spin, d):
    """Exact positive-energy solution of definite polarisation for any spin."""
    c, m, hb = 1.7, 1.3, 0.9
    k = np.zeros(3)
    k[:d] = [0.4, -0.3, 0.2][:d]
    w = np.sqrt(c ** 2 * (k @ k) + (m * c * c / hb) ** 2)
    # null polarisation, transverse to k: traceless and divergence free
    n = k / np.linalg.norm(k)
    a = np.cross(n, [0.0, 1.0, 1.0])
    a /= np.linalg.norm(a)
    eps = np.concatenate([[0], a + 1j * np.cross(n, a)])
    res = build_residual("quantum_relativistic_fluid", get_backend("jax"),
                         speed_of_light=c, mass=m, hbar=hb, spin=spin)
    amp = np.array([np.prod(eps[list(i)]) for i in res.indices], dtype=complex)
    if res.fermion:
        sx, sy, sz = np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])
        O = np.zeros((2, 2))
        g = [np.diag([1, 1, -1, -1])] + [np.block([[O, s], [-s, O]]) for s in (sx, sy, sz)]
        dirac = hb * (w / c * g[0] - sum(k[i] * g[i + 1] for i in range(3))) - m * c * np.eye(4)
        eslash = eps[0] * g[0] - sum(eps[i + 1] * g[i + 1] for i in range(3))
        # eps_mu gamma^mu u = 0 picks the highest-spin state
        stack = np.vstack([dirac, eslash]) if res.rank else dirac
        u = np.linalg.svd(stack)[2][-1].conj()
        assert np.abs(stack @ u).max() < 1e-10
        # covariant components eps_mu
        low = eps * np.array([1, -1, -1, -1])
        amp = np.array([np.prod(low[list(i)]) for i in res.indices], dtype=complex)
        amp = np.outer(amp, u).ravel()
    else:
        low = eps * np.array([1, -1, -1, -1])
        amp = np.array([np.prod(low[list(i)]) for i in res.indices], dtype=complex)

    def model(p, scale=1.0):
        kx = p[..., :-1] @ jnp.array(k[:d]) - scale * w * p[..., -1]
        R = jnp.abs(jnp.array(amp)) * jnp.ones_like(kx)[..., None]
        S = hb * (jnp.angle(jnp.array(amp)) + kx[..., None])
        return jnp.stack([R, S], -1).reshape(*kx.shape, -1)

    return res, model


@pytest.mark.parametrize("d", [1, 2, 3])
@pytest.mark.parametrize("spin", [0, 0.5, 1, 1.5, 2, 2.5, 3])
def test_any_spin_plane_wave(spin, d):
    res, model = _plane_wave(spin, d)
    pts = _pts(d + 1)
    assert _max(res(model, pts)) < 1e-9
    wrong = res(lambda p: model(p, scale=1.1), pts)
    assert _max(wrong) > 1e-2


@pytest.mark.parametrize("spin", [1, 1.5, 2])
def test_spin_constraints_reject_unphysical_polarisation(spin):
    res, _ = _plane_wave(spin, 3)

    def bad(p):  # every component equally excited, moving in time
        phase = 0.4 * p[:, 0] - 2.0 * p[:, -1]
        return jnp.stack([0.7 * jnp.ones_like(phase), phase] * (res.n_outputs // 2), -1)

    constraints = res(bad, _pts(4))[:, res.n_outputs:]
    assert constraints.shape[-1] > 0
    assert _max(constraints) > 1e-2
