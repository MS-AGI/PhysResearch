"""Train a 3+1-D Dirac-equation PINN on a free positive-energy plane wave.

The model output is the interleaved real/imaginary 4-spinor
``[u1, v1, u2, v2, u3, v3, u4, v4]`` and the inputs are ``[x, y, z, t]``.
The plane wave ``psi = N (chi, sigma.p chi/(E+m)) exp(i(p.x - E t))`` with
``chi = (1, 0)`` is an exact solution, so it supplies the initial condition and
the reference for the final error.

Network, point counts, learning rate, L-BFGS and precision come from the hardware-aware
AutoOptimizer plan (examples/_common.py). Run from the repository root with:

    python examples/dirac_eqn.py
"""
from __future__ import annotations

import numpy as np

from _common import report_result, MAX_EPOCHS, TARGET_LOSS, auto_setup, pinn_from_config, rel_l2, uniform_points
from physai.core.auto_optimizer import DomainSpec, ProblemSpec
from physai.core.pde_residual import build_residual
from physai.trainer import Trainer

MASS = 1.0
MOMENTUM = np.array([0.5, 0.0, 0.5])
ENERGY = float(np.sqrt(MASS**2 + MOMENTUM @ MOMENTUM))


def plane_wave(points, dtype=np.float32):
    """Exact spinor at [N, 4] points, as interleaved real/imag columns [N, 8]."""
    xyz, t = points[:, :3], points[:, 3]
    px, py, pz = MOMENTUM
    k = ENERGY + MASS
    spinor = np.array([1.0, 0.0, pz / k, (px + 1j * py) / k], dtype=np.complex128)
    spinor = spinor / np.linalg.norm(spinor)
    phase = np.exp(1j * (xyz @ MOMENTUM - ENERGY * t))
    psi = phase[:, None] * spinor[None, :]
    out = np.empty((len(points), 8), dtype=dtype)
    out[:, 0::2], out[:, 1::2] = psi.real, psi.imag
    return out


def main():
    bounds = [(-1.0, 1.0)] * 3
    time_domain = (0.0, 1.0)
    domain = DomainSpec(spatial_dims=3, time_domain=time_domain, bounds=bounds)
    spec = ProblemSpec(
    pde_name="dirac", domain=domain, model_arch="pinn", backend_name="torch",
    n_collocation=128, n_bc_points=128,
    target_loss=TARGET_LOSS, max_epochs=MAX_EPOCHS,
    )

    backend, config, dtype = auto_setup(spec)  # all hyper-parameters are auto
    model = pinn_from_config(backend, config)  # 8 outputs = 4 complex spinor components
    residual = build_residual("dirac", backend, mass=MASS)

    rng = np.random.default_rng(0)
    n_coll, n_bc = config.training.n_collocation, config.training.n_bc_points
    box_t = bounds + [time_domain]
    collocation = uniform_points(rng, box_t, n_coll, dtype)
    ic_points = uniform_points(rng, bounds + [(0.0, 0.0)], n_bc, dtype)
    # A Dirac PINN also needs space-time boundary data: use the exact wave on the box faces.
    bc_points = uniform_points(rng, box_t, n_bc, dtype)
    face = rng.integers(0, 3, n_bc)
    bc_points[np.arange(n_bc), face] = rng.choice([-1.0, 1.0], n_bc).astype(dtype)

    trainer = Trainer(
        backend, config, model, residual,
        collocation_points=backend.tensor(collocation),
        ic_points=backend.tensor(ic_points), ic_values=backend.tensor(plane_wave(ic_points, dtype)),
        bc_points=backend.tensor(bc_points), bc_values=backend.tensor(plane_wave(bc_points, dtype)),
        live_dashboard=False,
    )
    history = trainer.train()

    test = uniform_points(rng, box_t, 4096, dtype)
    prediction = backend.to_numpy(model.model_fn(backend.tensor(test)))
    print(f"final total loss: {history.total_loss[-1]:.3e}")
    error = rel_l2(prediction, plane_wave(test, dtype))
    print(f"relative L2 error: {error:.6f}")
    report_result(history.total_loss[-1], error)
    return trainer, history


if __name__ == "__main__":
    main()