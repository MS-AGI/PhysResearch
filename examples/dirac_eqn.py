"""Train a 3+1-D Dirac-equation PINN on a free positive-energy plane wave.

The model output is the interleaved real/imaginary 4-spinor
``[u1, v1, u2, v2, u3, v3, u4, v4]`` and the inputs are ``[x, y, z, t]``.
The plane wave ``psi = N (chi, sigma.p chi/(E+m)) exp(i(p.x - E t))`` with
``chi = (1, 0)`` is an exact solution, so it supplies the initial condition and
the reference for the final error.

Run from the repository root with:

    python examples/dirac_eqn.py
"""
from __future__ import annotations

import numpy as np

from physai.backends import get_backend
from physai.core.auto_optimizer import AutoOptimizer, DomainSpec, ProblemSpec
from physai.core.pde_residual import build_residual
from physai.models import build_pinn
from physai.trainer import Trainer

MASS = 1.0
MOMENTUM = np.array([0.5, 0.0, 0.5])
ENERGY = float(np.sqrt(MASS**2 + MOMENTUM @ MOMENTUM))


def plane_wave(points):
    """Exact spinor at [N, 4] points, as interleaved real/imag columns [N, 8]."""
    xyz, t = points[:, :3], points[:, 3]
    px, py, pz = MOMENTUM
    k = ENERGY + MASS
    spinor = np.array([1.0, 0.0, pz / k, (px + 1j * py) / k], dtype=np.complex128)
    spinor = spinor / np.linalg.norm(spinor)
    phase = np.exp(1j * (xyz @ MOMENTUM - ENERGY * t))
    psi = phase[:, None] * spinor[None, :]
    out = np.empty((len(points), 8), dtype=np.float32)
    out[:, 0::2], out[:, 1::2] = psi.real, psi.imag
    return out


def main():
    backend = get_backend("torch")
    bounds = [(-1.0, 1.0)] * 3
    time_domain = (0.0, 1.0)
    domain = DomainSpec(spatial_dims=3, time_domain=time_domain, bounds=bounds)
    spec = ProblemSpec(
        pde_name="dirac",
        domain=domain,
        model_arch="auto",
        backend_name="torch",
        max_epochs=1000,
        target_loss=1e-4,
        n_collocation=1024,
        n_bc_points=256,
        use_lbfgs_phase=False,
    )
    config = AutoOptimizer(backend).analyse(spec)
    # The Dirac residual has 8 real outputs (4 complex spinor components).
    model = build_pinn(backend, n_input=4, n_output=8, hidden_sizes=(64, 64, 64))
    residual = build_residual("dirac", backend, mass=MASS)

    rng = np.random.default_rng(0)
    n_coll, n_ic, n_bc = 1024, 256, 256
    collocation = np.column_stack((
        rng.uniform(-1.0, 1.0, (n_coll, 3)), rng.uniform(*time_domain, n_coll),
    )).astype(np.float32)
    ic_points = np.column_stack((
        rng.uniform(-1.0, 1.0, (n_ic, 3)), np.zeros(n_ic),
    )).astype(np.float32)
    # A Dirac PINN also needs space-time boundary data: use the exact wave on the box faces.
    bc_xyz = rng.uniform(-1.0, 1.0, (n_bc, 3))
    face = rng.integers(0, 3, n_bc)
    bc_xyz[np.arange(n_bc), face] = rng.choice([-1.0, 1.0], n_bc)
    bc_points = np.column_stack((bc_xyz, rng.uniform(*time_domain, n_bc))).astype(np.float32)

    trainer = Trainer(
        backend, config, model, residual,
        collocation_points=backend.tensor(collocation),
        ic_points=backend.tensor(ic_points), ic_values=backend.tensor(plane_wave(ic_points)),
        bc_points=backend.tensor(bc_points), bc_values=backend.tensor(plane_wave(bc_points)),
        live_dashboard=False,
    )
    history = trainer.train()

    test = np.column_stack((
        rng.uniform(-1.0, 1.0, (4096, 3)), rng.uniform(*time_domain, 4096),
    )).astype(np.float32)
    prediction = backend.to_numpy(model.model_fn(backend.tensor(test)))
    exact = plane_wave(test)
    print(f"relative L2 error: {np.linalg.norm(prediction - exact) / np.linalg.norm(exact):.6f}")
    return trainer, history


if __name__ == "__main__":
    main()