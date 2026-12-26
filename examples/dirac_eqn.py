"""Train a 3+1-D Dirac-equation PINN on a free positive-energy plane wave.

The model output is the interleaved real/imaginary 4-spinor
``[u1, v1, u2, v2, u3, v3, u4, v4]`` and the inputs are ``[x, y, z, t]``.
The plane wave ``psi = N (chi, sigma.p chi/(E+m)) exp(i(p.x - E t))`` with
``chi = (1, 0)`` is an exact solution, so it supplies the initial condition and
the reference for the final error.

Network, point counts, learning rate, L-BFGS and precision come from the hardware-aware
AutoOptimizer plan. Run from the repository root with:

    python examples/dirac_eqn.py

Plots are saved to example_outputs/dirac_eqn/.
"""
from __future__ import annotations

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from physresearch import apply_precision
from physresearch.backends import get_backend
from physresearch.core.auto_optimizer import AutoOptimizer
from physresearch.models.pinn import PINN
from physresearch.visualization import plot_loss_history
from physresearch.visualization_nd import animate_nd_field
from physresearch.core.auto_optimizer import DomainSpec, ProblemSpec
from physresearch.core.pde_residual import build_residual
from physresearch.trainer import Trainer

TARGET_LOSS = 1e-6
MAX_EPOCHS = 2000
OUT_DIR = Path("example_outputs") / "dirac_eqn"  # where the plots are written


def auto_setup(spec, backend_name="torch"):
    """Return (backend, config, numpy dtype), with AutoOptimizer planning for this machine."""
    backend = get_backend(backend_name)
    config = AutoOptimizer(backend, verbose=True, hardware="auto").analyse(spec)
    apply_precision(backend, config.training.dtype)  # before any model / point creation
    return backend, config, np.float64 if config.training.dtype == "float64" else np.float32


def pinn_from_config(backend, config):
    """PINN with exactly the architecture AutoOptimizer chose."""
    return PINN(backend, layer_sizes=config.model.layer_sizes, activation=config.model.activation,
                use_residual=config.model.use_residual)


def uniform_points(rng, bounds, n, dtype):
    """n uniform samples in the box bounds -> array [n, len(bounds)]."""
    return np.column_stack([rng.uniform(lo, hi, n) for lo, hi in bounds]).astype(dtype)


def rel_l2(prediction, exact):
    prediction, exact = np.asarray(prediction, float), np.asarray(exact, float)
    return float(np.linalg.norm(prediction - exact) / (np.linalg.norm(exact) + 1e-300))


def report_result(loss, rel_err=None, **extra):
    """Print the one machine-readable line that the CI summary parses."""
    record = {"loss": float(loss), "rel_err": None if rel_err is None else float(rel_err)}
    record.update({key: float(value) for key, value in extra.items()})
    print("PHYSRESEARCH_RESULT " + json.dumps(record), flush=True)


def save_figure(fig, name):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / name, dpi=150, bbox_inches="tight")
    plt.close(fig)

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
    save_figure(plot_loss_history(history)[0], "loss.png")

    # Re(psi_1) on the y = 0 plane, animated in time.
    axis = np.linspace(-1.0, 1.0, 41, dtype=dtype)
    times = np.linspace(*time_domain, 30, dtype=dtype)
    zz, xx, tt = np.meshgrid(axis, axis, times, indexing="ij")
    queries = np.column_stack([xx.ravel(), np.zeros(xx.size), zz.ravel(), tt.ravel()]).astype(dtype)
    fields = np.asarray(backend.to_numpy(model.model_fn(backend.tensor(queries))))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for label, values in (("prediction", fields), ("exact", plane_wave(queries, dtype))):
        animate_nd_field(values[:, 0].reshape(xx.shape), keep_axes=(0, 1), sweep_axis=2,
                         axis_names=("z", "x", "t"), coords=(axis, axis, times),
                         title=f"Dirac Re(psi_1), {label}", save_path=str(OUT_DIR / f"psi1_{label}.gif"))
    plt.close("all")
    return trainer, history


if __name__ == "__main__":
    main()
