r"""Register the two Maxwell tensor laws from scalar components.

The LaTeX PDE parser handles scalar equations, so the covariant equations
\partial_mu F^{mu nu} = mu_0 J^nu and \partial_mu F_tilde^{mu nu} = 0
are expanded into their eight 3-D component equations before registration.

Run from the repository root with:

    python examples/maxwell_latex_register.py

Plots are saved to example_outputs/maxwell_latex_register/.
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
from physresearch.visualization import plot_loss_history, animate_1d_solution
from physresearch.core.auto_optimizer import DomainSpec, ProblemSpec
from physresearch.core.latex_pde import register_latex_pde
from physresearch.core.pde_residual import build_residual
from physresearch.geometry import BoundaryConditionSet, box, face_region
from physresearch.trainer import Trainer

TARGET_LOSS = 1e-6
MAX_EPOCHS = 2000
OUT_DIR = Path("example_outputs") / "maxwell_latex_register"  # where the plots are written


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


def report_result(loss, rel_err=None, **extra):
    """Print the one machine-readable line that the CI summary parses."""
    record = {"loss": float(loss), "rel_err": None if rel_err is None else float(rel_err)}
    record.update({key: float(value) for key, value in extra.items()})
    print("PHYSRESEARCH_RESULT " + json.dumps(record), flush=True)


def save_figure(fig, name):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / name, dpi=150, bbox_inches="tight")
    plt.close(fig)

FIELDS = ("E_x", "E_y", "E_z", "B_x", "B_y", "B_z", "rho", "J_x", "J_y", "J_z")
COORDINATES = ("x", "y", "z", "t")

# SI Maxwell equations, with c^2 = 1/(mu_0 epsilon_0). rho and J are
# included as field components so callers can prescribe or supervise sources.
# These eight component equations are the two covariant tensor equations.
MAXWELL_EQUATIONS = (
    # nu = 0 component of partial_mu F^{mu nu} = mu_0 J^nu: Gauss's law
    r"\frac{\partial E_x}{\partial x} + \frac{\partial E_y}{\partial y} + \frac{\partial E_z}{\partial z} = \frac{rho}{eps0}",
    # Spatial components of partial_mu F^{mu nu} = mu_0 J^nu: Ampere-Maxwell law
    r"\frac{\partial E_x}{\partial t} - c^2 (\frac{\partial B_z}{\partial y} - \frac{\partial B_y}{\partial z}) + \frac{J_x}{eps0} = 0",
    r"\frac{\partial E_y}{\partial t} - c^2 (\frac{\partial B_x}{\partial z} - \frac{\partial B_z}{\partial x}) + \frac{J_y}{eps0} = 0",
    r"\frac{\partial E_z}{\partial t} - c^2 (\frac{\partial B_y}{\partial x} - \frac{\partial B_x}{\partial y}) + \frac{J_z}{eps0} = 0",
    # nu = 0 component of partial_mu F_tilde^{mu nu} = 0: no magnetic charge
    r"\frac{\partial B_x}{\partial x} + \frac{\partial B_y}{\partial y} + \frac{\partial B_z}{\partial z} = 0",
    # Spatial components of partial_mu F_tilde^{mu nu} = 0: Faraday's law
    r"\frac{\partial B_x}{\partial t} + \frac{\partial E_z}{\partial y} - \frac{\partial E_y}{\partial z} = 0",
    r"\frac{\partial B_y}{\partial t} + \frac{\partial E_x}{\partial z} - \frac{\partial E_z}{\partial x} = 0",
    r"\frac{\partial B_z}{\partial t} + \frac{\partial E_y}{\partial x} - \frac{\partial E_x}{\partial y} = 0",
)


def main():
    register_latex_pde(
        "maxwell_tensor_em",
        MAXWELL_EQUATIONS,
        fields=FIELDS,
        coordinates=COORDINATES,
        parameters={"c": 1.0, "eps0": 1.0},
        meta={
            "order": 1,
            "nonlinear": False,
            "n_components": len(FIELDS),
            "stiff": False,
            "spectral_bias": "mixed",
            "recommended_arch": "pinn",
        },
    )

    # Train a periodic, x-propagating vacuum plane wave in a 3-D box.
    bounds = [(-1.0, 1.0)] * 3
    time_domain = (0.0, 0.5)
    domain = DomainSpec(spatial_dims=3, bounds=bounds, time_domain=time_domain)
    spec = ProblemSpec(
        pde_name="maxwell_tensor_em", model_arch="pinn", domain=domain,
        backend_name="torch", target_loss=TARGET_LOSS, max_epochs=MAX_EPOCHS,
        n_collocation=1024, n_bc_points=256,  # was auto (8192 / 2048): ~8x cheaper per step
    )
    backend, config, dtype = auto_setup(spec)  # all hyper-parameters are auto
    # The registered definition can now be reused by any supported backend.
    residual = build_residual("maxwell_tensor_em", backend, c=1.0, eps0=1.0)
    print(
        f"Registered {len(residual.equations)} Maxwell component equations "
        f"for {residual.n_components} fields on {len(residual.coordinates)} coordinates."
    )
    model = pinn_from_config(backend, config)

    rng = np.random.default_rng(23)
    collocation = uniform_points(rng, bounds + [time_domain], config.training.n_collocation, dtype)
    initial_xyz = rng.uniform(-1.0, 1.0, (config.training.n_bc_points, 3)).astype(dtype)
    initial_points = np.column_stack((initial_xyz, np.zeros(len(initial_xyz)))).astype(dtype)
    initial_values = np.zeros((len(initial_points), len(FIELDS)), dtype=dtype)
    initial_values[:, FIELDS.index("E_y")] = np.sin(np.pi * initial_xyz[:, 0])
    initial_values[:, FIELDS.index("B_z")] = initial_values[:, FIELDS.index("E_y")] / 1.0

    periodic = BoundaryConditionSet(box(bounds))
    for axis in range(3):
        shift = np.zeros(3, dtype=dtype)
        shift[axis] = bounds[axis][1] - bounds[axis][0]
        periodic.add(
            "periodic",
            region=face_region(axis=axis, side="min"),
            pair_region=face_region(axis=axis, side="max"),
            pair_map=lambda points, shift=shift: points + shift,
            name=f"periodic_axis_{axis}",
        )

    trainer = Trainer(
        backend,
        config,
        model,
        residual,
        collocation_points=backend.tensor(collocation),
        boundary_conditions=periodic,
        ic_points=backend.tensor(initial_points),
        ic_values=backend.tensor(initial_values),
    )
    history = trainer.train()
    print(f"final total loss: {history.total_loss[-1]:.3e}")

    # Animate E_y on the y=z=0 slice after training.
    x = np.linspace(-1.0, 1.0, 200, dtype=dtype)
    times = np.linspace(*time_domain, 50, dtype=dtype)
    query_xyz = np.column_stack((x, np.zeros_like(x), np.zeros_like(x)))
    queries = np.column_stack((
        np.tile(query_xyz, (len(times), 1)),
        np.repeat(times, len(x)),
    ))
    predictions = backend.to_numpy(trainer.predict(backend.tensor(queries)))
    ey_frames = predictions[:, FIELDS.index("E_y")].reshape(len(times), len(x))
    exact = np.sin(np.pi * (x[None, :] - times[:, None]))
    ey_error = float(np.linalg.norm(ey_frames - exact) / np.linalg.norm(exact))
    print("E_y relative L2 error:", ey_error)
    report_result(history.total_loss[-1], ey_error)
    save_figure(plot_loss_history(history)[0], "loss.png")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    animation = animate_1d_solution(x, ey_frames, reference_frames=exact, param_values=times,
                                    ylabel="E_y", save_path=str(OUT_DIR / "E_y.gif"))
    plt.close("all")
    return trainer, animation


if __name__ == "__main__":
    main()
