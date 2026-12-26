"""Train a first-order wave PINN and compare it with a classical solver.

Run from the repository root with:

    python examples/wave_cross_validation.py
    python examples/wave_cross_validation.py --reference solve-box

AutoSolve is the default reference. ``solve-box`` selects the alternative
Dedalus box solver and requires the optional Dedalus dependency.

Plots are saved to example_outputs/wave_cross_validation/.
"""
from __future__ import annotations

import json
from pathlib import Path
import matplotlib.pyplot as plt
import argparse

import numpy as np

from physresearch import apply_precision
from physresearch.backends import get_backend
from physresearch.core.auto_optimizer import AutoOptimizer
from physresearch.models.pinn import PINN
from physresearch.visualization import plot_loss_history, animate_1d_solution
from physresearch.core.auto_optimizer import DomainSpec, ProblemSpec
from physresearch.core.pde_residual import PDEResidual, build_residual, register_pde
from physresearch.geometry import BoundaryConditionSet, box, face_region
from physresearch.solvers import autosolve
from physresearch.trainer import Trainer

TARGET_LOSS = 1e-6
MAX_EPOCHS = 2000
OUT_DIR = Path("example_outputs") / "wave_cross_validation"  # where the plots are written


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


class FirstOrderWave(PDEResidual):
    """Wave equation written as the first-order state system u_t=v, v_t=c^2 u_xx."""

    def __init__(self, backend, c=1.0, *, diff_mode="reverse"):
        super().__init__(backend, c=c, diff_mode=diff_mode)
        self.c = c

    def __call__(self, model_fn, points):
        b = self.backend
        grad_u = lambda q: b.grad(lambda z: b.sum(model_fn(z)[..., 0]), mode=self.diff_mode)(q)
        grad_v = lambda q: b.grad(lambda z: b.sum(model_fn(z)[..., 1]), mode=self.diff_mode)(q)
        u_t = grad_u(points)[..., -1]
        v_t = grad_v(points)[..., -1]
        u_xx = b.grad(lambda q: b.sum(grad_u(q)[..., 0]), mode=self.diff_mode)(points)[..., 0]
        return b.stack([u_t - model_fn(points)[..., 1], v_t - self.c**2 * u_xx], axis=-1)


def main(reference="autosolve"):
    """Train the two-state wave PINN and compare it with one reference solve."""
    if reference not in {"autosolve", "solve-box"}:
        raise ValueError("reference must be 'autosolve' or 'solve-box'")
    c = 1.0
    register_pde("first_order_wave", FirstOrderWave, meta={
        "order": 2, "nonlinear": False, "n_components": 2,
        "stiff": False, "spectral_bias": "mixed", "recommended_arch": "pinn",
    })
    domain = DomainSpec(spatial_dims=1, bounds=[(-1.0, 1.0)], time_domain=(0.0, 0.25))
    spec = ProblemSpec(
        pde_name="first_order_wave", model_arch="pinn", domain=domain, backend_name="torch",
        n_collocation=512, n_bc_points=256,
        target_loss=TARGET_LOSS, max_epochs=MAX_EPOCHS,
    )
    backend, config, dtype = auto_setup(spec)  # all hyper-parameters are auto
    model = pinn_from_config(backend, config)
    residual = build_residual("first_order_wave", backend, c=c)
    rng = np.random.default_rng(8)
    n_coll, n_bc = config.training.n_collocation, config.training.n_bc_points
    coll = uniform_points(rng, [(-1, 1), (0, 0.25)], n_coll, dtype)

    x0 = rng.uniform(-1, 1, n_bc).astype(dtype)
    ic_points = np.column_stack([x0, np.zeros_like(x0)])
    ic_values = np.column_stack([np.sin(np.pi * x0), np.zeros_like(x0)])
    bc_t = rng.uniform(0, 0.25, n_bc).astype(dtype)
    bc_points = np.column_stack([np.repeat([-1.0, 1.0], [n_bc // 2, n_bc - n_bc // 2]).astype(dtype), bc_t])
    bc_values = np.zeros((len(bc_points), 2), dtype=dtype)

    trainer = Trainer(
        backend, config, model, residual, collocation_points=backend.tensor(coll),
        bc_points=backend.tensor(bc_points), bc_values=backend.tensor(bc_values),
        ic_points=backend.tensor(ic_points), ic_values=backend.tensor(ic_values),
    )
    history = trainer.train()
    final_loss = history.total_loss[-1]
    print(f"final total loss: {final_loss:.3e}")
    save_figure(plot_loss_history(history)[0], "loss.png")

    x = np.linspace(-1.0, 1.0, 200, dtype=dtype)
    times = np.linspace(0.0, 0.25, 40, dtype=dtype)
    queries = np.column_stack([np.tile(x, len(times)), np.repeat(times, len(x))])
    u = np.asarray(backend.to_numpy(model.model_fn(backend.tensor(queries))))[:, 0]
    exact_u = np.sin(np.pi * x[None, :]) * np.cos(np.pi * c * times[:, None])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    animate_1d_solution(x, u.reshape(len(times), len(x)), reference_frames=exact_u, param_values=times,
                        title="Wave equation", save_path=str(OUT_DIR / "u.gif"))
    plt.close("all")
    if reference == "autosolve":
        geometry = box([(-1.0, 1.0)])
        auto_bcs = BoundaryConditionSet(geometry)
        auto_bcs.add(
            "dirichlet", value=lambda x: np.zeros((len(x), 2)),
            region=face_region(axis=0, side="min"), name="left_end",
        )
        auto_bcs.add(
            "dirichlet", value=lambda x: np.zeros((len(x), 2)),
            region=face_region(axis=0, side="max"), name="right_end",
        )
        auto_solution = autosolve(
            residual, geometry,
            backend=backend,
            pde="first_order_wave",
            n_output=2,
            time_domain=(0.0, 0.25),
            boundary_conditions=auto_bcs,
            ic_points=ic_points[:24, :1],
            ic_values=ic_values[:24],
            # Dense-RBF budget for n_output=2 is 96 centers (192 unknowns / 2): 48 + 24 + 24 = 96.
            n_collocation=48,
            n_boundary=24,
            max_nfev=2000,
            tolerance=1e-6,
            n_evaluation=128,
            eval_time=0.25,
            require_convergence=False,
            seed=17,
        )
        comparison_points = backend.tensor(auto_solution["coordinates"])
        reference_values = auto_solution["values"]
        names = ("u0", "u1")
        print(
            "AutoSolve diagnostics:",
            f"success={auto_solution['optimizer_result'].success}",
            f"residual_inf={auto_solution['residual_norm']:.3e}",
        )
    else:
        solve_box_errors = trainer.cross_validate(
            domain_type="Chebyshev", bounds=(-1.0, 1.0), grid_points=128,
            variables=["u", "v"],
            equations=["dt(u) - v = 0", f"dt(v) - {c**2}*dx_x0(dx_x0(u)) = 0"],
            bcs=["u(x0='left') = 0", "u(x0='right') = 0"],
            ics={"u": lambda x: np.sin(np.pi * x), "v": lambda x: np.zeros_like(x)},
            dt=0.002, stop_time=0.25,
        )
        print("Custom solve-box comparison:", solve_box_errors)
        report_result(final_loss, None)
        return trainer, {"solve_box": solve_box_errors}

    prediction = np.asarray(backend.to_numpy(model.model_fn(comparison_points)))
    # Exact solution for c = 1, u(x,0)=sin(pi x), u_t(x,0)=0, u(+-1,t)=0:
    #   u = sin(pi x) cos(pi c t),  v = u_t = -pi c sin(pi x) sin(pi c t).
    pts = np.asarray(auto_solution["coordinates"])
    exact = np.column_stack([
        np.sin(np.pi * pts[:, 0]) * np.cos(np.pi * c * pts[:, 1]),
        -np.pi * c * np.sin(np.pi * pts[:, 0]) * np.sin(np.pi * c * pts[:, 1]),
    ])
    auto_values = np.column_stack([np.asarray(reference_values[n]).reshape(-1) for n in names])
    rel = lambda a, b: float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))
    print(
        "Relative L2 vs exact solution:",
        f"PINN={rel(prediction, exact):.3e}",
        f"AutoSolve={rel(auto_values, exact):.3e}",
    )
    errors = {"pinn_vs_exact": rel(prediction, exact), "autosolve_vs_exact": rel(auto_values, exact)}
    for column, name in enumerate(names):
        reference_values_for_field = np.asarray(reference_values[name]).reshape(-1)
        difference = prediction[:, column].reshape(-1) - reference_values_for_field
        errors[f"{name}_l2_abs"] = float(np.linalg.norm(difference))
        errors[f"{name}_l2_rel"] = float(
            np.linalg.norm(difference) / (np.linalg.norm(reference_values_for_field) + 1e-12)
        )
    print("AutoSolve comparison:", errors)
    report_result(
        final_loss, errors["pinn_vs_exact"], autosolve_vs_exact=errors["autosolve_vs_exact"],
    )
    return trainer, {"autosolve": errors}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference", choices=("autosolve", "solve-box"), default="autosolve",
        help="reference solver to compare against (default: autosolve)",
    )
    main(reference=parser.parse_args().reference)
