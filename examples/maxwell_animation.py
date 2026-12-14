"""Train a user-registered 1-D vacuum Maxwell PINN and animate its Ey field.

Run from the repository root with:

    python examples/maxwell_animation.py
"""
from __future__ import annotations

import numpy as np

from _common import report_result, MAX_EPOCHS, TARGET_LOSS, auto_setup, pinn_from_config, rel_l2, uniform_points
from physai.core.auto_optimizer import DomainSpec, ProblemSpec
from physai.core.pde_residual import PDEResidual, build_residual, register_pde
from physai.geometry import BoundaryConditionSet, box, face_region
from physai.trainer import Trainer


class Maxwell1DVacuum(PDEResidual):
    """One-dimensional vacuum Maxwell system with fields [Ex, Ey, Ez, Bx, By, Bz]."""

    def __init__(self, backend, c=1.0, *, diff_mode="reverse"):
        super().__init__(backend, c=c, diff_mode=diff_mode)
        self.c = c

    def __call__(self, model_fn, points):
        b = self.backend
        grads = [
            b.grad(lambda q, j=j: b.sum(model_fn(q)[..., j]), mode=self.diff_mode)(points)
            for j in range(6)
        ]
        ex_x, ex_t = grads[0][..., 0], grads[0][..., -1]
        ey_x, ey_t = grads[1][..., 0], grads[1][..., -1]
        ez_x, ez_t = grads[2][..., 0], grads[2][..., -1]
        bx_x, bx_t = grads[3][..., 0], grads[3][..., -1]
        by_x, by_t = grads[4][..., 0], grads[4][..., -1]
        bz_x, bz_t = grads[5][..., 0], grads[5][..., -1]
        # Faraday's law, Ampere's law in vacuum, and the 1-D divergence constraints.
        return b.stack([
            ex_t, ey_t + self.c**2 * bz_x, ez_t - self.c**2 * by_x,
            bx_t, by_t - ez_x, bz_t + ey_x, ex_x, bx_x,
        ], axis=-1)


def main():
    """Register, train, and animate a periodic transverse Maxwell wave."""
    import matplotlib.pyplot as plt
    from physai.visualization import animate_1d_solution

    c = 1.0
    register_pde("maxwell_1d_vacuum", Maxwell1DVacuum, meta={
        "order": 1, "nonlinear": False, "n_components": 6,
        "stiff": False, "spectral_bias": "mixed", "recommended_arch": "pinn",
    })

    domain = DomainSpec(spatial_dims=1, bounds=[(-1.0, 1.0)], time_domain=(0.0, 0.5))
    spec = ProblemSpec(
        pde_name="maxwell_1d_vacuum", domain=domain, model_arch="pinn",
        backend_name="torch", target_loss=TARGET_LOSS, max_epochs=MAX_EPOCHS,
    )
    backend, config, dtype = auto_setup(spec)  # network, points, lr, L-BFGS, precision: all auto
    model = pinn_from_config(backend, config)
    residual = build_residual("maxwell_1d_vacuum", backend, c=c)

    rng = np.random.default_rng(7)
    coll = uniform_points(rng, [(-1, 1), (0, 0.5)], config.training.n_collocation, dtype)
    initial_x = rng.uniform(-1, 1, config.training.n_bc_points).astype(dtype)
    ic_points = np.column_stack([initial_x, np.zeros_like(initial_x)])
    ic_values = np.zeros((len(initial_x), 6), dtype=dtype)
    ic_values[:, 1] = np.sin(np.pi * initial_x)
    ic_values[:, 5] = ic_values[:, 1] / c

    periodic = BoundaryConditionSet(box(domain.bounds))
    periodic.add(
        "periodic", region=face_region(axis=0, side="min"),
        pair_region=face_region(axis=0, side="max"),
        pair_map=lambda x: x + np.array([2.0]), name="periodic_x",
    )
    trainer = Trainer(
        backend, config, model, residual, collocation_points=backend.tensor(coll),
        boundary_conditions=periodic, ic_points=backend.tensor(ic_points),
        ic_values=backend.tensor(ic_values),
    )
    history = trainer.train()

    x = np.linspace(-1, 1, 200, dtype=dtype)
    times = np.linspace(0, 0.5, 50, dtype=dtype)
    queries = np.column_stack([np.tile(x, len(times)), np.repeat(times, len(x))])
    fields = backend.to_numpy(trainer.predict(backend.tensor(queries)))
    frames = fields[:, 1].reshape(len(times), len(x))
    # Exact right-moving wave: Ey = Bz*c = sin(pi (x - c t)).
    exact = np.sin(np.pi * (x[None, :] - c * times[:, None]))
    print("final total loss:", history.total_loss[-1])
    print("Ey relative L2 error:", rel_l2(frames, exact))
    report_result(history.total_loss[-1], rel_l2(frames, exact))
    animation = animate_1d_solution(x, frames, param_values=times, ylabel="Ey")
    plt.show()
    return trainer, animation


if __name__ == "__main__":
    main()