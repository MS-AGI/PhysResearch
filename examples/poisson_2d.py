"""The simplest PINN: -Laplace(u) = f on the unit square, u = 0 on the boundary.

Exact solution: u = sin(pi x) sin(pi y). Run:  python examples/poisson_2d.py
"""
import numpy as np

from _common import MAX_EPOCHS, auto_setup, pinn_from_config, rel_l2, report_result, uniform_points
from physai.core.auto_optimizer import DomainSpec, ProblemSpec
from physai.core.pde_residual import PoissonResidual
from physai.trainer import Trainer


def exact(p):
    return np.sin(np.pi * p[:, :1]) * np.sin(np.pi * p[:, 1:2])


def run(steps=MAX_EPOCHS, backend_name="torch"):
    spec = ProblemSpec(pde_name="poisson", model_arch="pinn", backend_name=backend_name,
                       domain=DomainSpec(spatial_dims=2, bounds=[(0.0, 1.0)] * 2),
                       max_epochs=steps, target_loss=-1.0)
    backend, config, dtype = auto_setup(spec, backend_name)
    backend.seed(0)
    model = pinn_from_config(backend, config)

    def source(p):  # f = 2 pi^2 sin(pi x) sin(pi y)
        return 2 * np.pi**2 * backend.sin(np.pi * p[..., 0]) * backend.sin(np.pi * p[..., 1])

    rng = np.random.default_rng(0)
    coll = uniform_points(rng, [(0, 1)] * 2, config.training.n_collocation, dtype)
    n = config.training.n_bc_points
    edge = uniform_points(rng, [(0, 1)] * 2, n, dtype)
    edge[np.arange(n), np.arange(n) % 2] = (np.arange(n) // 2) % 2  # snap one coordinate to 0 or 1

    trainer = Trainer(backend, config, model, PoissonResidual(backend, source_fn=source),
                      collocation_points=backend.tensor(coll), bc_points=backend.tensor(edge),
                      bc_values=backend.tensor(np.zeros((n, 1), dtype)), log_every=500)
    history = trainer.train()

    grid = np.linspace(0, 1, 51, dtype=dtype)
    pts = np.array([(x, y) for y in grid for x in grid], dtype=dtype)
    pred = np.asarray(backend.to_numpy(model.model_fn(backend.tensor(pts))))
    return float(history.total_loss[-1]), rel_l2(pred, exact(pts))


if __name__ == "__main__":
    loss, error = run()
    print("relative L2 error:", error)
    report_result(loss, error)