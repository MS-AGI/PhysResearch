"""Static electric field of a smooth charge distribution ("maxwell_electrostatic").

Solves div E = rho / eps0 and curl E = 0 on the unit square, outputs [Ex, Ey, Ez].
With the potential phi = sin(pi x) sin(pi y):  E = -grad(phi),
rho = 2 pi^2 eps0 phi. Boundary data are taken from the exact field.

Run:  python examples/maxwell_electrostatic.py
"""
import numpy as np

from _common import MAX_EPOCHS, auto_setup, pinn_from_config, rel_l2, report_result, uniform_points
from physai.core.auto_optimizer import DomainSpec, ProblemSpec
from physai.core.pde_residual import build_residual
from physai.trainer import Trainer


def exact(p):
    x, y = np.pi * p[:, 0], np.pi * p[:, 1]
    ex = -np.pi * np.cos(x) * np.sin(y)
    ey = -np.pi * np.sin(x) * np.cos(y)
    return np.stack([ex, ey, 0 * x], axis=1).astype(p.dtype)


def run(steps=MAX_EPOCHS, backend_name="torch"):
    spec = ProblemSpec(pde_name="maxwell_electrostatic", model_arch="pinn", backend_name=backend_name,
                       domain=DomainSpec(spatial_dims=2, bounds=[(0.0, 1.0)] * 2),
                       max_epochs=steps, target_loss=-1.0)
    backend, config, dtype = auto_setup(spec, backend_name)
    backend.seed(0)
    model = pinn_from_config(backend, config)

    def charge(p):
        return 2 * np.pi**2 * backend.sin(np.pi * p[..., 0]) * backend.sin(np.pi * p[..., 1])

    rng = np.random.default_rng(0)
    coll = uniform_points(rng, [(0, 1)] * 2, config.training.n_collocation, dtype)
    n = config.training.n_bc_points
    edge = uniform_points(rng, [(0, 1)] * 2, n, dtype)
    edge[np.arange(n), np.arange(n) % 2] = (np.arange(n) // 2) % 2

    T = backend.tensor
    trainer = Trainer(backend, config, model,
                      build_residual("maxwell_electrostatic", backend, rho_fn=charge),
                      collocation_points=T(coll), bc_points=T(edge), bc_values=T(exact(edge)),
                      log_every=500)
    history = trainer.train()

    test = uniform_points(np.random.default_rng(1), [(0, 1)] * 2, 4000, dtype)
    pred = np.asarray(backend.to_numpy(model.model_fn(T(test))))
    return float(history.total_loss[-1]), rel_l2(pred, exact(test))


if __name__ == "__main__":
    loss, error = run()
    print("relative L2 error (E):", error)
    report_result(loss, error)