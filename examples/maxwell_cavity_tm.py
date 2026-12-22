"""TM mode of a square cavity, using the built-in reduced Maxwell system ("maxwell_tm").

Outputs are [Ez, Bx, By] on [x, y, t] with c = 1. Exact standing wave, w = pi sqrt(2):

    Ez =  sin(pi x) sin(pi y) cos(w t)
    Bx = -(pi/w) sin(pi x) cos(pi y) sin(w t)
    By =  (pi/w) cos(pi x) sin(pi y) sin(w t)

The boundary data for all three fields are taken from this solution.
Run:  python examples/maxwell_cavity_tm.py
"""
import numpy as np

from _common import MAX_EPOCHS, auto_setup, pinn_from_config, rel_l2, report_result, uniform_points
from physai.core.auto_optimizer import DomainSpec, ProblemSpec
from physai.core.pde_residual import build_residual
from physai.trainer import Trainer

T_END = 0.5
W = np.pi * np.sqrt(2.0)


def exact(p):
    x, y, t = p[:, 0], p[:, 1], p[:, 2]
    ez = np.sin(np.pi * x) * np.sin(np.pi * y) * np.cos(W * t)
    bx = -np.pi / W * np.sin(np.pi * x) * np.cos(np.pi * y) * np.sin(W * t)
    by = np.pi / W * np.cos(np.pi * x) * np.sin(np.pi * y) * np.sin(W * t)
    return np.stack([ez, bx, by], axis=1).astype(p.dtype)


def run(steps=MAX_EPOCHS, backend_name="torch"):
    domain = DomainSpec(spatial_dims=2, bounds=[(0.0, 1.0)] * 2, time_domain=(0.0, T_END))
    spec = ProblemSpec(pde_name="maxwell_tm", model_arch="pinn", backend_name=backend_name,
                       domain=domain, max_epochs=steps, target_loss=-1.0)
    backend, config, dtype = auto_setup(spec, backend_name)
    backend.seed(0)
    model = pinn_from_config(backend, config)
    box = [(0, 1), (0, 1), (0, T_END)]

    rng = np.random.default_rng(0)
    coll = uniform_points(rng, box, config.training.n_collocation, dtype)
    n = config.training.n_bc_points
    initial = uniform_points(rng, box, n, dtype)
    initial[:, 2] = 0
    wall = uniform_points(rng, box, n, dtype)
    wall[np.arange(n), np.arange(n) % 2] = (np.arange(n) // 2) % 2  # snap x or y to 0 or 1

    T = backend.tensor
    trainer = Trainer(backend, config, model, build_residual("maxwell_tm", backend),
                      collocation_points=T(coll), ic_points=T(initial), ic_values=T(exact(initial)),
                      bc_points=T(wall), bc_values=T(exact(wall)), log_every=500)
    history = trainer.train()

    test = uniform_points(np.random.default_rng(1), box, 4000, dtype)
    pred = np.asarray(backend.to_numpy(model.model_fn(T(test))))
    return float(history.total_loss[-1]), rel_l2(pred, exact(test))


if __name__ == "__main__":
    loss, error = run()
    print("relative L2 error (Ez, Bx, By):", error)
    report_result(loss, error)