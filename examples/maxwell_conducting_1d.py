"""A wave decaying in a conducting medium, using "maxwell_1d" with sigma > 0.

Outputs are [Ey, Bz] on [x, t], periodic on [-1, 1], c = eps0 = 1.
Exact solution with k = pi, g = sigma / 2, w = sqrt(k^2 - g^2):

    Ey =  exp(-g t) (cos(w t) - (g/w) sin(w t)) sin(k x)
    Bz = -(k/w) exp(-g t) sin(w t) cos(k x)

Run:  python examples/maxwell_conducting_1d.py
"""
import numpy as np

from _common import MAX_EPOCHS, auto_setup, pinn_from_config, rel_l2, report_result, uniform_points
from physai.core.auto_optimizer import DomainSpec, ProblemSpec
from physai.core.pde_residual import build_residual
from physai.geometry import BoundaryConditionSet, box, face_region
from physai.trainer import Trainer

SIGMA, K, T_END = 1.0, np.pi, 1.0


def exact(p):
    x, t = p[:, 0], p[:, 1]
    g = SIGMA / 2
    w = np.sqrt(K**2 - g**2)
    ey = np.exp(-g * t) * (np.cos(w * t) - g / w * np.sin(w * t)) * np.sin(K * x)
    bz = -(K / w) * np.exp(-g * t) * np.sin(w * t) * np.cos(K * x)
    return np.stack([ey, bz], axis=1).astype(p.dtype)


def run(steps=MAX_EPOCHS, backend_name="torch"):
    domain = DomainSpec(spatial_dims=1, bounds=[(-1.0, 1.0)], time_domain=(0.0, T_END))
    spec = ProblemSpec(pde_name="maxwell_1d", model_arch="pinn", backend_name=backend_name,
                       domain=domain, max_epochs=steps, target_loss=-1.0)
    backend, config, dtype = auto_setup(spec, backend_name)
    backend.seed(0)
    model = pinn_from_config(backend, config)

    rng = np.random.default_rng(0)
    coll = uniform_points(rng, [(-1, 1), (0, T_END)], config.training.n_collocation, dtype)
    initial = uniform_points(rng, [(-1, 1), (0, T_END)], config.training.n_bc_points, dtype)
    initial[:, 1] = 0

    periodic = BoundaryConditionSet(box(domain.bounds))
    periodic.add("periodic", region=face_region(axis=0, side="min"),
                 pair_region=face_region(axis=0, side="max"),
                 pair_map=lambda x: x + np.array([2.0]), name="periodic_x")

    T = backend.tensor
    trainer = Trainer(backend, config, model, build_residual("maxwell_1d", backend, sigma=SIGMA),
                      collocation_points=T(coll), boundary_conditions=periodic,
                      ic_points=T(initial), ic_values=T(exact(initial)), log_every=500)
    history = trainer.train()

    test = uniform_points(np.random.default_rng(1), [(-1, 1), (0, T_END)], 4000, dtype)
    pred = np.asarray(backend.to_numpy(model.model_fn(T(test))))
    return float(history.total_loss[-1]), rel_l2(pred, exact(test))


if __name__ == "__main__":
    loss, error = run()
    print("relative L2 error (Ey, Bz):", error)
    report_result(loss, error)