"""Solve u'(t) = -int_0^t u(s) ds, u(0) = 1 (exact: cos t) with a PINN.

The classical solver runs alongside as an independent reference.
Run:  python examples/volterra_integro_differential.py [--backend torch|jax|tensorflow|paddle]

Network, point counts and training settings come from AutoOptimizer.
"""
import argparse

import numpy as np

from _common import auto_setup, pinn_from_config, rel_l2, report_result
from physai.core.auto_optimizer import DomainSpec, ProblemSpec
from physai.integro import IntegroDifferentialResidual, solve_volterra_ide
from physai.trainer import Trainer

T_END = 3.0


def run(steps=3000, backend_name="torch"):
    # t is the only input column, so it is declared as the single axis of the domain
    spec = ProblemSpec(pde_name="integro_differential", model_arch="pinn", backend_name=backend_name,
                       domain=DomainSpec(spatial_dims=1, bounds=[(0.0, T_END)]),
                       max_epochs=steps, target_loss=-1.0)
    backend, config, dtype = auto_setup(spec, backend_name)
    backend.seed(0)
    model = pinn_from_config(backend, config)
    residual = IntegroDifferentialResidual(
        backend, lambda t, s, u: u, kind="volterra", lam=-1.0, n_quad=24
    )
    rng = np.random.default_rng(0)
    n = min(config.training.n_collocation, 512)  # a 1-D problem needs few points
    coll = rng.uniform(0.0, T_END, (n, 1)).astype(dtype)
    trainer = Trainer(backend, config, model, residual, collocation_points=backend.tensor(coll),
                      ic_points=backend.tensor(np.zeros((1, 1), dtype)),
                      ic_values=backend.tensor(np.ones((1, 1), dtype)), log_every=500)
    history = trainer.train()
    t = np.linspace(0.0, T_END, 200, dtype=dtype)[:, None]
    pred = np.asarray(backend.to_numpy(model.model_fn(backend.tensor(t)))).reshape(-1)
    return float(history.total_loss[-1]), rel_l2(pred, np.cos(t[:, 0]))


def classical_error():
    ref = solve_volterra_ide(lambda t, u, integral: -integral, lambda t, s, u: u,
                             (0.0, T_END), 1.0, n_steps=200)
    return rel_l2(ref["u"], np.cos(ref["t"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="torch", choices=("torch", "jax", "tensorflow", "paddle"))
    final_loss, err = run(backend_name=parser.parse_args().backend)
    reference_err = classical_error()
    print(f"PINN relative L2 error: {err:.3e}; classical solver: {reference_err:.3e}")
    report_result(final_loss, err, classical_rel_err=reference_err)