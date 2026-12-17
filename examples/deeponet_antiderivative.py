"""Learn the antiderivative operator v -> u (u' = v, u(0) = 0) with a DeepONet.

Run:  python examples/deeponet_antiderivative.py [--backend torch|jax|tensorflow|paddle]

Training settings (learning rate, batch size, precision) come from AutoOptimizer.
"""
import argparse

import numpy as np

from _common import auto_setup, rel_l2, report_result
from physai import build_deeponet
from physai.core.auto_optimizer import DomainSpec, ProblemSpec
from physai.trainer import Trainer

N_SENSORS = 64


def make_data(n, x, seed, dtype):
    """Random sine series and their exact antiderivatives, each [n, len(x)]."""
    k = np.pi * np.arange(1, 5)
    a = np.random.default_rng(seed).normal(size=(n, 4)) / np.arange(1, 5)
    v = a @ np.sin(np.outer(k, x))
    u = (a / k) @ (1.0 - np.cos(np.outer(k, x)))
    return v.astype(dtype), u.astype(dtype)


def run(steps=2000, backend_name="torch"):
    # AutoOptimizer has no DeepONet architecture; the "fno" operator-learning spec
    # is used only to plan the training settings.
    spec = ProblemSpec(pde_name="heat", model_arch="fno", backend_name=backend_name,
                       domain=DomainSpec(spatial_dims=1, bounds=[(0.0, 1.0)]),
                       max_epochs=steps, target_loss=-1.0,
                       use_lbfgs_phase=False, loss_strategy="fixed")
    backend, config, dtype = auto_setup(spec, backend_name)
    backend.seed(0)
    x = np.linspace(0.0, 1.0, N_SENSORS)
    v, u = make_data(512, x, 0, dtype)
    v_test, u_test = make_data(128, x, 1, dtype)
    y = x[:, None].astype(dtype)
    model = build_deeponet(backend, N_SENSORS, 1)
    trainer = Trainer(backend, config, model, grid_inputs=backend.tensor(v),
                      grid_targets=backend.tensor(u[:, None, :]),
                      trunk_points=backend.tensor(y), log_every=500)
    history = trainer.train()
    pred = model.predict(v_test, y)[:, 0]
    return float(history.total_loss[-1]), rel_l2(pred, u_test)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="torch", choices=("torch", "jax", "tensorflow", "paddle"))
    final_loss, err = run(backend_name=parser.parse_args().backend)
    print(f"final loss: {final_loss:.3e}, test relative L2 error: {err:.3e}")
    report_result(final_loss, err)