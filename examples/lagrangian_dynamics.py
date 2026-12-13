"""Learn a harmonic oscillator using a Lagrangian Neural Network.

Run from the repository root with:
    python examples/lagrangian_dynamics.py
"""
from dataclasses import replace

import numpy as np

from physai.backends.torch_backend import TorchBackend
from physai.core.auto_optimizer import AutoOptimizer, DomainSpec, ProblemSpec
from physai.models import build_lnn
from physai.trainer import Trainer


def main() -> None:
    backend = TorchBackend()
    domain = DomainSpec(spatial_dims=2, bounds=[(-2.0, 2.0), (-2.0, 2.0)])
    spec = ProblemSpec(
        pde_name="lagrangian",
        domain=domain,
        model_arch="lnn",
        backend_name="torch",
        max_epochs=1500,
        use_lbfgs_phase=False,
    )
    config = AutoOptimizer(backend, verbose=False).analyse(spec)
    # The auto-selected 5x128 network is far too large for a 1-DOF oscillator, and its
    # velocity Hessian (the "mass") can pass near zero, which blows up the acceleration
    # solve. Use a small tanh network, a stable learning rate and gradient clipping.
    layer_sizes = (2, 64, 64, 64, 1)
    config = replace(
        config,
        model=replace(config.model, layer_sizes=layer_sizes, activation="tanh", use_residual=False),
        training=replace(config.training, learning_rate=1e-3, grad_clip_norm=1.0, rar_enabled=False),
    )
    model = build_lnn(backend, layer_sizes=layer_sizes, activation="tanh")

    rng = np.random.default_rng(17)
    states = rng.uniform(-1.5, 1.5, size=(2048, 2)).astype(np.float32)
    # L = 1/2 * q_dot^2 - 1/2 * q^2 gives q_ddot = -q.
    accelerations = -states[:, :1]
    order = rng.permutation(len(states))
    train_ids, val_ids = order[256:], order[:256]
    trainer = Trainer(
        backend,
        config,
        model,
        data_points=backend.tensor(states[train_ids]),
        data_values=backend.tensor(accelerations[train_ids]),
        val_points=backend.tensor(states[val_ids]),
        val_values=backend.tensor(accelerations[val_ids]),
        log_every=250,
    )
    history = trainer.train()
    print(f"Held-out acceleration MSE: {history.val_loss[-1]:.6e}")


if __name__ == "__main__":
    main()