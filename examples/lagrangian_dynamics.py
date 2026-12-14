"""Learn a harmonic oscillator using a Lagrangian Neural Network.

Run from the repository root with:
    python examples/lagrangian_dynamics.py

Network size, learning rate, schedule, precision and training budget come from the
hardware-aware AutoOptimizer plan (examples/_common.py).
"""
import numpy as np

from _common import MAX_EPOCHS, TARGET_LOSS, auto_setup, rel_l2, report_result
from physai.core.auto_optimizer import DomainSpec, ProblemSpec
from physai.models import LNN
from physai.trainer import Trainer


class KineticPriorLNN(LNN):
    """L(q, qdot) = 1/2 |qdot|^2 + N(q, qdot).

    The kinetic term is a standard modelling assumption (mass-normalised coordinates). It makes the
    velocity Hessian ("mass") start near the identity, so the Euler-Lagrange solve for the
    acceleration is well conditioned from the first step; a plain MLP Lagrangian starts with a
    near-singular mass and the acceleration blows up. The network N only has to learn the
    potential, here -1/2 q^2.
    """

    def forward(self, x):
        d = self.dim
        return super().forward(x) + 0.5 * (x[:, d:2 * d] ** 2).sum(dim=-1, keepdim=True)


def main() -> None:
    domain = DomainSpec(spatial_dims=2, bounds=[(-2.0, 2.0), (-2.0, 2.0)])
    spec = ProblemSpec(
        pde_name="lagrangian", domain=domain, model_arch="lnn", backend_name="torch",
        target_loss=TARGET_LOSS, max_epochs=MAX_EPOCHS,
    )
    backend, config, dtype = auto_setup(spec)  # all hyper-parameters are auto
    model = KineticPriorLNN(
        backend, config.model.layer_sizes,
        activation=config.model.activation, use_residual=config.model.use_residual,
    )

    rng = np.random.default_rng(17)
    states = rng.uniform(-1.5, 1.5, size=(4096, 2)).astype(dtype)
    # L = 1/2 * q_dot^2 - 1/2 * q^2 gives q_ddot = -q.
    accelerations = -states[:, :1]
    order = rng.permutation(len(states))
    n_val = len(states) // 8
    train_ids, val_ids = order[n_val:], order[:n_val]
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
    print(f"Final training loss:       {history.total_loss[-1]:.6e}")
    print(f"Held-out acceleration MSE: {history.val_loss[-1]:.6e}")
    predicted = backend.to_numpy(model.model_fn(backend.tensor(states[val_ids])))
    report_result(
        history.total_loss[-1], rel_l2(predicted, accelerations[val_ids]),
        heldout_mse=history.val_loss[-1],
    )


if __name__ == "__main__":
    main()