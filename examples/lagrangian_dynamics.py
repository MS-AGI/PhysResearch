"""Learn a harmonic oscillator using a Lagrangian Neural Network.

Run from the repository root with:
    python examples/lagrangian_dynamics.py

Network size, learning rate, schedule, precision and training budget come from the
hardware-aware AutoOptimizer plan.

Plots are saved to example_outputs/lagrangian_dynamics/.
"""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from physresearch import apply_precision
from physresearch.backends import get_backend
from physresearch.core.auto_optimizer import AutoOptimizer
from physresearch.visualization import plot_loss_history, plot_solution_1d
from physresearch.core.auto_optimizer import DomainSpec, ProblemSpec
from physresearch.models import LNN
from physresearch.trainer import Trainer

TARGET_LOSS = 1e-6
MAX_EPOCHS = 2000
OUT_DIR = Path("example_outputs") / "lagrangian_dynamics"  # where the plots are written


def auto_setup(spec, backend_name="torch"):
    """Return (backend, config, numpy dtype), with AutoOptimizer planning for this machine."""
    backend = get_backend(backend_name)
    config = AutoOptimizer(backend, verbose=True, hardware="auto").analyse(spec)
    apply_precision(backend, config.training.dtype)  # before any model / point creation
    return backend, config, np.float64 if config.training.dtype == "float64" else np.float32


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
    save_figure(plot_loss_history(history)[0], "loss.png")

    q = np.linspace(-1.5, 1.5, 200, dtype=dtype)
    queries = np.column_stack([q, np.zeros_like(q)])
    accel = np.asarray(backend.to_numpy(model.model_fn(backend.tensor(queries)))).reshape(-1)
    fig, _ = plot_solution_1d(q, accel, -q, xlabel="q", ylabel="q_ddot",
                              title="Learned acceleration at q_dot = 0")
    save_figure(fig, "acceleration.png")
    report_result(
        history.total_loss[-1], rel_l2(predicted, accelerations[val_ids]),
        heldout_mse=history.val_loss[-1],
    )


if __name__ == "__main__":
    main()
