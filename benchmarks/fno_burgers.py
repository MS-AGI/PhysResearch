"""Benchmark FNO training on a periodic viscous-Burgers operator dataset."""
from __future__ import annotations

import argparse
import math
import time

import numpy as np

from physai.backends import get_backend
from physai.core.auto_optimizer import AutoOptimizer, DomainSpec, ProblemSpec
from physai.models.fno import build_fno
from physai.trainer import Callback, Trainer


def _burgers_pairs(samples: int = 80, grid_size: int = 128, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    x = np.arange(grid_size, dtype=np.float64) * (2.0 * math.pi / grid_size)
    dx = 2.0 * math.pi / grid_size
    rng = np.random.default_rng(seed)
    inputs = []
    targets = []

    for _ in range(samples):
        state = np.zeros_like(x)
        for mode in range(1, 5):
            phase = rng.uniform(0.0, 2.0 * math.pi)
            amplitude = rng.uniform(0.05, 0.3)
            state += amplitude * np.sin(mode * x + phase)
        inputs.append(state.copy())
        for _ in range(1000):  # t = 1.0
            first = (np.roll(state, -1) - np.roll(state, 1)) / (2.0 * dx)
            second = (np.roll(state, -1) - 2.0 * state + np.roll(state, 1)) / dx**2
            state = state + 0.001 * (-state * first + 0.08 * second)
        targets.append(state.copy())

    return (
        np.asarray(inputs, dtype=np.float32)[:, None, :],
        np.asarray(targets, dtype=np.float32)[:, None, :],
    )


def run(backend_name: str, steps: int, seed: int = 42) -> tuple[float, ...]:
    backend = (
        get_backend("torch", device="cpu")
        if backend_name == "torch"
        else get_backend(backend_name)
    )
    domain = DomainSpec(
        spatial_dims=1,
        bounds=[(0.0, 2.0 * math.pi)],
        periodic_axes=[0],
    )
    spec = ProblemSpec(
        pde_name="burgers",
        domain=domain,
        model_arch="fno",
        backend_name=backend.name,
        max_epochs=steps,
        target_loss=-1.0,
        use_lbfgs_phase=False,
        loss_strategy="fixed",
    )
    config = AutoOptimizer(backend, verbose=False, hardware="auto").analyse(spec)
    model = build_fno(
        backend,
        n_input_channels=1,
        n_output_channels=1,
        modes=(8,),
        width=32,
        n_layers=4,
        projection_channels=64,
        append_grid=False,
    )
    inputs, targets = _burgers_pairs(seed=seed)
    test_inputs, test_targets = inputs[64:], targets[64:]
    inputs, targets = inputs[:64], targets[:64]
    trainer = Trainer(
        backend,
        config,
        model,
        residual=None,
        grid_inputs=backend.tensor(inputs),
        grid_targets=backend.tensor(targets),
        callbacks=[Callback()],
        log_every=steps + 1,
    )

    started = time.perf_counter()
    history = trainer.train()
    elapsed = time.perf_counter() - started
    if len(history.total_loss) != steps or not np.isfinite(history.total_loss[-1]):
        raise RuntimeError(f"FNO Burgers benchmark did not complete {steps} finite-loss steps.")
    prediction = np.asarray(backend.to_numpy(model.forward(backend.tensor(test_inputs))))

    def rel_l2(values: np.ndarray) -> float:
        return float(np.linalg.norm(values - test_targets) / np.linalg.norm(test_targets))

    return elapsed, history.total_loss[-1], rel_l2(prediction), rel_l2(test_inputs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend",
        choices=("torch", "jax", "tensorflow", "paddle"),
        required=True,
    )
    parser.add_argument("--steps", type=int, default=3500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("--steps must be positive")

    elapsed, final_loss, test_error, identity_error = run(args.backend, args.steps, args.seed)
    if args.steps >= 3500 and test_error > 0.5 * identity_error:
        raise RuntimeError(
            f"FNO test error {test_error:.3g} is not clearly better than copying the input ({identity_error:.3g})."
        )
    print(
        f"backend={args.backend} workload=viscous-Burgers-FNO "
        f"steps={args.steps} seconds={elapsed:.3f} "
        f"steps_per_second={args.steps / elapsed:.2f} final_loss={final_loss:.6g} "
        f"test_relative_l2={test_error:.6g} identity_relative_l2={identity_error:.6g} seed={args.seed}"
    )


if __name__ == "__main__":
    main()