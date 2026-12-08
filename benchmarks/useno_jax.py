"""Run a sustained performance benchmark for USENO's JAX optimization path."""
from __future__ import annotations

import argparse
import time

import numpy as np

from physai.backends import get_backend
from physai.core.auto_optimizer import AutoOptimizer, DomainSpec, ProblemSpec
from physai.models.spectralpinn import build_spectral_element_trainer


def run(steps: int) -> tuple[float, float]:
    backend = get_backend("jax")
    domain = DomainSpec(
        spatial_dims=1,
        bounds=[(-1.0, 1.0)],
        time_domain=(0.0, 1.0),
    )
    spec = ProblemSpec(
        pde_name="poisson",
        domain=domain,
        model_arch="spectral_element",
        backend_name=backend.name,
        max_epochs=steps,
        target_loss=-1.0,
        use_lbfgs_phase=False,
        loss_strategy="fixed",
    )
    config = AutoOptimizer(backend, verbose=False).analyse(spec)
    model, trainer = build_spectral_element_trainer(
        config,
        dim_coeffs=[{2: 1.0}],
        backend=backend,
    )
    del model
    times = backend.tensor(np.linspace(0.0, 1.0, 16, dtype=np.float32)[:, None])

    started = time.perf_counter()
    metrics = None
    for _ in range(steps):
        metrics = trainer.train_step(times, nonlinear_fn=None)
    elapsed = time.perf_counter() - started
    if metrics is None or not np.isfinite(metrics["loss_total"]):
        raise RuntimeError(f"USENO JAX benchmark did not complete {steps} finite-loss steps.")
    return elapsed, metrics["loss_total"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=3500)
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("--steps must be positive")

    elapsed, final_loss = run(args.steps)
    print(
        f"backend=jax workload=USENO-spectral-element-step "
        f"steps={args.steps} seconds={elapsed:.3f} "
        f"steps_per_second={args.steps / elapsed:.2f} final_loss={final_loss:.6g}"
    )


if __name__ == "__main__":
    main()
