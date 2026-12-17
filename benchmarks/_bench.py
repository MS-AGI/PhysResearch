"""Shared command line, timing and report line for the newer benchmarks."""
from __future__ import annotations

import argparse
import importlib
import sys
import time
from pathlib import Path


def example(name):
    """Import a module from examples/ (which also imports its _common helpers)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
    return importlib.import_module(name)


def main(workload, backend, default_steps, run):
    """Time a workload that returns a dict of result metrics.

    ``backend="numpy"`` calls ``run(steps)``. Any other value is the default of a
    ``--backend`` option and ``run(steps, backend_name)`` is called.
    """
    parser = argparse.ArgumentParser(description=workload)
    parser.add_argument("--steps", type=int, default=default_steps)
    selectable = backend != "numpy"
    if selectable:
        parser.add_argument("--backend", default=backend,
                            choices=("torch", "jax", "tensorflow", "paddle"))
    args = parser.parse_args()
    steps = args.steps
    backend = args.backend if selectable else backend
    if steps <= 0:
        parser.error("--steps must be positive")
    started = time.perf_counter()
    metrics = run(steps, backend) if selectable else run(steps)
    elapsed = time.perf_counter() - started
    if not all(abs(value) < float("inf") for value in metrics.values()):
        raise RuntimeError(f"{workload}: non-finite result {metrics}")
    results = " ".join(f"{key}={value:.6g}" for key, value in metrics.items())
    print(f"backend={backend} workload={workload} steps={steps} "
          f"seconds={elapsed:.3f} {results}")