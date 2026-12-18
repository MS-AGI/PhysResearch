# Performance benchmarks

The manually triggered [Benchmarks workflow](https://github.com/MS-AGI/PhysAI/blob/main/.github/workflows/benchmark.yml)
runs every script below. It runs independent jobs in parallel on CPU
GitHub-hosted runners and reports per-job runtime; timings include Python
startup and model setup but exclude dependency installation.

| Script | Model and backend | Benchmark setup |
| --- | --- | --- |
| [`fno_burgers.py`](https://github.com/MS-AGI/PhysAI/blob/main/benchmarks/fno_burgers.py) | FNO on Torch, JAX, TensorFlow, and Paddle | Same 64-sample periodic viscous-Burgers dataset on 128 grid points; targets use five explicit time steps. Each backend trains for 3,500 updates. |
| [`useno_jax.py`](https://github.com/MS-AGI/PhysAI/blob/main/benchmarks/useno_jax.py) | USENO on JAX | 3,500 optimization updates for the current spectral-element implementation. |
| [`deep_ritz_poisson.py`](https://github.com/MS-AGI/PhysAI/blob/main/benchmarks/deep_ritz_poisson.py) | Deep Ritz on Torch | 3,500 updates for the manufactured solution of `-Delta u = 2*pi^2 sin(pi*x) sin(pi*y)` on the unit square with zero Dirichlet data. Reports relative L2 error on an evaluation grid. |
| [`hamiltonian_oscillator.py`](https://github.com/MS-AGI/PhysAI/blob/main/benchmarks/hamiltonian_oscillator.py) | HNN and SympNet on Torch | 3,500 updates for each model on the one-dimensional harmonic oscillator; reports held-out HNN loss and the SympNet symplectic residual. |
| [`gnn_diffusion.py`](https://github.com/MS-AGI/PhysAI/blob/main/benchmarks/gnn_diffusion.py) | GNN on Torch | 200 epochs of graph diffusion; rollout MSE and relative L2 on a held-out trajectory. |
| [`deeponet_operator.py`](https://github.com/MS-AGI/PhysAI/blob/main/benchmarks/deeponet_operator.py) | DeepONet on Torch | 3,500 updates; relative L2 on unseen input functions. |
| [`gravitational_waves.py`](https://github.com/MS-AGI/PhysAI/blob/main/benchmarks/gravitational_waves.py) | PINN on Torch, tensor notation | 3,500 updates of linearized gravitational waves written with abstract indices on a symmetric `h_{mu nu}` (Cadabra, `field-theory` extra); relative L2 against the exact plane wave. |
| [`integro_pinn.py`](https://github.com/MS-AGI/PhysAI/blob/main/benchmarks/integro_pinn.py) | PINN on Torch | 3,500 updates of a Volterra integro-differential equation; relative L2 against `cos t`. |
| [`ide_classical.py`](https://github.com/MS-AGI/PhysAI/blob/main/benchmarks/ide_classical.py) | NumPy/SciPy | Maximum error of the Volterra and Fredholm solvers against exact solutions. |
| [`knn_graph_build.py`](https://github.com/MS-AGI/PhysAI/blob/main/benchmarks/knn_graph_build.py) | NumPy | 20 builds of a 2,000-node, 8-neighbour graph with edge features. |

The GNN, DeepONet, integro PINN and gravitational-wave scripts take `--backend torch|jax|tensorflow|paddle`
(default `torch`). The six newer scripts have no recorded results yet; the gravitational-wave script
needs `pip install "physai[field-theory]"`.

The Burgers workload uses FNO, which the PDE registry recommends for operator
learning.

USENO's current objective does not include the time derivative or initial
condition required to claim that it solves transient Burgers. Its workload is
therefore identified as an optimization benchmark, not a Burgers PDE result.
The PINN backend training matrix is intentionally omitted because
[test_pde_everything.py](https://github.com/MS-AGI/PhysAI/blob/main/tests/test_pde_everything.py) already provides
broad multi-backend training coverage.

Every job has a five-hour workload limit and leaves a log and JSON result
artifact. A final report distinguishes passed, failed, timed-out, interrupted,
and missing results; missing records indicate setup failure or a runner ending
before the artifact could be uploaded. The 11 examples are run separately by
the [Examples workflow](https://github.com/MS-AGI/PhysAI/blob/main/.github/workflows/example.yml), capped at 3,000
epochs each.

To install the dependencies and run all ten workloads one after another from
the repository root:

```bash
python benchmarks/run_sequential.py
```

The sequential runner installs the base Torch dependency and the JAX extra
needed by its fixed benchmark configurations (install `field-theory` too for the
gravitational-wave script). It runs the FNO/Torch, USENO/JAX,
Deep Ritz/Torch, and Hamiltonian/Torch configurations, then the GNN, DeepONet,
integro PINN, classical solver, kNN graph and gravitational-wave scripts. The workflow
additionally runs FNO on TensorFlow and Paddle. Logs and a checkpointed
`report.json` are written under `benchmark-results/`; each workload's status is
saved before and after execution so completed work remains visible if a later
run is interrupted.

## Recorded sequential run

The run completed on 2026-12-07 at 17:44 UTC. Dependency installation passed,
and all four workloads completed with status `passed` at 3,500 updates each.
The table gives the workload timing printed in each log and the enclosing
workload duration recorded in `report.json`; they differ because the report
also includes process startup and shutdown.

| Workload | Log time / report duration | Throughput | Logged result |
| --- | ---: | ---: | --- |
| FNO Burgers / Torch | 127.269 s / 131.062 s | 27.50 updates/s | Final loss `3.36206e-06` |
| USENO optimization / JAX (test run) | 818.870 s / 825.098 s | 4.27 updates/s | Final loss `253.728` |
| Deep Ritz Poisson / Torch (test run) | 105.938 s / 109.687 s | 33.04 updates/s | Final energy `-2.85269`; relative L2 error `0.145868` |
| HNN / Torch | 43.937 s (in the combined workload) | 79.66 updates/s | Validation loss `7.76721e-06` |
| SympNet / Torch | 18.370 s (in the combined workload) | 190.53 updates/s | Symplectic residual `1.88393e-05` |

The Deep Ritz/Poisson entry was a test run, not formal
performance baselines. The USENO loss looks spiked, however, its loss is summed instead of mean/mse/weighted, so the actual average loss is orders of magnitude lesser than 253.728 (approximated to be around 253 x 10^-15). The original `report.json`, dependency-install log, and all four workload JSON/log pairs are
preserved in the
[recorded run folder](https://github.com/MS-AGI/PhysAI/tree/main/benchmark-results/sequential-2026-12-07-python-3.14/).

The combined Hamiltonian workload's report duration was 66.154 s. The run
artifacts identify Python 3.14; this is not the Python 3.13 GitHub Actions
environment. Hardware details are not fully recorded, so these timings are a
single-run reference, not a cross-machine performance claim. The USENO result
remains an optimization benchmark, not evidence that it solves transient
Burgers.