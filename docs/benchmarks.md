# Performance benchmarks

The manually triggered [Benchmarks workflow](https://github.com/MS-AGI/PhysResearch/blob/main/.github/workflows/benchmark.yml)
runs every script below. It runs independent jobs in parallel on CPU
GitHub-hosted runners and reports per-job runtime; timings include Python
startup and model setup but exclude dependency installation.

| Script | Model and backend | Benchmark setup |
| --- | --- | --- |
| [`fno_burgers.py`](https://github.com/MS-AGI/PhysResearch/blob/main/benchmarks/fno_burgers.py) | FNO on Torch, JAX, TensorFlow, and Paddle | Same 64-sample periodic viscous-Burgers dataset on 128 grid points; targets use five explicit time steps. Each backend trains for 3,500 updates. |
| [`useno_jax.py`](https://github.com/MS-AGI/PhysResearch/blob/main/benchmarks/useno_jax.py) | USENO on JAX | 3,500 optimization updates for the current spectral-element implementation. |
| [`deep_ritz_poisson.py`](https://github.com/MS-AGI/PhysResearch/blob/main/benchmarks/deep_ritz_poisson.py) | Deep Ritz on Torch | 3,500 updates for the manufactured solution of `-Delta u = 2*pi^2 sin(pi*x) sin(pi*y)` on the unit square with zero Dirichlet data. Reports relative L2 error on an evaluation grid. |
| [`hamiltonian_oscillator.py`](https://github.com/MS-AGI/PhysResearch/blob/main/benchmarks/hamiltonian_oscillator.py) | HNN and SympNet on Torch | 3,500 updates for each model on the one-dimensional harmonic oscillator; reports held-out HNN loss and the SympNet symplectic residual. |
| [`gnn_diffusion.py`](https://github.com/MS-AGI/PhysResearch/blob/main/benchmarks/gnn_diffusion.py) | GNN on Torch | 200 epochs of graph diffusion; rollout MSE and relative L2 on a held-out trajectory. |
| [`deeponet_operator.py`](https://github.com/MS-AGI/PhysResearch/blob/main/benchmarks/deeponet_operator.py) | DeepONet on Torch | 3,500 updates; relative L2 on unseen input functions. |
| [`gravitational_waves.py`](https://github.com/MS-AGI/PhysResearch/blob/main/benchmarks/gravitational_waves.py) | PINN on Torch, tensor notation | 3,500 updates of linearized gravitational waves written with abstract indices on a symmetric `h_{mu nu}` (Cadabra, `field-theory` extra); relative L2 against the exact plane wave. |
| [`integro_pinn.py`](https://github.com/MS-AGI/PhysResearch/blob/main/benchmarks/integro_pinn.py) | PINN on Torch | 3,500 updates of a Volterra integro-differential equation; relative L2 against `cos t`. |
| [`poisson_2d.py`](https://github.com/MS-AGI/PhysResearch/blob/main/benchmarks/poisson_2d.py) | PINN on Torch | 3,500 updates of the 2-D Poisson problem; relative L2 against the exact solution. |
| [`maxwell_cavity.py`](https://github.com/MS-AGI/PhysResearch/blob/main/benchmarks/maxwell_cavity.py) | PINN on Torch | 3,500 updates of the built-in `maxwell_tm` cavity mode; relative L2 of `Ez, Bx, By`. |
| [`maxwell_conducting.py`](https://github.com/MS-AGI/PhysResearch/blob/main/benchmarks/maxwell_conducting.py) | PINN on Torch | 3,500 updates of `maxwell_1d` with conductivity; relative L2 of `Ey, Bz`. |
| [`maxwell_electrostatic.py`](https://github.com/MS-AGI/PhysResearch/blob/main/benchmarks/maxwell_electrostatic.py) | PINN on Torch | 3,500 updates of `maxwell_electrostatic`; relative L2 of `E`. |
| [`experiment_peak_fit.py`](https://github.com/MS-AGI/PhysResearch/blob/main/benchmarks/experiment_peak_fit.py) | NumPy/SciPy | `experiment`: fit two noisy peaks. |
| [`uq_decay_fit.py`](https://github.com/MS-AGI/PhysResearch/blob/main/benchmarks/uq_decay_fit.py) | NumPy/SciPy | `uq`: Fisher, profile likelihood and MCMC. |
| [`units_pipe_flow.py`](https://github.com/MS-AGI/PhysResearch/blob/main/benchmarks/units_pipe_flow.py) | NumPy/SciPy | `units`: conversion, Reynolds number, Buckingham pi. |
| [`domains_quantum_orbit.py`](https://github.com/MS-AGI/PhysResearch/blob/main/benchmarks/domains_quantum_orbit.py) | NumPy/SciPy | `domains`: exact diagonalisation and symplectic orbit. |
| [`experiment_periodogram.py`](https://github.com/MS-AGI/PhysResearch/blob/main/benchmarks/experiment_periodogram.py) | NumPy/SciPy | `experiment`: Lomb-Scargle period search. |
| [`uq_bootstrap_line.py`](https://github.com/MS-AGI/PhysResearch/blob/main/benchmarks/uq_bootstrap_line.py) | NumPy/SciPy | `uq`: bootstrap against Fisher errors. |
| [`domains_ising.py`](https://github.com/MS-AGI/PhysResearch/blob/main/benchmarks/domains_ising.py) | NumPy/SciPy | `domains`: statistical mechanics against Onsager's result. |
| [`domains_star_optics.py`](https://github.com/MS-AGI/PhysResearch/blob/main/benchmarks/domains_star_optics.py) | NumPy/SciPy | `domains`: cosmology and optics checks. |
| [`ide_classical.py`](https://github.com/MS-AGI/PhysResearch/blob/main/benchmarks/ide_classical.py) | NumPy/SciPy | Maximum error of the Volterra and Fredholm solvers against exact solutions. |
| [`knn_graph_build.py`](https://github.com/MS-AGI/PhysResearch/blob/main/benchmarks/knn_graph_build.py) | NumPy | 20 builds of a 2,000-node, 8-neighbour graph with edge features. |

The GNN, DeepONet, integro PINN, gravitational-wave, Poisson and three Maxwell scripts take `--backend torch|jax|tensorflow|paddle`
(default `torch`). The eighteen newer scripts have no recorded results yet; the gravitational-wave script
needs `pip install "physresearch[field-theory]"`.

The Burgers workload uses FNO, which the PDE registry recommends for operator
learning.

USENO's current objective does not include the time derivative or initial
condition required to claim that it solves transient Burgers. Its workload is
therefore identified as an optimization benchmark, not a Burgers PDE result.
The PINN backend training matrix is intentionally omitted because
[test_pde_everything.py](https://github.com/MS-AGI/PhysResearch/blob/main/tests/test_pde_everything.py) already provides
broad multi-backend training coverage.

Every job has a five-hour workload limit and leaves a log and JSON result
artifact. A final report distinguishes passed, failed, timed-out, interrupted,
and missing results; missing records indicate setup failure or a runner ending
before the artifact could be uploaded. The 27 examples are run separately by
the [Examples workflow](https://github.com/MS-AGI/PhysResearch/blob/main/.github/workflows/example.yml), capped at 3,000
epochs each.

To install the dependencies and run all twenty-two workloads one after another from
the repository root:

```bash
python benchmarks/run_sequential.py
```

The sequential runner installs the base Torch dependency and the JAX extra
needed by its fixed benchmark configurations (install `field-theory` too for the
gravitational-wave script). It runs the FNO/Torch, USENO/JAX,
Deep Ritz/Torch, and Hamiltonian/Torch configurations, then the GNN, DeepONet,
integro PINN, classical solver, kNN graph, gravitational-wave, Poisson, Maxwell, experiment, uq, units and domains scripts. The workflow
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

| Workload | Backend | Steps | Log time / report duration | Rel L2 / Err | Start Loss | Loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| FNO Burgers / Torch (`fno-burgers-torch`) | torch | 3500 | 67.686 s / 78.997 s | `0.0134856` | — | `3.00153e-06` |
| USENO optimization / JAX (`useno-jax`) | jax | 3500 | 1073.224 s / 1080.883 s | — | `6.38909e+06` | `79.6562` (best; final `6077.48`) |
| Deep Ritz Poisson / Torch (`deep-ritz-poisson`) | torch | 3500 | 98.448 s / 104.155 s | `0.00306012` | `-2.7189e-01` | `-2.467` (energy; exact `-2.4674`) |
| HNN (`hamiltonian-oscillator`) | torch | 3500 | 45.985 s (533.696 s combined) | — | `7.3037e-01` | `6.16191e-06` (val) |
| SympNet (`hamiltonian-oscillator`) | torch | 3500 | 481.585 s (533.696 s combined) | `0.0181718` | `2.209e-02` (ep. 1) | `4.43522e-05` (symp. res.) |
| GNN graph diffusion / Torch (`gnn-diffusion`) | torch | 200 | 39.263 s / 40.390 s | `0.0448184` | — | `0.000448481` (MSE) |
| DeepONet antiderivative / Torch (`deeponet-antiderivative`) | torch | 3500 | 25.108 s / 26.319 s | `0.0280943` | `2.7900e-01` | `9.83793e-05` |
| Volterra IDE PINN / Torch (`integro-pinn`) | torch | 3500 | 35.791 s / 36.897 s | `0.000138075` | `1.2061e+00` | `9.48597e-06` |
| Classical IDE solvers / NumPy (`ide-classical`) | numpy | 800 | 0.240 s / 4.427 s | `2.13246e-06` / `6.66134e-16` | — | — |
| kNN graph build / NumPy (`knn-graph-build`) | numpy | 20 | 7.562 s / 11.588 s | — | — | — |
| Periodogram of uneven samples / NumPy (`experiment-periodogram`) | numpy | 20 | 3.586 s / 4.377 s | `0.000682773` | — | — |
| Bootstrap line fit / NumPy (`uq-bootstrap`) | numpy | 2000 | 4.729 s / 5.528 s | `0.0134025` | — | — |
| 2-D Ising Monte Carlo / NumPy (`domains-ising`) | numpy | 5000 | 14.596 s / 15.397 s | `0.00547937` | — | `-0.812831` (energy) |
| Polytrope and thin film / NumPy (`domains-star-optics`) | numpy | 3 | 3.395 s / 4.227 s | `7.8171e-14` | — | — |
| Experiment peak fitting / NumPy (`experiment-peaks`) | numpy | 5 | 3.356 s / 4.125 s | `0.000473711` | — | `1.01886` (red. χ²) |
| Uncertainty of a decay fit / NumPy (`uq-decay`) | numpy | 4000 | 5.886 s / 6.635 s | `0.00694953` | — | — |
| Units and dimensionless numbers / NumPy (`units-pipe`) | numpy | 200 | 3.508 s / 4.277 s | `0` | — | — |
| Quantum spins and Kepler orbit / NumPy (`domains-quantum-orbit`) | numpy | 20000 | 4.810 s / 5.583 s | `7.40149e-16` / `2.78606e-12` | — | — |
| Gravitational waves / Torch (`gravitational-waves`) | torch | 3500 | 1597.386 s / 1599.070 s | `0.00517483` | `1.0033e+00` | `0.000201477` |
| Poisson 2-D PINN / Torch (`poisson-2d`) | torch | 3500 | 80.555 s / 81.675 s | `0.000280873` | `9.8548e+01` | `0.000190411` |
| Maxwell TM cavity PINN / Torch (`maxwell-cavity`) | torch | 3500 | 67.231 s / 68.495 s | `0.0140385` | `4.2358e-02` | `0.000531143` |
| Maxwell conducting PINN / Torch (`maxwell-conducting`) | torch | 3500 | 48.873 s / 50.013 s | `0.0104184` | `8.3995e-02` | `0.000459467` |
| Maxwell electrostatic PINN / Torch (`maxwell-electrostatic`) | torch | 3500 | 48.921 s / 50.060 s | `0.000118643` | `4.4132e+01` | `0.000105013` |

For USENO, `best_loss=79.6562` (`final_loss=6077.48`, down from `initial_loss=6.38909e+06`) is the unnormalized sum of 4 batch-averaged squared L2 CP norm terms (2 PDE elements with `Total_Rank=20`, `n_modes=9`, plus 1 continuity and 1 flux term with `Total_Rank=8`, `n_modes=1`) — `19.914` per term at the best step. The updated `report.json`, dependency-install log, and all 22 workload JSON/log pairs(along with report.json) are preserved in the [recorded run folder](https://github.com/MS-AGI/PhysResearch/tree/main/benchmark-results/run-20261221-172923-000287/).