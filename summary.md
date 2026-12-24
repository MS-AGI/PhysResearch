```
PhysResearch scheduled test run
Scope:      everything except test_pde_everything.py
Result:     PASSED
Totals:     4682 tests, 0 failed, 0 errors, 87 skipped
Repository: MS-AGI/PhysResearch-Internal
Commit:     4d361391b895c3bb56a025e21c7347bf41d8b321
Run:        https://github.com/MS-AGI/PhysResearch-Internal/actions/runs/51110928065

Per-shard logs and JUnit XML are in the run's Artifacts.
```
### Combined coverage (13 shards)
| Name                                       |    Stmts |     Miss |   Cover |
|------------------------------------------- | -------: | -------: | ------: |
| src/PhysResearch/\_\_init\_\_.py                 |       24 |        2 |     92% |
| src/PhysResearch/\_rng.py                        |        9 |        0 |    100% |
| src/PhysResearch/backends/\_\_init\_\_.py        |       34 |        8 |     76% |
| src/PhysResearch/backends/\_forward\_ad.py       |       28 |        1 |     96% |
| src/PhysResearch/backends/base.py                |      112 |        3 |     97% |
| src/PhysResearch/backends/jax\_backend.py        |      274 |       27 |     90% |
| src/PhysResearch/backends/paddle\_backend.py     |      294 |       16 |     95% |
| src/PhysResearch/backends/tensorflow\_backend.py |      387 |       33 |     91% |
| src/PhysResearch/backends/torch\_backend.py      |      263 |       47 |     82% |
| src/PhysResearch/chat\_setup.py                  |      141 |       59 |     58% |
| src/PhysResearch/core/\_\_init\_\_.py            |       12 |        0 |    100% |
| src/PhysResearch/core/\_tensor\_parser.py        |      473 |       97 |     79% |
| src/PhysResearch/core/auto\_optimizer.py         |      622 |       59 |     91% |
| src/PhysResearch/core/discover\_ode.py           |      177 |       14 |     92% |
| src/PhysResearch/core/discovery.py               |      749 |       52 |     93% |
| src/PhysResearch/core/inverse.py                 |      445 |       68 |     85% |
| src/PhysResearch/core/latex\_pde.py              |      438 |       87 |     80% |
| src/PhysResearch/core/losses.py                  |      364 |       30 |     92% |
| src/PhysResearch/core/pde\_residual.py           |     1478 |       70 |     95% |
| src/PhysResearch/core/tensor\_calculus.py        |     1360 |      193 |     86% |
| src/PhysResearch/dashboard/\_\_init\_\_.py       |        2 |        0 |    100% |
| src/PhysResearch/dashboard/live.py               |      294 |       59 |     80% |
| src/PhysResearch/domains/\_\_init\_\_.py         |       13 |        2 |     85% |
| src/PhysResearch/domains/angular\_momentum.py    |      283 |       39 |     86% |
| src/PhysResearch/domains/condensed.py            |      168 |        0 |    100% |
| src/PhysResearch/domains/cosmology.py            |      185 |        0 |    100% |
| src/PhysResearch/domains/eigenvalues.py          |      909 |      142 |     84% |
| src/PhysResearch/domains/eqs\_from\_tfposa.py    |      419 |       30 |     93% |
| src/PhysResearch/domains/fluids\_plasma.py       |      349 |       27 |     92% |
| src/PhysResearch/domains/nbody.py                |      223 |        0 |    100% |
| src/PhysResearch/domains/optics.py               |      115 |        0 |    100% |
| src/PhysResearch/domains/particle.py             |      206 |        0 |    100% |
| src/PhysResearch/domains/qft.py                  |      449 |       10 |     98% |
| src/PhysResearch/domains/quantum.py              |      478 |      194 |     59% |
| src/PhysResearch/domains/spectral.py             |      475 |      147 |     69% |
| src/PhysResearch/domains/statsmech.py            |      375 |        0 |    100% |
| src/PhysResearch/domains/stochastic.py           |      154 |        0 |    100% |
| src/PhysResearch/experiment/\_\_init\_\_.py      |        8 |        0 |    100% |
| src/PhysResearch/experiment/design.py            |      273 |       16 |     94% |
| src/PhysResearch/experiment/fitting.py           |      491 |       54 |     89% |
| src/PhysResearch/experiment/io.py                |      855 |      117 |     86% |
| src/PhysResearch/experiment/lineshapes.py        |      171 |        5 |     97% |
| src/PhysResearch/experiment/preprocess.py        |      483 |       37 |     92% |
| src/PhysResearch/experiment/signals.py           |      385 |       37 |     90% |
| src/PhysResearch/geometry.py                     |      664 |      130 |     80% |
| src/PhysResearch/hardware.py                     |      729 |      280 |     62% |
| src/PhysResearch/integro/\_\_init\_\_.py         |        8 |        0 |    100% |
| src/PhysResearch/integro/classical.py            |      126 |       18 |     86% |
| src/PhysResearch/integro/deep\_ritz\_nonlocal.py |       27 |        5 |     81% |
| src/PhysResearch/integro/dynamics.py             |       61 |       12 |     80% |
| src/PhysResearch/integro/grid.py                 |       78 |       19 |     76% |
| src/PhysResearch/integro/operators.py            |       37 |        1 |     97% |
| src/PhysResearch/integro/quadrature.py           |       66 |        2 |     97% |
| src/PhysResearch/integro/residual.py             |       53 |        3 |     94% |
| src/PhysResearch/models/\_\_init\_\_.py          |       11 |        0 |    100% |
| src/PhysResearch/models/deep\_ritz.py            |      328 |       83 |     75% |
| src/PhysResearch/models/deeponet.py              |      160 |       11 |     93% |
| src/PhysResearch/models/fno.py                   |      328 |       16 |     95% |
| src/PhysResearch/models/gnn.py                   |      450 |      113 |     75% |
| src/PhysResearch/models/hnn.py                   |       81 |       19 |     77% |
| src/PhysResearch/models/lnn.py                   |      164 |       29 |     82% |
| src/PhysResearch/models/pinn.py                  |      107 |        2 |     98% |
| src/PhysResearch/models/spectral\_element.py     |      347 |       25 |     93% |
| src/PhysResearch/models/spectralpinn.py          |      106 |        4 |     96% |
| src/PhysResearch/models/sympnet.py               |      433 |       80 |     82% |
| src/PhysResearch/numerics/\_\_init\_\_.py        |        6 |        1 |     83% |
| src/PhysResearch/numerics/analysis.py            |      413 |      151 |     63% |
| src/PhysResearch/numerics/solvers.py             |      812 |      337 |     58% |
| src/PhysResearch/setup\_notice.py                |       60 |       35 |     42% |
| src/PhysResearch/simulator.py                    |     1824 |      307 |     83% |
| src/PhysResearch/solver\_setup.py                |      142 |       48 |     66% |
| src/PhysResearch/solvers/\_\_init\_\_.py         |        5 |        0 |    100% |
| src/PhysResearch/solvers/auto\_solver.py         |      885 |      365 |     59% |
| src/PhysResearch/solvers/solver.py               |      803 |      374 |     53% |
| src/PhysResearch/trainer.py                      |     1389 |      284 |     80% |
| src/PhysResearch/units/\_\_init\_\_.py           |       10 |        0 |    100% |
| src/PhysResearch/units/constants.py              |       79 |        0 |    100% |
| src/PhysResearch/units/dimcheck.py               |      319 |       45 |     86% |
| src/PhysResearch/units/dimensions.py             |       87 |        0 |    100% |
| src/PhysResearch/units/library.py                |       43 |        0 |    100% |
| src/PhysResearch/units/nondim.py                 |      367 |       22 |     94% |
| src/PhysResearch/units/quantity.py               |      142 |        1 |     99% |
| src/PhysResearch/units/registry.py               |      181 |        1 |     99% |
| src/PhysResearch/units/systems.py                |      150 |        8 |     95% |
| src/PhysResearch/uq/\_\_init\_\_.py              |       10 |        0 |    100% |
| src/PhysResearch/uq/\_problem.py                 |      226 |       34 |     85% |
| src/PhysResearch/uq/bootstrap.py                 |       48 |        7 |     85% |
| src/PhysResearch/uq/fisher.py                    |       80 |        9 |     89% |
| src/PhysResearch/uq/mcmc.py                      |      116 |        9 |     92% |
| src/PhysResearch/uq/plots.py                     |       34 |       27 |     21% |
| src/PhysResearch/uq/priors.py                    |      127 |       32 |     75% |
| src/PhysResearch/uq/profile.py                   |      141 |       34 |     76% |
| src/PhysResearch/uq/propagate.py                 |       46 |        4 |     91% |
| src/PhysResearch/uq/results.py                   |      118 |       55 |     53% |
| src/PhysResearch/utils.py                        |      470 |       14 |     97% |
| src/PhysResearch/verification/\_\_init\_\_.py    |        5 |        0 |    100% |
| src/PhysResearch/verification/\_grid.py          |      109 |       12 |     89% |
| src/PhysResearch/verification/conservation.py    |      173 |       12 |     93% |
| src/PhysResearch/verification/constraints.py     |      192 |       12 |     94% |
| src/PhysResearch/verification/symmetry.py        |      315 |       17 |     95% |
| src/PhysResearch/visualization.py                |      295 |        9 |     97% |
| src/PhysResearch/visualization\_nd.py            |      303 |       20 |     93% |
| src/PhysResearch/workbench\_local.py             |       57 |       30 |     47% |
| **TOTAL**                                  | **30393** | **4950** | **84%** |

Never ran in any job: 3 (0 unexpected)
