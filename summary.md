```
PhysAI scheduled test run
Scope:      everything except test_pde_everything.py
Result:     PASSED
Totals:     4682 tests, 0 failed, 0 errors, 87 skipped
Repository: MS-AGI/PhysAI-Internal
Commit:     4d361391b895c3bb56a025e21c7347bf41d8b321
Run:        https://github.com/MS-AGI/PhysAI-Internal/actions/runs/51110928065

Per-shard logs and JUnit XML are in the run's Artifacts.
```
### Combined coverage (13 shards)
| Name                                       |    Stmts |     Miss |   Cover |
|------------------------------------------- | -------: | -------: | ------: |
| src/physai/\_\_init\_\_.py                 |       24 |        2 |     92% |
| src/physai/\_rng.py                        |        9 |        0 |    100% |
| src/physai/backends/\_\_init\_\_.py        |       34 |        8 |     76% |
| src/physai/backends/\_forward\_ad.py       |       28 |        1 |     96% |
| src/physai/backends/base.py                |      112 |        3 |     97% |
| src/physai/backends/jax\_backend.py        |      274 |       27 |     90% |
| src/physai/backends/paddle\_backend.py     |      294 |       16 |     95% |
| src/physai/backends/tensorflow\_backend.py |      387 |       33 |     91% |
| src/physai/backends/torch\_backend.py      |      263 |       47 |     82% |
| src/physai/chat\_setup.py                  |      141 |       59 |     58% |
| src/physai/core/\_\_init\_\_.py            |       12 |        0 |    100% |
| src/physai/core/\_tensor\_parser.py        |      473 |       97 |     79% |
| src/physai/core/auto\_optimizer.py         |      622 |       59 |     91% |
| src/physai/core/discover\_ode.py           |      177 |       14 |     92% |
| src/physai/core/discovery.py               |      749 |       52 |     93% |
| src/physai/core/inverse.py                 |      445 |       68 |     85% |
| src/physai/core/latex\_pde.py              |      438 |       87 |     80% |
| src/physai/core/losses.py                  |      364 |       30 |     92% |
| src/physai/core/pde\_residual.py           |     1478 |       70 |     95% |
| src/physai/core/tensor\_calculus.py        |     1360 |      193 |     86% |
| src/physai/dashboard/\_\_init\_\_.py       |        2 |        0 |    100% |
| src/physai/dashboard/live.py               |      294 |       59 |     80% |
| src/physai/domains/\_\_init\_\_.py         |       13 |        2 |     85% |
| src/physai/domains/angular\_momentum.py    |      283 |       39 |     86% |
| src/physai/domains/condensed.py            |      168 |        0 |    100% |
| src/physai/domains/cosmology.py            |      185 |        0 |    100% |
| src/physai/domains/eigenvalues.py          |      909 |      142 |     84% |
| src/physai/domains/eqs\_from\_tfposa.py    |      419 |       30 |     93% |
| src/physai/domains/fluids\_plasma.py       |      349 |       27 |     92% |
| src/physai/domains/nbody.py                |      223 |        0 |    100% |
| src/physai/domains/optics.py               |      115 |        0 |    100% |
| src/physai/domains/particle.py             |      206 |        0 |    100% |
| src/physai/domains/qft.py                  |      449 |       10 |     98% |
| src/physai/domains/quantum.py              |      478 |      194 |     59% |
| src/physai/domains/spectral.py             |      475 |      147 |     69% |
| src/physai/domains/statsmech.py            |      375 |        0 |    100% |
| src/physai/domains/stochastic.py           |      154 |        0 |    100% |
| src/physai/experiment/\_\_init\_\_.py      |        8 |        0 |    100% |
| src/physai/experiment/design.py            |      273 |       16 |     94% |
| src/physai/experiment/fitting.py           |      491 |       54 |     89% |
| src/physai/experiment/io.py                |      855 |      117 |     86% |
| src/physai/experiment/lineshapes.py        |      171 |        5 |     97% |
| src/physai/experiment/preprocess.py        |      483 |       37 |     92% |
| src/physai/experiment/signals.py           |      385 |       37 |     90% |
| src/physai/geometry.py                     |      664 |      130 |     80% |
| src/physai/hardware.py                     |      729 |      280 |     62% |
| src/physai/integro/\_\_init\_\_.py         |        8 |        0 |    100% |
| src/physai/integro/classical.py            |      126 |       18 |     86% |
| src/physai/integro/deep\_ritz\_nonlocal.py |       27 |        5 |     81% |
| src/physai/integro/dynamics.py             |       61 |       12 |     80% |
| src/physai/integro/grid.py                 |       78 |       19 |     76% |
| src/physai/integro/operators.py            |       37 |        1 |     97% |
| src/physai/integro/quadrature.py           |       66 |        2 |     97% |
| src/physai/integro/residual.py             |       53 |        3 |     94% |
| src/physai/models/\_\_init\_\_.py          |       11 |        0 |    100% |
| src/physai/models/deep\_ritz.py            |      328 |       83 |     75% |
| src/physai/models/deeponet.py              |      160 |       11 |     93% |
| src/physai/models/fno.py                   |      328 |       16 |     95% |
| src/physai/models/gnn.py                   |      450 |      113 |     75% |
| src/physai/models/hnn.py                   |       81 |       19 |     77% |
| src/physai/models/lnn.py                   |      164 |       29 |     82% |
| src/physai/models/pinn.py                  |      107 |        2 |     98% |
| src/physai/models/spectral\_element.py     |      347 |       25 |     93% |
| src/physai/models/spectralpinn.py          |      106 |        4 |     96% |
| src/physai/models/sympnet.py               |      433 |       80 |     82% |
| src/physai/numerics/\_\_init\_\_.py        |        6 |        1 |     83% |
| src/physai/numerics/analysis.py            |      413 |      151 |     63% |
| src/physai/numerics/solvers.py             |      812 |      337 |     58% |
| src/physai/setup\_notice.py                |       60 |       35 |     42% |
| src/physai/simulator.py                    |     1824 |      307 |     83% |
| src/physai/solver\_setup.py                |      142 |       48 |     66% |
| src/physai/solvers/\_\_init\_\_.py         |        5 |        0 |    100% |
| src/physai/solvers/auto\_solver.py         |      885 |      365 |     59% |
| src/physai/solvers/solver.py               |      803 |      374 |     53% |
| src/physai/trainer.py                      |     1389 |      284 |     80% |
| src/physai/units/\_\_init\_\_.py           |       10 |        0 |    100% |
| src/physai/units/constants.py              |       79 |        0 |    100% |
| src/physai/units/dimcheck.py               |      319 |       45 |     86% |
| src/physai/units/dimensions.py             |       87 |        0 |    100% |
| src/physai/units/library.py                |       43 |        0 |    100% |
| src/physai/units/nondim.py                 |      367 |       22 |     94% |
| src/physai/units/quantity.py               |      142 |        1 |     99% |
| src/physai/units/registry.py               |      181 |        1 |     99% |
| src/physai/units/systems.py                |      150 |        8 |     95% |
| src/physai/uq/\_\_init\_\_.py              |       10 |        0 |    100% |
| src/physai/uq/\_problem.py                 |      226 |       34 |     85% |
| src/physai/uq/bootstrap.py                 |       48 |        7 |     85% |
| src/physai/uq/fisher.py                    |       80 |        9 |     89% |
| src/physai/uq/mcmc.py                      |      116 |        9 |     92% |
| src/physai/uq/plots.py                     |       34 |       27 |     21% |
| src/physai/uq/priors.py                    |      127 |       32 |     75% |
| src/physai/uq/profile.py                   |      141 |       34 |     76% |
| src/physai/uq/propagate.py                 |       46 |        4 |     91% |
| src/physai/uq/results.py                   |      118 |       55 |     53% |
| src/physai/utils.py                        |      470 |       14 |     97% |
| src/physai/verification/\_\_init\_\_.py    |        5 |        0 |    100% |
| src/physai/verification/\_grid.py          |      109 |       12 |     89% |
| src/physai/verification/conservation.py    |      173 |       12 |     93% |
| src/physai/verification/constraints.py     |      192 |       12 |     94% |
| src/physai/verification/symmetry.py        |      315 |       17 |     95% |
| src/physai/visualization.py                |      295 |        9 |     97% |
| src/physai/visualization\_nd.py            |      303 |       20 |     93% |
| src/physai/workbench\_local.py             |       57 |       30 |     47% |
| **TOTAL**                                  | **30393** | **4950** | **84%** |

Never ran in any job: 3 (0 unexpected)
