# Troubleshooting

## `import physresearch` fails with `ModuleNotFoundError: jax` or `tensorflow`

Fixed after 5.5.0: `physresearch.core.auto_optimizer` used to import `jax` and
`tensorflow` unconditionally. If you see this error on 5.5.0 itself, install
the extras (`pip install "physresearch[jax,tensorflow]"`) or upgrade.

Importing TensorFlow (when installed) prints start-up messages. They are
harmless; set `TF_CPP_MIN_LOG_LEVEL=2` to quieten them.

## A message about missing "classical solver packages" at import

PhysResearch checks for Dedalus, FiPy, FEniCS, Meep and CuPy and prints a one-line
notice. Nothing is installed automatically. Set `PHYSRESEARCH_NO_SOLVER_NOTICE=1`
to hide it, or run `python -m physresearch.solver_setup` to install them in a
separate Conda environment.

## A message saying no backend, solver or Workbench runtime is installed

On the first `import physresearch` of a bare install (no PyTorch, JAX, TensorFlow or
Paddle, no classical solver, no Workbench runtime), PhysResearch prints a one-time
notice that lists the three choices. In an interactive terminal it can offer to
run the matching `pip install` or solver installer, and it runs nothing without a
typed yes. In notebooks and non-interactive runs it only prints. Install a backend
(`pip install "physresearch[torch]"`) and it goes away; set `PHYSRESEARCH_NO_SETUP_NOTICE=1`
to hide it, or answer `never` at the prompt to stop it being asked again.

## A verification check fails

A `FAIL` from `physresearch.verification` says the field violates the stated
physics at the tolerance you gave, not that the check is wrong. First rule out the
check itself: a quantity that starts at zero needs `scale={"name": value}` or
`relative=False`; a derivative-based constraint should fall as the grid is refined
(if it does not, the field is wrong, if it does, tighten the grid or loosen `tol`);
`check_equivariance` tests the solution, so an asymmetric initial condition fails
it by design. See [Validating a solution](guide_val.md#check-the-physics-with-physresearchverification).

## The loss goes down but the answer is wrong

Look at the terms separately, not the total (see
[Validating a solution](guide_val.md)).

| Symptom | Likely cause | Try |
| --- | --- | --- |
| `pde` tiny, `ic` or `bc` large | The network satisfies the equation but not your data | Raise the IC/BC weight, add more IC/BC points, or impose Dirichlet data as a hard constraint |
| Everything small, answer still wrong | Not enough interior points, or the solution has structure the points miss | Increase `n_collocation`, use residual-adaptive refinement, evaluate the residual on fresh points |
| Trivial solution (u ≈ 0 everywhere) | Homogeneous problem with weak data constraint | Check your IC/BC values and that their points are in the right columns |
| Good early, bad at late time | Causality: the network fits late times before early ones | Shorten the time window, train in time slabs, or use `AutoOptimizer`'s curriculum |
| Fits smooth part, misses fine oscillations | Spectral bias | Enable Fourier features (`use_fourier=True`), or use the spectral-element model |
| Loss plateaus high | Loss terms have very different scales | Nondimensionalise; let `AutoOptimizer` choose weights; try the L-BFGS fine-tuning phase |
| Noisy, spiky loss | Learning rate too high | Lower it or use the scheduler |
| Results change a lot between runs | Normal optimiser variance | Fix the seed, average over several, report the spread |

## Wrong shapes or silent nonsense

* Input points are `[x₁ … x_d, t]` with **time last**. Swapping columns will
  not raise an error; it will give a confident wrong answer.
* A residual must return one value per point *per equation*: shape `(N,)` for
  one equation, `(N, n_eq)` for several (stack them with `backend.stack(…,
  axis=-1)`).
* A model with `n_output` fields returns `(N, n_output)`. Initial and boundary
  `*_values` need the same number of columns.
* Use `float32` arrays for torch unless you configured `float64`; mixing them
  raises dtype errors.

## JAX-specific

JAX keeps parameters outside the model object. After constructing the
`Trainer` and before `train()`, call `trainer.init_jax(dummy_input)` once.

## Training is slow

* A 1-D time-dependent problem takes minutes on a laptop CPU, mostly because
  the residual needs second derivatives of the network at every point.
  Using a GPU (`get_backend("torch", device="cuda")`) helps most for large
  point counts.
* Reduce `n_collocation` and `max_epochs` while you debug, then scale up.
* Higher-order equations (fourth order and above) cost more per step.

## Cross-validation errors

* **Dedalus not found.** The box-domain path needs the Conda solver stack
  (see [Validating a solution](guide_val.md#installing-the-classical-solvers)).
  Without it, use the geometry path or `autosolve`.
* **`autosolve` did not converge.** Check `solution["optimizer_result"].success`
  and `solution["residual_norm"]`. It is a general collocation method; raise
  `n_collocation` and `max_nfev`, or compare against a different reference.

## Native numerics

* **`Newton iteration failed`** (`integrate_implicit`). Reduce `dt`, pass
  `rtol` for adaptive steps, or supply `jac` or `jac_sparsity`.
* **`pure Neumann problem is singular`** (`solve_pde`). Add a Dirichlet or Robin
  condition, or a reaction term `c`.
* **A dimension check raises `DimensionError`.** The message names the two terms
  that disagree; `raise_on_error=False` returns the report instead.

## Still stuck?

Open an issue with the smallest script that reproduces the problem, the
versions (`python -V`, `pip list | grep -i "torch\|jax\|physresearch"`), and the
full log.