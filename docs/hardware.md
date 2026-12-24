# Hardware-aware training

`AutoOptimizer` can plan for the machine it will run on. It is **opt-in**: without
a hardware argument nothing changes.

```python
from physresearch.backends import get_backend
from physresearch import AutoOptimizer, ProblemSpec, DomainSpec

backend = get_backend("torch", device="auto")        # best device on this machine
config  = AutoOptimizer(backend, hardware="auto").analyse(spec)

print(config.training.device, config.training.estimated_memory_bytes)
for note in config.training.hardware_notes:           # every decision, in words
    print(" -", note)
```

## What it decides

| Decision | Rule |
| --- | --- |
| **Memory fit** | Estimates peak training memory and keeps it under `memory_fraction` (default 0.6) of the device's *free* memory. If the full batch does not fit, concessions in order: on torch/TensorFlow/Paddle the PDE loss is **minibatched** (`TrainingConfig.minibatch_collocation`; every point is kept and used in rotating `batch_size` windows); on JAX, whose steps are compiled full-batch, collocation points are reduced instead; FNO shrinks its batch. Then a narrower network (floor 32) → shallower network (floor 3). A count you set yourself (`ProblemSpec.n_collocation`) is never changed; width/depth shrink instead, and a warning is recorded if it still cannot fit. |
| **Precision** | If the problem wants float64 and the device has none (Apple MPS, TPU) it falls back to float32 and says so. If float64 is kept on a GPU whose fp64 rate is ≤ 1/16 of fp32 (most consumer GPUs), a note flags the slowdown. TF32 matmuls are enabled only for non-stiff problems with `target_loss ≥ 1e-6`. |
| **CPU threads** | On CPU, threads = effective cores, honouring CPU affinity and container (cgroup) quotas. |
| **Device** | `get_backend(name, device="auto")` picks the accelerator with the most free memory, else the CPU. `AutoOptimizer` plans for the device the backend *actually* uses and notes when a faster one is idle. |

The `Trainer` applies `allow_tf32` and `num_threads` when the config carries them
(torch, JAX and TensorFlow where the framework supports it).

## Minibatching, JIT and precision

* **Minibatching.** When `minibatch_collocation` is on, the Trainer evaluates the
  PDE loss on contiguous windows of `batch_size` points that advance each step and
  wrap around, so keep collocation points in random order. The L-BFGS phase uses
  one fixed window (L-BFGS needs a deterministic loss), and RAR scores candidates in
  chunks. It is ignored, with a warning, under `compile=True`. When the flag is off
  (the default) PINN training is full-batch as before, and `batch_size` only affects FNO.
* **`use_jit`.** It is a permission flag for the *default* compile choice: `False`
  stops the Trainer compiling by default (JAX). An explicit `compile=True` still wins.
* **Precision.** `TrainingConfig.dtype` cannot retype tensors that already exist. Call
  `physresearch.apply_precision(backend, "float64")` **before** building the model and
  sampling points (JAX also switches on x64). The Trainer warns when the config says
  float64 but the collocation points are float32.

## Inspecting and calibrating

```python
import physresearch
prof = physresearch.detect_hardware("torch")        # read-only probe, never raises
print(prof.summary())

prof = physresearch.calibrate_hardware(prof)        # ~2 s: measures fp32/fp64 matmul throughput
config = AutoOptimizer(backend, hardware=prof).analyse(spec)
```

`physresearch.recommended_device("torch")` is a shortcut for the profile's best device
string (`"cuda:0"`, `"mps"`, `"cpu"`, ...). `physresearch.apply_runtime_settings(backend, config.training)`
applies the hardware-derived settings of a config (TF32 for torch and JAX, CPU
thread count for torch and TensorFlow) to the running framework and returns the
list of what it actually applied; settings the framework refuses after start-up
are skipped, and a config made without a hardware profile is left untouched.

Detection reads framework APIs (and `nvidia-smi` where a framework cannot report
memory). The fp64:fp32 ratio on NVIDIA GPUs comes from a compute-capability
table until you calibrate. You can also build a `HardwareProfile` by hand to
plan for a cluster node you are not running on.

## Accuracy of the memory model

The planner's footprint model was fitted to measured peak memory of torch
training runs (Poisson, heat, biharmonic; widths 128-256, up to 32k points) and
agrees to roughly ±30% on realistic sizes; it can be low by more on tiny
networks. This is why only 60% of free memory is budgeted. For FNO the model
assumes a grid of at least twice the retained modes per axis, because your data
resolution is not known to `AutoOptimizer`; check `estimated_memory_bytes`
against your real grid. Mixed precision (bf16/fp16) is **not** enabled
automatically: higher-order PDE residuals lose too much accuracy.