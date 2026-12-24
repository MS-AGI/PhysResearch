"""Hardware-aware AutoOptimizer: profile model, memory fitting, precision, device selection."""
import dataclasses
import json
import os
import subprocess
import sys
import textwrap
import warnings
from types import SimpleNamespace as NS

import pytest

import physresearch
from physresearch import hardware as hw
from physresearch.core import auto_optimizer as ao

GIB = 1024 ** 3


def _backend(device="cpu", name="torch"):
    return NS(name=name, capabilities=NS(supports_jit=True), default_device=lambda: device)


def _profile(*, gpu_mem=None, cpu_free=16 * GIB, gpu_kind="cuda", fp64_ratio=0.5,
             supports_fp64=True, tf32=False, cores=8):
    cpu = hw.DeviceInfo(id="cpu", kind="cpu", name="test-cpu", total_memory=cpu_free,
                        free_memory=cpu_free, fp64_ratio=0.5)
    devs = ()
    if gpu_mem is not None:
        devs = (hw.DeviceInfo(id="cuda:0" if gpu_kind == "cuda" else gpu_kind, kind=gpu_kind,
                              name="test-gpu", total_memory=gpu_mem, free_memory=gpu_mem,
                              fp64_ratio=fp64_ratio, supports_fp64=supports_fp64,
                              supports_tf32=tf32),)
    return hw.HardwareProfile(backend="torch", cpu=cpu, devices=devs, cpu_cores=cores,
                              source="manual")


def _spec(pde="poisson", **kw):
    dom = physresearch.DomainSpec(spatial_dims=2, bounds=[(0, 1), (0, 1)], time_domain=(0, 1))
    return physresearch.ProblemSpec(pde_name=pde, domain=dom, model_arch="pinn", **kw)


def _plan(profile, device="cuda", spec=None, **kw):
    return physresearch.AutoOptimizer(_backend(device), verbose=False, hardware=profile, **kw) \
        .analyse(spec or _spec())


# ---------------------------------------------------------------- compat ----

def test_no_hardware_is_unmanaged_and_unchanged():
    cfg = physresearch.AutoOptimizer(_backend(), verbose=False).analyse(_spec())
    t = cfg.training
    assert (t.device, t.allow_tf32, t.num_threads) == (None, None, None)
    assert t.estimated_memory_bytes is None and t.hardware_notes == ()
    assert t.batch_size == min(t.n_collocation, 4096)


def test_ample_memory_leaves_plan_identical():
    base = physresearch.AutoOptimizer(_backend(), verbose=False).analyse(_spec())
    cfg = _plan(_profile(gpu_mem=80 * GIB))
    assert cfg.training.n_collocation == base.training.n_collocation
    assert cfg.training.n_bc_points == base.training.n_bc_points
    assert cfg.model.layer_sizes == base.model.layer_sizes
    assert cfg.training.dtype == base.training.dtype
    assert cfg.training.device == "cuda:0"


def test_invalid_arguments():
    with pytest.raises(ValueError):
        physresearch.AutoOptimizer(_backend(), hardware="fast")
    with pytest.raises(TypeError):
        physresearch.AutoOptimizer(_backend(), hardware=3)
    with pytest.raises(ValueError):
        physresearch.AutoOptimizer(_backend(), memory_fraction=0.0)


def test_as_dict_roundtrips_new_fields():
    cfg = _plan(_profile(gpu_mem=8 * GIB))
    json.dumps(cfg.as_dict()["training"], default=str)


# ------------------------------------------------------------ memory fit ----

def test_small_gpu_shrinks_collocation_and_fits_budget():
    # JAX compiles full-batch steps, so there the point count itself must shrink.
    prof = _profile(gpu_mem=int(0.25 * GIB))
    spec = _spec("biharmonic")
    cfg = physresearch.AutoOptimizer(_backend("gpu", name="jax"), verbose=False,
                               hardware=prof).analyse(spec)
    base = physresearch.AutoOptimizer(_backend(), verbose=False).analyse(spec)
    t = cfg.training
    assert t.n_collocation < base.training.n_collocation
    assert t.n_bc_points == max(100, t.n_collocation // 4)
    assert t.estimated_memory_bytes <= t.memory_budget_bytes
    assert any("n_collocation" in n for n in t.hardware_notes)


def test_user_collocation_count_is_never_silently_changed():
    prof = _profile(gpu_mem=int(0.05 * GIB))
    cfg = _plan(prof, spec=_spec("biharmonic", n_collocation=20000, n_bc_points=3000))
    assert cfg.training.n_collocation == 20000 and cfg.training.n_bc_points == 3000
    assert any("WARNING" in n or "width" in n for n in cfg.training.hardware_notes)


def test_impossible_budget_warns_instead_of_crashing():
    cfg = _plan(_profile(gpu_mem=1024 ** 2), spec=_spec("biharmonic"))
    assert any("WARNING" in n for n in cfg.training.hardware_notes)
    assert cfg.model.layer_sizes[1] >= 32


def test_memory_fraction_scales_budget():
    prof = _profile(gpu_mem=4 * GIB)
    a = _plan(prof, memory_fraction=0.2).training.memory_budget_bytes
    b = _plan(prof, memory_fraction=0.8).training.memory_budget_bytes
    assert b == pytest.approx(4 * a, rel=1e-6)


def test_unknown_memory_skips_fitting_with_note():
    prof = _profile(gpu_mem=1 * GIB)
    prof = dataclasses.replace(prof, devices=(dataclasses.replace(
        prof.devices[0], total_memory=None, free_memory=None),))
    cfg = _plan(prof)
    assert cfg.training.memory_budget_bytes is None
    assert any("unknown" in n for n in cfg.training.hardware_notes)


def test_fno_fit_reduces_batch_not_collocation():
    prof = _profile(gpu_mem=int(0.5 * GIB))
    spec = physresearch.ProblemSpec(
        pde_name="burgers",
        domain=physresearch.DomainSpec(spatial_dims=1, bounds=[(0, 1)], time_domain=(0, 1)),
        model_arch="fno")
    cfg = _plan(prof, spec=spec)
    base = physresearch.AutoOptimizer(_backend(), verbose=False).analyse(spec)
    assert cfg.model.arch == "fno"
    assert cfg.training.n_collocation == base.training.n_collocation
    assert cfg.training.batch_size <= base.training.batch_size


def test_cpu_uses_system_ram_and_effective_cores():
    prof = _profile(gpu_mem=None, cpu_free=2 * GIB, cores=3)
    cfg = _plan(prof, device="cpu")
    assert cfg.training.device == "cpu" and cfg.training.num_threads == 3
    assert cfg.training.memory_budget_bytes == int(2 * GIB * 0.6)


# ------------------------------------------------------------- precision ----

def test_float64_downgraded_without_fp64_hardware():
    dev = hw.DeviceInfo(id="mps", kind="mps", name="Apple GPU", supports_fp64=False)
    dtype, tf32, notes = ao._plan_precision("float64", dev, 0.9, 1e-5)
    assert dtype == "float32" and tf32 is None and any("no usable float64" in n for n in notes)


def test_float64_kept_but_flagged_on_slow_fp64_gpu():
    dev = hw.DeviceInfo(id="cuda:0", kind="cuda", name="consumer", fp64_ratio=1 / 64)
    dtype, _, notes = ao._plan_precision("float64", dev, 0.9, 1e-5)
    assert dtype == "float64" and any("1/64" in n for n in notes)


def test_float64_untouched_on_datacenter_gpu_and_cpu():
    for dev in (hw.DeviceInfo(id="cuda:0", kind="cuda", fp64_ratio=0.5),
                hw.DeviceInfo(id="cpu", kind="cpu", fp64_ratio=0.5)):
        dtype, _, notes = ao._plan_precision("float64", dev, 0.9, 1e-5)
        assert dtype == "float64" and notes == []


def test_tf32_policy():
    dev = hw.DeviceInfo(id="cuda:0", kind="cuda", supports_tf32=True)
    assert ao._plan_precision("float32", dev, 0.2, 1e-4)[1] is True
    assert ao._plan_precision("float32", dev, 0.7, 1e-4)[1] is False   # stiff
    assert ao._plan_precision("float32", dev, 0.2, 1e-8)[1] is False   # tight target
    cpu = hw.DeviceInfo(id="cpu", kind="cpu")
    assert ao._plan_precision("float32", cpu, 0.2, 1e-4)[1] is None    # n/a


def test_tf32_reaches_config():
    cfg = _plan(_profile(gpu_mem=8 * GIB, tf32=True), spec=_spec(target_loss=1e-4))
    assert cfg.training.allow_tf32 in (True, False)


# ---------------------------------------------------------------- device ----

def test_advises_when_faster_device_unused():
    cfg = _plan(_profile(gpu_mem=8 * GIB), device="cpu")
    assert cfg.training.device == "cpu"
    assert any("device='auto'" in n for n in cfg.training.hardware_notes)


def test_device_for_mapping_and_recommendation():
    p = _profile(gpu_mem=8 * GIB)
    assert p.device_for("cpu").kind == "cpu"
    assert p.device_for("/CPU:0").kind == "cpu"
    assert p.device_for("cuda").id == "cuda:0"
    assert p.device_for("/GPU:0").id == "cuda:0"
    assert p.recommended_device("torch") == "cuda:0"
    assert p.recommended_device("jax") == "gpu"
    assert p.recommended_device("tensorflow") == "/GPU:0"
    assert _profile().recommended_device("torch") == "cpu"


def test_best_device_prefers_most_free_memory():
    a = hw.DeviceInfo(id="cuda:0", kind="cuda", free_memory=2 * GIB, total_memory=8 * GIB)
    b = hw.DeviceInfo(id="cuda:1", kind="cuda", free_memory=6 * GIB, total_memory=8 * GIB)
    p = dataclasses.replace(_profile(), devices=(a, b))
    assert p.best_device().id == "cuda:1"


# ------------------------------------------------------------- detection ----

def test_detect_never_raises_and_reports_cpu():
    p = hw.detect_hardware("no-such-backend")
    assert p.devices == () and p.cpu_cores >= 1 and p.notes
    assert hw.detect_hardware("paddle").cpu.kind == "cpu"   # works even if not installed


def test_cgroup_limits_are_honoured(monkeypatch):
    files = {"/sys/fs/cgroup/memory.max": "1073741824",
             "/sys/fs/cgroup/memory.current": "268435456",
             "/sys/fs/cgroup/cpu.max": "150000 100000"}
    monkeypatch.setattr(hw, "_read", lambda path: files.get(path))
    total, avail = hw._system_memory()
    assert total <= 1 * GIB and avail <= 768 * 1024 ** 2
    assert hw._cgroup_cpus() == pytest.approx(1.5)


def test_cgroup_unbounded_is_ignored(monkeypatch):
    monkeypatch.setattr(hw, "_read", lambda path: "max" if path.endswith(("memory.max", "cpu.max")) else None)
    assert hw._cgroup_memory() == (None, None) and hw._cgroup_cpus() is None


def test_fp64_table():
    assert hw._fp64_ratio_for_capability((8, 0)) == 0.5          # A100
    assert hw._fp64_ratio_for_capability((9, 0)) == 0.5          # H100
    assert hw._fp64_ratio_for_capability((8, 9)) == 1 / 64       # RTX 40xx
    assert hw._fp64_ratio_for_capability((7, 5)) == 1 / 32       # Turing


def test_runtime_settings_noop_when_unmanaged():
    tc = NS(allow_tf32=None, num_threads=None)
    assert hw.apply_runtime_settings(_backend(), tc) == []


# ---------------------------------------------- real-framework integration ----

@pytest.fixture
def torch_backend_framework():
    return pytest.importorskip("torch", reason="PyTorch-specific check")


def test_torch_detect_calibrate_and_apply(torch_backend_framework):
    p = hw.detect_hardware("torch")
    assert p.cpu.total_memory and p.cpu_cores >= 1
    c = hw.calibrate_hardware(p, seconds=0.05)
    assert c.source == "calibrated" and c.cpu.gflops_fp32 > 0
    assert 0.05 < c.cpu.fp64_ratio < 2.0
    from physresearch.backends import get_backend
    b = get_backend("torch")
    old = torch_backend_framework.get_num_threads()
    try:
        assert "threads=1" in hw.apply_runtime_settings(b, NS(allow_tf32=None, num_threads=1))
        assert torch_backend_framework.get_num_threads() == 1
    finally:
        torch_backend_framework.set_num_threads(old)


def test_get_backend_device_auto(torch_backend_framework):
    from physresearch.backends import get_backend
    b = get_backend("torch", device="auto", cache=False)
    assert b.default_device().split(":")[0] in ("cpu", "cuda", "mps")


def test_auto_hardware_end_to_end(torch_backend_framework):
    from physresearch.backends import get_backend
    b = get_backend("torch", device="auto", cache=False)
    cfg = physresearch.AutoOptimizer(b, verbose=False, hardware="auto").analyse(_spec())
    assert cfg.training.device is not None and cfg.training.estimated_memory_bytes > 0


def test_memory_estimator_tracks_measured_peak(torch_backend_framework):
    """Estimator must stay within a small factor of real torch peak memory (CPU RSS)."""
    code = textwrap.dedent("""
        import json, re, numpy as np
        def hwm():
            return int(re.search(r"VmHWM:\\s+(\\d+) kB", open("/proc/self/status").read()).group(1)) * 1024
        def reset_hwm():
            open("/proc/self/clear_refs", "w").write("5")
        from physresearch.backends import get_backend
        from physresearch.models.pinn import PINN
        from physresearch.core.pde_residual import build_residual
        from physresearch.core.auto_optimizer import _estimate_training_bytes, ModelConfig, get_pde_meta
        b = get_backend("torch"); n, w, d, dim = 16384, 128, 5, 2
        ls = (dim,) + (w,) * d + (1,)
        m = PINN(b, layer_sizes=ls, activation="tanh", use_residual=False)
        x = b.tensor(np.random.rand(n, dim).astype(np.float32))
        reset_hwm(); base = hwm()
        r = build_residual("poisson", b)(m.model_fn, x)
        (r ** 2).mean().backward()
        peak = hwm()
        mc = ModelConfig(arch="pinn", layer_sizes=ls, activation="tanh", use_residual=False)
        est = _estimate_training_bytes(mc, get_pde_meta("poisson"), dim, n, "float32", False, n)
        print(json.dumps({"measured": peak - base, "est": est}))
    """)
    try:   # peak-RSS reset needs Linux /proc; maxrss is inherited across fork and unusable
        open("/proc/self/clear_refs", "w").write("5")
    except OSError:
        pytest.skip("needs resettable /proc VmHWM (Linux)")
    # The measurement needs a standalone child process. MPI/PMI launchers
    # inject client variables that can make that child try to join a parent
    # job even though it was launched as an ordinary Python subprocess.
    subprocess_env = os.environ.copy()
    for key in tuple(subprocess_env):
        if key.startswith(("PMI_", "PMIX_", "OMPI_")):
            subprocess_env.pop(key)
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True,
        timeout=300, env=subprocess_env,
    )
    assert out.returncode == 0, out.stderr[-500:]
    r = json.loads(out.stdout.strip().splitlines()[-1])
    assert 0.6 <= r["est"] / r["measured"] <= 2.5, r


def test_jax_backend_honours_device():
    pytest.importorskip("jax")
    from physresearch.backends import get_backend
    assert get_backend("jax", device="cpu", cache=False).default_device() == "cpu"


# ------------------------------------------------ minibatch / jit / dtype ----

def _tight(device="cpu", backend="torch"):
    return _plan(_profile(gpu_mem=None, cpu_free=int(0.6 * GIB)), device=device,
                 spec=_spec("biharmonic"))


def test_planner_minibatches_instead_of_dropping_points_on_eager_backends():
    base = physresearch.AutoOptimizer(_backend(), verbose=False).analyse(_spec("biharmonic"))
    cfg = _tight()
    t = cfg.training
    assert t.minibatch_collocation is True
    assert t.n_collocation == base.training.n_collocation        # nothing thrown away
    assert t.batch_size < t.n_collocation
    assert t.estimated_memory_bytes <= t.memory_budget_bytes
    assert any("minibatched" in n for n in t.hardware_notes)


def test_planner_shrinks_points_on_jax_because_steps_are_full_batch():
    prof = _profile(gpu_mem=None, cpu_free=int(0.6 * GIB))
    cfg = physresearch.AutoOptimizer(_backend("cpu", name="jax"), verbose=False,
                               hardware=prof).analyse(_spec("biharmonic"))
    assert cfg.training.minibatch_collocation is False
    assert cfg.training.n_collocation < 8192


def test_no_minibatch_when_full_batch_fits():
    cfg = _plan(_profile(gpu_mem=80 * GIB))
    assert cfg.training.minibatch_collocation is False


def _tiny_trainer(**cfg_kw):
    import numpy as np
    from physresearch.backends import get_backend
    from physresearch.models.pinn import PINN
    from physresearch.core.pde_residual import build_residual
    from physresearch.trainer import Trainer
    b = get_backend("torch")
    spec = _spec(max_epochs=6, use_lbfgs_phase=False, target_loss=-1.0, n_collocation=1000)
    cfg = physresearch.AutoOptimizer(b, verbose=False, hardware="auto").analyse(spec)
    cfg = dataclasses.replace(cfg, training=dataclasses.replace(cfg.training, **cfg_kw))
    model = PINN(b, layer_sizes=(3, 16, 16, 1), activation="tanh", use_residual=False)
    pts = b.tensor(np.random.default_rng(0).uniform(size=(1000, 3)).astype(np.float32))
    return Trainer(b, cfg, model, build_residual("poisson", b), collocation_points=pts,
                   log_every=1000), b


def test_trainer_windows_cover_all_points_and_wrap(torch_backend_framework):
    tr, _ = _tiny_trainer(minibatch_collocation=True, batch_size=300, rar_enabled=False)
    seen = []
    for step in range(4):
        tr._step = step
        w = tr._collocation_batch()
        assert w.shape[0] == 300
        seen.append(w)
    assert torch_backend_framework.equal(seen[0], tr._coll[0:300])
    assert torch_backend_framework.equal(seen[3][:100], tr._coll[900:1000])      # wraps around
    assert torch_backend_framework.equal(seen[3][100:], tr._coll[:200])


def test_trainer_minibatch_trains_and_full_batch_is_default(torch_backend_framework):
    tr, _ = _tiny_trainer(minibatch_collocation=True, batch_size=300, rar_enabled=False)
    tr.train()
    full, _ = _tiny_trainer(rar_enabled=False)
    assert full._collocation_batch() is full._coll
    full.train()


def test_minibatch_ignored_with_warning_under_compile(torch_backend_framework):
    import numpy as np
    with pytest.warns(UserWarning, match="ignored under compile"):
        from physresearch.backends import get_backend
        from physresearch.models.pinn import PINN
        from physresearch.core.pde_residual import build_residual
        from physresearch.trainer import Trainer
        b = get_backend("torch")
        cfg = physresearch.AutoOptimizer(b, verbose=False, hardware="auto").analyse(_spec(n_collocation=1000))
        cfg = dataclasses.replace(cfg, training=dataclasses.replace(
            cfg.training, minibatch_collocation=True, batch_size=200))
        m = PINN(b, layer_sizes=(3, 8, 1), activation="tanh", use_residual=False)
        pts = b.tensor(np.zeros((1000, 3), dtype=np.float32))
        tr = Trainer(b, cfg, m, build_residual("poisson", b), collocation_points=pts, compile=True)
    assert tr._minibatch is False


def test_rar_chunking_matches_unchunked(torch_backend_framework):
    import numpy as np
    from physresearch.backends import get_backend
    from physresearch.models.pinn import PINN
    from physresearch.core.pde_residual import build_residual
    b = get_backend("torch")
    cfg = physresearch.AutoOptimizer(b, verbose=False, hardware="auto").analyse(_spec(n_collocation=1000))
    m = PINN(b, layer_sizes=(3, 8, 1), activation="tanh", use_residual=False)
    res = build_residual("poisson", b)
    pts = b.tensor(np.random.default_rng(1).uniform(size=(1000, 3)).astype(np.float32))
    chunked = dataclasses.replace(cfg, training=dataclasses.replace(
        cfg.training, minibatch_collocation=True, batch_size=128))
    opt = physresearch.AutoOptimizer(b, verbose=False, hardware="auto")
    torch_backend_framework.manual_seed(0); np.random.seed(0)
    a = opt.rar_resample(config=cfg, model_fn=m.model_fn, current_points=pts, backend=b, residual=res)
    torch_backend_framework.manual_seed(0); np.random.seed(0)
    c = opt.rar_resample(config=chunked, model_fn=m.model_fn, current_points=pts, backend=b, residual=res)
    assert torch_backend_framework.allclose(a, c)


def test_use_jit_false_keeps_default_eager_on_jax():
    pytest.importorskip("jax")
    pytest.importorskip("optax")
    import numpy as np
    from physresearch.backends import get_backend
    from physresearch.models.pinn import PINN
    from physresearch.core.pde_residual import build_residual
    from physresearch.trainer import Trainer
    b = get_backend("jax", cache=False)
    cfg = physresearch.AutoOptimizer(b, verbose=False, hardware="auto").analyse(_spec(n_collocation=500))
    model = PINN(b, layer_sizes=(3, 8, 1), activation="tanh", use_residual=False)
    pts = b.tensor(np.zeros((500, 3), dtype=np.float32))
    res = build_residual("poisson", b)
    on = Trainer(b, cfg, model, res, collocation_points=pts)
    off_cfg = dataclasses.replace(cfg, training=dataclasses.replace(cfg.training, use_jit=False))
    off = Trainer(b, off_cfg, model, res, collocation_points=pts)
    forced = Trainer(b, off_cfg, model, res, collocation_points=pts, compile=True)
    assert on._compile is True and off._compile is False and forced._compile is True


def test_dtype_mismatch_warns_and_apply_precision_fixes_it(torch_backend_framework):
    import numpy as np
    from physresearch.backends import get_backend
    from physresearch.models.pinn import PINN
    from physresearch.core.pde_residual import build_residual
    from physresearch.trainer import Trainer
    b = get_backend("torch", cache=False)
    cfg = physresearch.AutoOptimizer(b, verbose=False, hardware="auto").analyse(_spec(n_collocation=100))
    cfg64 = dataclasses.replace(cfg, training=dataclasses.replace(cfg.training, dtype="float64"))
    pts32 = b.tensor(np.zeros((100, 3), dtype=np.float32))
    m = PINN(b, layer_sizes=(3, 8, 1), activation="tanh", use_residual=False)
    with pytest.warns(UserWarning, match="apply_precision"):
        Trainer(b, cfg64, m, build_residual("poisson", b), collocation_points=pts32)
    physresearch.apply_precision(b, "float64")
    try:
        assert str(b.zeros((2,)).dtype) == "torch.float64"
        m64 = PINN(b, layer_sizes=(3, 8, 1), activation="tanh", use_residual=False)
        pts64 = b.tensor(np.zeros((100, 3)))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            Trainer(b, cfg64, m64, build_residual("poisson", b), collocation_points=pts64)
    finally:
        physresearch.apply_precision(b, "float32")


def test_apply_precision_validation_and_jax_x64():
    with pytest.raises(ValueError):
        physresearch.apply_precision(_backend(), "float16")
    with pytest.raises(ValueError):
        physresearch.apply_precision(_backend(name="nope"), "float64")


# ------------------------------------------------- hardening / portability ----

def test_fp64_table_blackwell_ultra_is_reduced():
    assert hw._fp64_ratio_for_capability((10, 0)) == 0.5
    assert hw._fp64_ratio_for_capability((10, 3)) == 1 / 64
    assert hw._fp64_ratio_for_capability((12, 0)) == 1 / 64


def test_windows_memory_fallback_without_psutil(monkeypatch):
    monkeypatch.setitem(sys.modules, "psutil", None)                 # import psutil -> ImportError
    monkeypatch.setattr(hw, "_read", lambda path: None)              # no /proc, no cgroups
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(hw, "_windows_memory", lambda: (8 * GIB, 3 * GIB))
    assert hw._system_memory() == (8 * GIB, 3 * GIB)


def test_darwin_available_memory_parsing():
    txt = textwrap.dedent("""\
        Mach Virtual Memory Statistics: (page size of 16384 bytes)
        Pages free:                               1000.
        Pages active:                             5000.
        Pages inactive:                           3000.
        Pages speculative:                         500.
    """)
    assert hw._parse_vm_stat(txt) == 4500 * 16384
    assert hw._parse_vm_stat("garbage") is None


def test_physical_core_parsing_from_cpuinfo():
    blocks = []
    for logical, (pid, cid) in enumerate([(0, 0), (0, 0), (0, 1), (0, 1)]):     # 2 cores, hyper-threaded
        blocks.append(f"processor : {logical}\nphysical id : {pid}\ncore id : {cid}\n")
    assert hw._parse_physical_cores("\n".join(blocks)) == 2
    assert hw._parse_physical_cores("processor : 0\nmodel name : arm\n") is None


def test_cpu_bf16_flag_from_cpuinfo(monkeypatch):
    monkeypatch.setattr(hw, "_read", lambda p: "flags\t\t: fpu avx2 avx512_bf16 amx_tile")
    assert hw._cpu_supports_bf16() is True
    monkeypatch.setattr(hw, "_read", lambda p: "flags\t\t: fpu avx2")
    assert hw._cpu_supports_bf16() is False
    monkeypatch.setattr(hw, "_read", lambda p: None)
    assert hw._cpu_supports_bf16() is False


def _fake_smi(monkeypatch, *, reject_compute_cap=False, visible=None, calls=None):
    out = {
        "index,name,memory.total,memory.free,compute_cap,uuid":
            "0, GPU A, 8192, 4096, 8.6, GPU-aaaa1111\n1, GPU B, 16384, 8192, 9.0, GPU-bbbb2222\n",
        "index,name,memory.total,memory.free,uuid":
            "0, GPU A, 8192, 4096, GPU-aaaa1111\n1, GPU B, 16384, 8192, GPU-bbbb2222\n",
        "index,name,memory.total,memory.free":
            "0, GPU A, 8192, 4096\n1, GPU B, 16384, 8192\n",
    }

    def run(cmd, **kw):
        if calls is not None:
            calls.append(cmd)
        fields = cmd[1].split("=", 1)[1]
        if reject_compute_cap and "compute_cap" in fields:
            raise subprocess.CalledProcessError(2, cmd)
        return NS(stdout=out[fields])

    hw._clear_smi_cache()
    monkeypatch.setattr(hw.shutil, "which", lambda name: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(hw.subprocess, "run", run)
    if visible is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    yield
    hw._clear_smi_cache()


@pytest.fixture
def smi_ok(monkeypatch):
    yield from _fake_smi(monkeypatch)


def test_nvidia_smi_parses_rows(smi_ok):
    rows = hw._nvidia_smi(max_age=0)
    assert [r["name"] for r in rows] == ["GPU A", "GPU B"]
    assert rows[1]["cc"] == (9, 0) and rows[1]["free"] == 8192 * 1024 ** 2


def test_nvidia_smi_old_driver_retries_without_compute_cap(monkeypatch):
    for _ in _fake_smi(monkeypatch, reject_compute_cap=True):
        rows = hw._nvidia_smi(max_age=0)
        assert len(rows) == 2 and all(r["cc"] is None for r in rows)


def test_nvidia_smi_cuda_visible_devices_uuid_and_index(monkeypatch):
    for _ in _fake_smi(monkeypatch, visible="GPU-bbbb"):
        rows = hw._nvidia_smi(max_age=0)
        assert len(rows) == 1 and rows[0]["name"] == "GPU B"
        assert rows[0]["index"] == 0 and rows[0]["physical_index"] == 1      # renumbered to logical order
    for _ in _fake_smi(monkeypatch, visible="1"):
        rows = hw._nvidia_smi(max_age=0)
        assert [r["name"] for r in rows] == ["GPU B"] and rows[0]["index"] == 0
    for _ in _fake_smi(monkeypatch, visible="-1"):
        assert hw._nvidia_smi(max_age=0) == []


def test_nvidia_smi_results_are_cached_briefly(monkeypatch):
    calls = []
    for _ in _fake_smi(monkeypatch, calls=calls):
        hw._nvidia_smi(); hw._nvidia_smi(); hw._nvidia_smi()
        assert len(calls) == 1
        hw._nvidia_smi(max_age=0)
        assert len(calls) == 2


def test_best_device_prefer_speed_uses_measurements():
    big = hw.DeviceInfo(id="cuda:0", kind="cuda", free_memory=24 * GIB, total_memory=24 * GIB, gflops_fp32=10_000.0)
    fast = hw.DeviceInfo(id="cuda:1", kind="cuda", free_memory=8 * GIB, total_memory=8 * GIB, gflops_fp32=30_000.0)
    p = dataclasses.replace(_profile(), devices=(big, fast))
    assert p.best_device().id == "cuda:0"                                  # default stays memory-first
    assert p.best_device("speed").id == "cuda:1"
    assert p.recommended_device("torch", prefer="speed") == "cuda:1"
    unmeasured = dataclasses.replace(fast, gflops_fp32=None)
    p2 = dataclasses.replace(_profile(), devices=(big, unmeasured))
    assert p2.best_device("speed").id == "cuda:0"                          # falls back to memory
    with pytest.raises(ValueError):
        p.best_device("fastest")


def test_calibrate_measures_best_device_and_cpu_only_by_default(monkeypatch):
    a = hw.DeviceInfo(id="cuda:0", kind="cuda", free_memory=2 * GIB, total_memory=8 * GIB, fp64_ratio=1 / 64)
    b = hw.DeviceInfo(id="cuda:1", kind="cuda", free_memory=6 * GIB, total_memory=8 * GIB, fp64_ratio=1 / 64)
    p = dataclasses.replace(_profile(), devices=(a, b))
    seen = []

    def fake(backend, dev, dtype, n, budget):
        seen.append((dev.id, dtype, n))
        return 1000.0 if dtype == "float32" else 500.0

    monkeypatch.setattr(hw, "_matmul_gflops", fake)
    c = hw.calibrate_hardware(p, seconds=0.01)
    assert {d for d, _, _ in seen} == {"cuda:1", "cpu"}
    assert c.devices[1].measured and c.devices[1].fp64_ratio == pytest.approx(0.5)
    assert not c.devices[0].measured and c.devices[0].fp64_ratio == 1 / 64
    assert any("all_devices=True" in n for n in c.notes)
    assert all(n >= 768 for d, _, n in seen if d == "cpu")
    seen.clear()
    c2 = hw.calibrate_hardware(p, seconds=0.01, all_devices=True)
    assert {d for d, _, _ in seen} == {"cuda:0", "cuda:1", "cpu"} and all(d.measured for d in c2.devices)


def _fake_torch(monkeypatch, *, name="GPU A", total=8 * GIB, xpu=None, hip=None):
    def props(i):
        return NS(name=name, total_memory=total, major=8, minor=6)

    def boom(i):
        raise AssertionError("mem_get_info would create a CUDA context")

    cuda = NS(is_available=lambda: True, device_count=lambda: 1, get_device_properties=props,
              mem_get_info=boom, is_bf16_supported=lambda: True)
    mod = NS(cuda=cuda, version=NS(hip=hip), backends=NS(mps=None), xpu=xpu)
    monkeypatch.setitem(sys.modules, "torch", mod)
    return mod


def test_torch_detector_prefers_nvidia_smi_over_context_creating_probe(monkeypatch):
    _fake_torch(monkeypatch, name="GPU A", total=8 * GIB)
    row = dict(index=0, name="GPU A", total=8 * GIB + 100 * 1024 ** 2, free=5 * GIB, cc=(8, 6), uuid=None)
    monkeypatch.setattr(hw, "_nvidia_smi", lambda *a, **k: [row])
    cpu = hw.DeviceInfo(id="cpu", kind="cpu")
    (d,) = hw._detect_torch(cpu)
    assert d.free_memory == 5 * GIB and d.total_memory == 8 * GIB and d.supports_bf16


def test_torch_detector_ignores_mismatched_smi_row(monkeypatch):
    _fake_torch(monkeypatch, name="GPU A", total=8 * GIB)
    row = dict(index=0, name="Different GPU", total=24 * GIB, free=20 * GIB, cc=(8, 9), uuid=None)
    monkeypatch.setattr(hw, "_nvidia_smi", lambda *a, **k: [row])
    mod = sys.modules["torch"]
    mod.cuda.mem_get_info = lambda i: (3 * GIB, 8 * GIB)      # the fallback probe is allowed here
    (d,) = hw._detect_torch(hw.DeviceInfo(id="cpu", kind="cpu"))
    assert d.free_memory == 3 * GIB and d.total_memory == 8 * GIB


def test_torch_detector_reports_intel_xpu(monkeypatch):
    xpu = NS(is_available=lambda: True, device_count=lambda: 2,
             get_device_properties=lambda i: NS(name=f"Arc {i}", total_memory=16 * GIB, has_fp64=False),
             mem_get_info=lambda i: (10 * GIB, 16 * GIB))
    mod = _fake_torch(monkeypatch, xpu=xpu)
    mod.cuda.is_available = lambda: False
    devs = hw._detect_torch(hw.DeviceInfo(id="cpu", kind="cpu"))
    assert [d.id for d in devs] == ["xpu:0", "xpu:1"]
    assert devs[0].kind == "xpu" and devs[0].free_memory == 10 * GIB and not devs[0].supports_fp64
    prof = dataclasses.replace(_profile(), devices=tuple(devs))
    assert prof.recommended_device("torch") == "xpu:0" and prof.device_for("xpu:1").id == "xpu:1"