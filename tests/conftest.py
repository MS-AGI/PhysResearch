"""
tests/conftest.py

Makes `physresearch` importable directly from the repo's `src/` layout without
requiring `pip install -e .` first. Place this `tests/` directory as a
sibling of `src/` at the repo root (i.e. `<repo_root>/tests/conftest.py`,
`<repo_root>/src/physresearch/...`), or adjust SRC_DIR below to match your
layout.
"""
try:
    import torch  # noqa: F401  # load before paddle: Windows DLL conflict
except Exception:
    pass
import os
import sys


_GIB = 1024 ** 3
# Each worker can import several large dependency packages while running the
# deprecated API source scan, and Python keeps those modules resident.
_TEST_WORKER_MEMORY = int(os.environ.get("PHYSRESEARCH_TEST_WORKER_GIB", "8")) * _GIB
_TEST_MEMORY_RESERVE = 2 * _GIB


def _available_cpu_count():
    """Return CPUs available to this process, respecting affinity/quota."""
    cpu_count = getattr(os, "process_cpu_count", os.cpu_count)() or 1
    if hasattr(os, "sched_getaffinity"):
        try:
            cpu_count = min(cpu_count, len(os.sched_getaffinity(0)))
        except OSError:
            pass
    return max(1, cpu_count)


def _available_memory_bytes():
    """Return the memory available to this process, accounting for cgroups."""
    available = None
    for limit_path, current_path in (
        ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
        (
            "/sys/fs/cgroup/memory/memory.limit_in_bytes",
            "/sys/fs/cgroup/memory/memory.usage_in_bytes",
        ),
    ):
        try:
            with open(limit_path, encoding="ascii") as limit_file:
                limit_text = limit_file.read().strip()
            with open(current_path, encoding="ascii") as current_file:
                current = int(current_file.read().strip())
            if limit_text != "max":
                limit = int(limit_text)
                # cgroup v1 uses a very large sentinel when no limit is set.
                if limit < 1 << 60:
                    available = max(0, limit - current)
                    break
        except (OSError, ValueError):
            continue

    try:
        import psutil
        host_available = psutil.virtual_memory().available
    except (ImportError, OSError, AttributeError):
        host_available = None
        if hasattr(os, "sysconf"):
            try:
                host_available = (
                    os.sysconf("SC_AVPHYS_PAGES")
                    * os.sysconf("SC_PAGE_SIZE")
                )
            except (OSError, ValueError):
                pass
        if host_available is None and sys.platform == "win32":
            try:
                import ctypes

                class _MemoryStatus(ctypes.Structure):
                    _fields_ = [
                        ("dwLength", ctypes.c_ulong),
                        ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                    ]

                status = _MemoryStatus()
                status.dwLength = ctypes.sizeof(status)
                if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                    host_available = status.ullAvailPhys
            except (AttributeError, OSError):
                pass

    if available is None:
        return host_available
    if host_available is None:
        return available
    return min(available, host_available)


def _safe_worker_count():
    """Cap xdist workers by both the CPU quota and available memory."""
    cpu_count = _available_cpu_count()
    available = _available_memory_bytes()
    if available is None:
        # If memory cannot be measured, avoid xdist's CPU-only ``auto`` count.
        return 1
    memory_workers = max(
        1, (available - _TEST_MEMORY_RESERVE) // _TEST_WORKER_MEMORY,
    )
    return max(1, min(cpu_count, memory_workers))


def _set_thread_budget(workers):
    """Avoid each worker starting a CPU-sized BLAS/OpenMP thread pool."""
    threads_per_worker = max(
        1, min(4, _available_cpu_count() // max(1, workers)),
    )
    for name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "TF_NUM_INTRAOP_THREADS",
        "TF_NUM_INTEROP_THREADS",
    ):
        try:
            requested = int(os.environ.get(name, threads_per_worker))
        except ValueError:
            requested = threads_per_worker
        if requested <= 0:
            requested = threads_per_worker
        os.environ[name] = str(min(requested, threads_per_worker))


def pytest_configure(config):
    """Choose a resource-aware xdist count for framework-heavy tests."""
    config.addinivalue_line("markers", "torch_only: runs on the torch backend only")
    if not hasattr(config.option, "numprocesses"):
        _set_thread_budget(workers=1)
        return  # pytest-xdist is optional

    requested = config.option.numprocesses
    if requested == 0:
        _set_thread_budget(workers=1)
        return  # the caller explicitly requested sequential execution

    safe_count = _safe_worker_count()
    if requested is None or requested in ("auto", "logical"):
        workers = safe_count
        config.option.numprocesses = workers if workers > 1 else 0
    else:
        workers = min(int(requested), safe_count)
        config.option.numprocesses = workers
    _set_thread_budget(workers)


def pytest_collection_modifyitems(config, items):
    """Deselect non-torch variants of ``torch_only`` tests."""
    def not_applicable(item):
        callspec = getattr(item, "callspec", None)
        return (
            item.get_closest_marker("torch_only") is not None
            and callspec is not None
            and callspec.params.get("_each_backend", "torch") != "torch"
        )

    removed = [item for item in items if not_applicable(item)]
    if removed:
        config.hook.pytest_deselected(items=removed)
        items[:] = [item for item in items if not not_applicable(item)]


# ---------------------------------------------------------------------------
# Windows console encoding safety net.
#
# On Windows, Python's stdout/stderr default to the console's active
# codepage (often cp1252 or similar, not UTF-8) unless overridden. If
# *anything* printed during a test run -- an assertion message, a
# traceback, an error string from torch/jax/tensorflow/paddle or any
# other dependency -- contains a character outside that codepage (a
# smart quote, an arrow, a non-ASCII minus sign, etc.), the print itself
# raises UnicodeEncodeError ("'charmap' codec can't encode..."), which
# can abort the run independent of whether the underlying test passed.
#
# This isn't something we can fix by only cleaning our own source text
# (see test_pde_everything.py's docstrings/comments, which were already
# made pure ASCII) -- the offending text can come from anywhere in the
# dependency stack at runtime. The general fix is to make the streams
# themselves tolerant: reconfigure stdout/stderr to UTF-8 with a
# non-raising error handler, once, before pytest starts collecting or
# printing anything. `errors="backslashreplace"` means an unprintable
# character shows up as an escape sequence (e.g. \u2014) instead of
# crashing the write -- you lose nothing you need to debug a failure,
# you just never lose the whole run to an encoding error.
#
# `.reconfigure()` is a plain method on Python's standard text streams
# (available since 3.7) and also works on pytest's own capture-replaced
# stdout/stderr objects; wrapped in try/except in case some other tool
# in the plugin chain has already swapped in a stream that doesn't
# support it, so this can never itself become a new failure mode.
# ---------------------------------------------------------------------------

if sys.platform == "win32":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="backslashreplace")
        except (AttributeError, ValueError):
            pass

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
_SRC_DIR = os.path.join(_REPO_ROOT, "src")

if os.path.isdir(_SRC_DIR) and _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

# Keep TensorFlow's startup logs readable without changing its device policy.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")