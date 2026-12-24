"""
physresearch/hardware.py

Hardware discovery for PhysResearch.

This module answers one question for the rest of the library: *what machine
am I running on, and how much of it can training safely use?*  It is consumed
by :class:`physresearch.core.auto_optimizer.AutoOptimizer` (memory-fit sizing and
precision selection) and by ``get_backend(name, device="auto")`` (device
selection), but it has no dependency on either and can be used on its own.

Design rules
------------
* **Nothing heavy at import time.**  Frameworks are imported only inside the
  detector for the backend that was asked for; ``import physresearch`` never pays
  for TensorFlow just because this module exists.
* **Never raises from detection.**  Every probe is wrapped; a failed probe
  yields ``None`` fields (unknown), never an exception.  Unknown is treated
  as "do not tune on this" by the consumers.
* **Container aware.**  CPU count and RAM honour ``sched_getaffinity`` and
  cgroup v1/v2 limits, so a 2-CPU container on a 64-core host is reported
  as 2 CPUs.
* **Calibration is opt-in.**  :func:`detect_hardware` only reads properties.
  :func:`calibrate_hardware` runs a ~1 s matmul micro-benchmark to replace
  table-based fp64 estimates with measurements.
* **Manual override.**  A :class:`HardwareProfile` can be built by hand (for
  tests, clusters, or "plan for the target machine, not this one").
"""
from __future__ import annotations

import logging
import math
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Tuple

__all__ = [
    "DeviceInfo",
    "HardwareProfile",
    "detect_hardware",
    "calibrate_hardware",
    "recommended_device",
    "apply_runtime_settings",
    "apply_precision",
]

_GIB = 1024 ** 3
_log = logging.getLogger("physresearch.hardware")


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DeviceInfo:
    """
    One compute device.  ``None`` means *unknown*, never *zero*.

    Attributes
    ----------
    id                 : backend-native device string (``"cuda:0"``, ``"gpu"``,
                         ``"/GPU:0"``, ``"mps"``, ``"cpu"`` ...)
    kind               : ``"cpu" | "cuda" | "rocm" | "mps" | "tpu" | "gpu"``, or a
                         vendor accelerator reported by the framework
                         (``"xpu"``, ``"npu"``, ... for PaddlePaddle)
    total_memory       : bytes of device memory (system RAM for CPU / MPS)
    free_memory        : bytes currently free (other processes already counted)
    compute_capability : ``(major, minor)`` for NVIDIA GPUs
    fp64_ratio         : fp64 throughput / fp32 throughput.  Table-based
                         estimate unless ``measured`` is True.
    supports_fp64      : False for hardware with no usable float64 (MPS, TPU)
    supports_tf32/bf16 : tensor-core precision availability
    gflops_fp32/fp64   : measured matmul throughput (calibration only)
    measured           : True once ``gflops_*`` / ``fp64_ratio`` were measured
    """
    id: str
    kind: str
    name: str = ""
    total_memory: Optional[int] = None
    free_memory: Optional[int] = None
    compute_capability: Optional[Tuple[int, int]] = None
    fp64_ratio: Optional[float] = None
    supports_fp64: bool = True
    supports_tf32: bool = False
    supports_bf16: bool = False
    gflops_fp32: Optional[float] = None
    gflops_fp64: Optional[float] = None
    measured: bool = False

    @property
    def is_accelerator(self) -> bool:
        return self.kind != "cpu"


@dataclass(frozen=True)
class HardwareProfile:
    """
    Snapshot of the machine as seen by one backend.

    ``devices`` lists accelerators only; the host CPU is ``cpu``.  Memory
    figures on ``cpu`` already account for container (cgroup) limits.
    """
    backend: str
    cpu: DeviceInfo
    devices: Tuple[DeviceInfo, ...] = ()
    cpu_cores: int = 1                       # effective (affinity/cgroup aware)
    cpu_cores_physical: Optional[int] = None
    source: str = "detected"                 # "detected" | "calibrated" | "manual"
    notes: Tuple[str, ...] = ()

    # -- device lookup ------------------------------------------------------

    def all_devices(self) -> Tuple[DeviceInfo, ...]:
        return self.devices + (self.cpu,)

    def best_device(self, prefer: str = "memory") -> DeviceInfo:
        """
        The accelerator to plan for, else the CPU when there is none.

        ``prefer="memory"`` (default) picks the accelerator with the most free
        memory, which is what memory-fit sizing wants.  ``prefer="speed"``
        picks the one with the highest *measured* fp32 throughput; it needs a
        calibrated profile (:func:`calibrate_hardware` with ``all_devices=True``
        on a multi-GPU machine) and falls back to ``"memory"`` when any
        accelerator has no measurement.
        """
        if prefer not in ("memory", "speed"):
            raise ValueError("prefer must be 'memory' or 'speed'.")
        if not self.devices:
            return self.cpu
        if prefer == "speed" and all(d.gflops_fp32 for d in self.devices):
            return max(self.devices,
                       key=lambda d: (d.gflops_fp32, d.free_memory or d.total_memory or 0))
        return max(
            self.devices,
            key=lambda d: (d.free_memory or d.total_memory or 0,
                           d.compute_capability or (0, 0)),
        )

    def device_for(self, device_string: Optional[str]) -> DeviceInfo:
        """
        Map a backend's ``default_device()`` string to a :class:`DeviceInfo`.

        ``"cpu"``/``"/CPU:0"`` -> CPU; ``"cuda"``, ``"cuda:1"``, ``"gpu"``,
        ``"/GPU:0"`` -> the accelerator with that index (0 if unspecified);
        unknown strings fall back to the best device.
        """
        s = (device_string or "").strip().lower()
        if "cpu" in s:
            return self.cpu
        if not s:
            return self.best_device()
        for d in self.devices:
            if s == d.id.lower():
                return d
        for kind in ("mps", "tpu"):
            if kind in s:
                for d in self.devices:
                    if d.kind == kind:
                        return d
        m = re.search(r"(\d+)\s*$", s)
        idx = int(m.group(1)) if m else 0
        mk = re.match(r"/?([a-z_]+)", s)
        if mk and mk.group(1) not in ("gpu", "cuda", "rocm", "cpu"):
            same = [d for d in self.devices if d.kind == mk.group(1)]
            if same:                      # e.g. paddle "xpu:1", "npu:0"
                return same[min(idx, len(same) - 1)]
        gpus = [d for d in self.devices if d.kind in ("cuda", "rocm", "gpu")]
        if gpus:
            return gpus[min(idx, len(gpus) - 1)]
        return self.best_device()

    def memory_budget(
        self, device: Optional[DeviceInfo] = None, fraction: float = 0.6,
    ) -> Optional[int]:
        """
        Bytes training may plan to use on ``device`` (default: best device),
        or ``None`` if the device's memory is unknown.  ``fraction`` leaves
        headroom for the framework context, fragmentation and the estimator's
        own error.
        """
        d = device or self.best_device()
        mem = d.free_memory if d.free_memory is not None else d.total_memory
        return None if mem is None else int(mem * fraction)

    def recommended_device(self, backend: Optional[str] = None, prefer: str = "memory") -> str:
        """Best device as the string the given backend's constructor wants."""
        return _format_device(backend or self.backend, self.best_device(prefer), self)

    def summary(self) -> str:
        lines = [f"HardwareProfile[{self.backend}] ({self.source})"]
        c = self.cpu
        lines.append(
            f"  CPU : {c.name or 'cpu'}  cores={self.cpu_cores}"
            f"  RAM={_fmt_bytes(c.free_memory)} free / {_fmt_bytes(c.total_memory)}"
        )
        for d in self.devices:
            fp64 = ("none" if not d.supports_fp64 else
                    "?" if d.fp64_ratio is None else f"1/{round(1 / d.fp64_ratio)}"
                    if d.fp64_ratio < 1 else "1:1")
            lines.append(
                f"  {d.id:<7}: {d.name}  mem={_fmt_bytes(d.free_memory)} free / "
                f"{_fmt_bytes(d.total_memory)}  fp64={fp64}"
                f"{' (measured)' if d.measured else ''}"
            )
        for n in self.notes:
            lines.append(f"  note: {n}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _fmt_bytes(n: Optional[int]) -> str:
    return "?" if n is None else f"{n / _GIB:.1f} GiB"


def _read(path: str) -> Optional[str]:
    try:
        with open(path) as fh:
            return fh.read().strip()
    except OSError:
        return None


def _cgroup_memory() -> Tuple[Optional[int], Optional[int]]:
    """(limit, current usage) in bytes from cgroup v2 then v1; None if unbounded."""
    for lim_p, cur_p in (
        ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
        ("/sys/fs/cgroup/memory/memory.limit_in_bytes",
         "/sys/fs/cgroup/memory/memory.usage_in_bytes"),
    ):
        lim = _read(lim_p)
        if lim is None or lim == "max":
            continue
        try:
            lim_i = int(lim)
        except ValueError:
            continue
        if lim_i <= 0 or lim_i >= 1 << 60:   # v1 reports ~2**63 for "no limit"
            continue
        cur = _read(cur_p)
        return lim_i, int(cur) if cur and cur.isdigit() else None
    return None, None


def _cgroup_cpus() -> Optional[float]:
    v2 = _read("/sys/fs/cgroup/cpu.max")
    if v2:
        parts = v2.split()
        if parts and parts[0] != "max" and len(parts) == 2:
            try:
                return int(parts[0]) / int(parts[1])
            except (ValueError, ZeroDivisionError):
                pass
    q = _read("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
    p = _read("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
    try:
        if q and p and int(q) > 0:
            return int(q) / int(p)
    except (ValueError, ZeroDivisionError):
        pass
    return None


def _windows_memory() -> Tuple[Optional[int], Optional[int]]:
    """(total, available) physical RAM via ``GlobalMemoryStatusEx``; no psutil needed."""
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        st = MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):  # type: ignore[attr-defined]
            return None, None
        return int(st.ullTotalPhys), int(st.ullAvailPhys)
    except Exception:
        _log.debug("GlobalMemoryStatusEx failed", exc_info=True)
        return None, None


def _parse_vm_stat(text: str) -> Optional[int]:
    """Reclaimable bytes (free + inactive + speculative pages) from macOS ``vm_stat`` output."""
    m = re.search(r"page size of (\d+) bytes", text)
    if not m:
        return None
    page = int(m.group(1))
    pages = 0
    seen = False
    for key in ("free", "inactive", "speculative"):
        mm = re.search(rf"^Pages {key}:\s+(\d+)", text, re.M)
        if mm:
            pages += int(mm.group(1))
            seen = True
    return pages * page if seen else None


def _darwin_available_memory() -> Optional[int]:
    exe = shutil.which("vm_stat")
    if not exe:
        return None
    try:
        out = subprocess.run([exe], capture_output=True, text=True, timeout=5, check=True).stdout
    except Exception:
        _log.debug("vm_stat failed", exc_info=True)
        return None
    return _parse_vm_stat(out)


def _system_memory() -> Tuple[Optional[int], Optional[int]]:
    """(total, available) bytes, bounded by any cgroup limit."""
    total = avail = None
    try:
        import psutil  # optional
        vm = psutil.virtual_memory()
        total, avail = int(vm.total), int(vm.available)
    except Exception:
        txt = _read("/proc/meminfo")
        if txt:
            def grab(key: str) -> Optional[int]:
                m = re.search(rf"^{key}:\s+(\d+)\s+kB", txt, re.M)
                return int(m.group(1)) * 1024 if m else None
            total, avail = grab("MemTotal"), grab("MemAvailable")
        if total is None and sys.platform == "win32":
            total, avail = _windows_memory()
        if total is None:
            try:
                total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
            except (ValueError, OSError, AttributeError):
                pass
        if avail is None and sys.platform == "darwin":
            avail = _darwin_available_memory()
    lim, cur = _cgroup_memory()
    if lim is not None:
        total = lim if total is None else min(total, lim)
        room = lim - cur if cur is not None else lim
        avail = room if avail is None else min(avail, room)
    return total, avail


def _windows_affinity_count() -> Optional[int]:
    """Logical CPUs this process may run on (``os.cpu_count`` ignores affinity on Windows)."""
    if sys.platform != "win32":
        return None
    try:
        try:
            import psutil
            return len(psutil.Process().cpu_affinity()) or None
        except Exception:
            pass
        import ctypes
        k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        proc, sysmask = ctypes.c_size_t(), ctypes.c_size_t()
        if k32.GetProcessAffinityMask(ctypes.c_void_p(k32.GetCurrentProcess()),
                                      ctypes.byref(proc), ctypes.byref(sysmask)):
            return bin(proc.value).count("1") or None
    except Exception:
        _log.debug("affinity probe failed", exc_info=True)
    return None


def _parse_physical_cores(cpuinfo: str) -> Optional[int]:
    """Distinct (physical id, core id) pairs in ``/proc/cpuinfo``; None when not reported (e.g. ARM)."""
    pairs = set()
    for block in cpuinfo.split("\n\n"):
        pid = re.search(r"^physical id\s*:\s*(\d+)", block, re.M)
        cid = re.search(r"^core id\s*:\s*(\d+)", block, re.M)
        if pid and cid:
            pairs.add((pid.group(1), cid.group(1)))
    return len(pairs) or None


def _cpu_supports_bf16() -> bool:
    """True when ``/proc/cpuinfo`` lists AVX512-BF16 or AMX-BF16 (Linux only; False means unknown/no)."""
    txt = _read("/proc/cpuinfo")
    if not txt:
        return False
    m = re.search(r"^flags\s*:\s*(.+)$", txt, re.M)
    flags = set(m.group(1).split()) if m else set()
    return bool(flags & {"avx512_bf16", "amx_bf16"})


def _cpu_counts() -> Tuple[int, Optional[int]]:
    """(effective cores honouring affinity + cgroup quota, physical cores)."""
    try:
        logical = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        logical = _windows_affinity_count() or os.cpu_count() or 1
    quota = _cgroup_cpus()
    effective = max(1, min(logical, math.ceil(quota))) if quota else logical
    physical = None
    try:
        import psutil
        physical = psutil.cpu_count(logical=False)
    except Exception:
        pass
    if physical is None:
        physical = _parse_physical_cores(_read("/proc/cpuinfo") or "")
    return effective, physical


def _cpu_name() -> str:
    import platform
    txt = _read("/proc/cpuinfo")
    if txt:
        m = re.search(r"model name\s*:\s*(.+)", txt)
        if m:
            return m.group(1).strip()
    return platform.processor() or platform.machine() or "cpu"


# P100, V100, A100/A30, H100/H200, B200: full-rate FP64 data-centre parts.
_FP64_HALF_RATE = frozenset({(6, 0), (7, 0), (8, 0), (9, 0), (10, 0)})
# Blackwell Ultra (B300, cc 10.3) trades FP64 for low-precision throughput; treat it like a consumer
# part until measured.  Table values are estimates -- calibrate_hardware() replaces them.
_FP64_REDUCED = {(10, 3): 1 / 64}


def _fp64_ratio_for_capability(cc: Tuple[int, int]) -> float:
    """
    fp64:fp32 throughput by NVIDIA compute capability.  A coarse table:
    data-centre parts run fp64 at 1/2 rate, consumer parts at 1/32-1/64.
    :func:`calibrate_hardware` replaces this with a measurement.
    """
    if cc in _FP64_HALF_RATE:
        return 0.5
    if cc in _FP64_REDUCED:
        return _FP64_REDUCED[cc]
    if cc[0] >= 8:                         # Ampere/Ada consumer, Blackwell consumer
        return 1 / 64
    return 1 / 32                          # Maxwell/Pascal/Turing consumer


_SMI_CACHE: Dict[Tuple[str, Optional[str]], Tuple[float, List[Dict[str, Any]]]] = {}
_SMI_TTL_S = 2.0      # several callers detect hardware back-to-back; do not spawn nvidia-smi for each


def _clear_smi_cache() -> None:
    _SMI_CACHE.clear()


def _smi_run(exe: str, fields: List[str]) -> Optional[List[Dict[str, str]]]:
    try:
        out = subprocess.run(
            [exe, f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout
    except Exception as exc:
        _log.debug("nvidia-smi query %s failed: %s", fields, exc)
        return None
    rows = []
    for line in out.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == len(fields):
            rows.append(dict(zip(fields, parts)))
    return rows


def _nvidia_smi(max_age: float = _SMI_TTL_S) -> List[Dict[str, Any]]:
    """
    Fallback for frameworks that cannot report total/free memory.

    Rows are renumbered into the framework's logical order (honouring
    ``CUDA_VISIBLE_DEVICES`` as an index list or as ``GPU-...`` UUIDs).  Results
    are cached for ``max_age`` seconds.
    """
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    key = (exe, vis)
    hit = _SMI_CACHE.get(key)
    if hit is not None and time.monotonic() - hit[0] <= max_age:
        return [dict(r) for r in hit[1]]
    rows = _nvidia_smi_uncached(exe, vis)
    _SMI_CACHE[key] = (time.monotonic(), rows)
    return [dict(r) for r in rows]


def _nvidia_smi_uncached(exe: str, vis: Optional[str]) -> List[Dict[str, Any]]:
    base = ["index", "name", "memory.total", "memory.free"]
    # ``compute_cap`` is missing on older drivers and makes the whole query fail, so degrade field by field.
    raw = None
    for fields in (base + ["compute_cap", "uuid"], base + ["uuid"], base):
        raw = _smi_run(exe, fields)
        if raw is not None:
            break
    if not raw:
        return []
    rows: List[Dict[str, Any]] = []
    for r in raw:
        try:
            cc = None
            if r.get("compute_cap"):
                parts = tuple(int(x) for x in r["compute_cap"].split("."))
                cc = parts if len(parts) == 2 else None
            rows.append(dict(index=int(r["index"]), name=r["name"],
                             total=int(float(r["memory.total"]) * 1024 ** 2),
                             free=int(float(r["memory.free"]) * 1024 ** 2),
                             cc=cc, uuid=r.get("uuid")))
        except ValueError:
            continue
    if vis is not None:
        toks = [t.strip() for t in vis.split(",")]
        if vis.strip() in ("", "-1"):
            rows = []
        elif all(re.fullmatch(r"\d+", t) for t in toks):
            by_idx = {r["index"]: r for r in rows}
            rows = [by_idx[int(t)] for t in toks if int(t) in by_idx]
        elif all(t.upper().startswith("GPU-") for t in toks):
            if any(r.get("uuid") for r in rows):
                picked = []
                for t in toks:   # CUDA accepts any unambiguous UUID prefix
                    hit = [r for r in rows if r.get("uuid") and r["uuid"].upper().startswith(t.upper())]
                    if len(hit) == 1:
                        picked.append(hit[0])
                rows = picked
            else:
                _log.debug("CUDA_VISIBLE_DEVICES uses UUIDs but nvidia-smi reports none; ignoring GPUs")
                rows = []
        else:
            _log.debug("unsupported CUDA_VISIBLE_DEVICES form %r (MIG?); not filtering", vis)
    # Frameworks number the devices they can see 0..n-1 (logical order), while
    # nvidia-smi reports physical indices. Renumber so that "device i of the
    # framework" finds its own row; without this, CUDA_VISIBLE_DEVICES=1 made
    # the jax / tensorflow / paddle detectors look up the wrong GPU (or none).
    for logical, row in enumerate(rows):
        row["physical_index"] = row["index"]
        row["index"] = logical
    return rows


def _cuda_device(i: int, name: str, total: Optional[int], free: Optional[int],
                 cc: Optional[Tuple[int, int]], kind: str = "cuda",
                 dev_id: Optional[str] = None, bf16: Optional[bool] = None) -> DeviceInfo:
    return DeviceInfo(
        id=dev_id or f"cuda:{i}", kind=kind, name=name,
        total_memory=total, free_memory=free, compute_capability=cc,
        fp64_ratio=_fp64_ratio_for_capability(cc) if (cc and kind == "cuda") else None,
        supports_tf32=bool(cc and cc[0] >= 8 and kind == "cuda"),
        supports_bf16=bool(cc and cc[0] >= 8 and kind == "cuda") if bf16 is None else bf16,
    )


# ---------------------------------------------------------------------------
# Per-backend detectors  (each returns a list of accelerator DeviceInfo)
# ---------------------------------------------------------------------------

def _detect_torch(cpu: DeviceInfo) -> List[DeviceInfo]:
    import torch
    devs: List[DeviceInfo] = []
    if torch.cuda.is_available():
        hip = bool(getattr(torch.version, "hip", None))
        smi = None
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            free = total = None
            if not hip:
                # torch.cuda.mem_get_info creates a CUDA context (hundreds of MB) on that device, so
                # ask nvidia-smi first.  Torch orders devices fastest-first by default while nvidia-smi
                # uses PCI order, so only trust a row whose name and size match this device.
                smi = smi if smi is not None else _nvidia_smi()
                row = next((r for r in smi if r["index"] == i), None)
                if (row and row["name"].lower() == str(p.name).lower()
                        and abs(row["total"] - int(p.total_memory)) <= 0.05 * row["total"]):
                    free, total = row["free"], int(p.total_memory)
            if free is None:
                try:
                    free, total = torch.cuda.mem_get_info(i)
                except Exception:
                    free, total = None, int(p.total_memory)
            cc = (int(p.major), int(p.minor))
            bf16 = None
            if hip:
                try:
                    bf16 = bool(torch.cuda.is_bf16_supported())
                except Exception:
                    bf16 = None
            d = _cuda_device(i, p.name, int(total), None if free is None else int(free),
                             cc, kind="rocm" if hip else "cuda", bf16=bf16)
            if hip:   # ROCm: capability numbers are gfx-arch, not NVIDIA's
                d = replace(d, compute_capability=None)
            devs.append(d)
    xpu = getattr(torch, "xpu", None)
    try:
        if xpu is not None and xpu.is_available():       # Intel GPUs (torch >= 2.5)
            for i in range(xpu.device_count()):
                p = xpu.get_device_properties(i)
                total = int(getattr(p, "total_memory", 0)) or None
                free = None
                try:
                    f_, t_ = xpu.mem_get_info(i)
                    free, total = int(f_), int(t_)
                except Exception:
                    pass
                devs.append(DeviceInfo(id=f"xpu:{i}", kind="xpu", name=str(getattr(p, "name", "Intel GPU")),
                                       total_memory=total, free_memory=free,
                                       supports_fp64=bool(getattr(p, "has_fp64", True)),
                                       supports_bf16=True))
    except Exception:
        _log.debug("torch.xpu probe failed", exc_info=True)
    mps = getattr(getattr(torch, "backends", None), "mps", None)
    if mps is not None and mps.is_available():
        total = cpu.total_memory
        try:
            total = int(torch.mps.recommended_max_memory())
        except Exception:
            pass
        devs.append(DeviceInfo(id="mps", kind="mps", name="Apple GPU (unified memory)",
                               total_memory=total, free_memory=cpu.free_memory,
                               supports_fp64=False, fp64_ratio=None))
    return devs


def _detect_jax(cpu: DeviceInfo) -> List[DeviceInfo]:
    import jax
    devs: List[DeviceInfo] = []
    smi = None
    for d in jax.devices():
        plat = d.platform.lower()
        if plat == "cpu":
            continue
        total = free = None
        try:
            st = d.memory_stats() or {}
            if "bytes_limit" in st:
                total = int(st["bytes_limit"])
                free = total - int(st.get("bytes_in_use", 0))
        except Exception:
            pass
        name = getattr(d, "device_kind", plat)
        cc = None
        raw = getattr(d, "compute_capability", None)
        if isinstance(raw, str) and re.fullmatch(r"\d+\.\d+", raw):
            cc = tuple(int(x) for x in raw.split("."))
        if plat in ("gpu", "cuda") and (total is None or cc is None):
            smi = smi if smi is not None else _nvidia_smi()
            row = next((r for r in smi if r["index"] == d.id), None)
            if row:
                total = total if total is not None else row["total"]
                free = free if free is not None else row["free"]
                cc = cc or row["cc"]
        if plat == "tpu":
            devs.append(DeviceInfo(id=f"tpu:{d.id}", kind="tpu", name=str(name),
                                   total_memory=total, free_memory=free,
                                   supports_fp64=False, supports_bf16=True))
        elif plat == "metal":
            devs.append(DeviceInfo(id="mps", kind="mps", name=str(name),
                                   total_memory=total or cpu.total_memory,
                                   free_memory=free or cpu.free_memory,
                                   supports_fp64=False))
        else:
            kind = "rocm" if plat == "rocm" else "cuda"
            devs.append(_cuda_device(int(d.id), str(name), total, free, cc,
                                     kind=kind, dev_id=f"{plat}:{d.id}"))
    return devs


def _detect_tf(cpu: DeviceInfo) -> List[DeviceInfo]:
    import tensorflow as tf
    devs: List[DeviceInfo] = []
    smi = None
    rocm = False
    try:
        rocm = bool(tf.sysconfig.get_build_info().get("is_rocm_build", False))
    except Exception:
        pass
    for i, g in enumerate(tf.config.list_physical_devices("GPU")):
        name, cc = "GPU", None
        try:
            det = tf.config.experimental.get_device_details(g)
            name = det.get("device_name", name)
            cc = tuple(det["compute_capability"]) if "compute_capability" in det else None
        except Exception:
            pass
        total = free = None
        if rocm:   # no nvidia-smi on AMD; capability numbers are not NVIDIA's
            devs.append(_cuda_device(i, name, None, None, None, kind="rocm", dev_id=f"/GPU:{i}"))
            continue
        smi = smi if smi is not None else _nvidia_smi()   # TF has no total/free API
        row = next((r for r in smi if r["index"] == i), None)
        if row:
            total, free = row["total"], row["free"]
            cc = cc or row["cc"]
        if row is None and cc is None and "apple" in name.lower():
            devs.append(DeviceInfo(id="/GPU:0", kind="mps", name=name,
                                   total_memory=cpu.total_memory,
                                   free_memory=cpu.free_memory, supports_fp64=False))
        else:
            devs.append(_cuda_device(i, name, total, free, cc, dev_id=f"/GPU:{i}"))
    try:
        for i, _ in enumerate(tf.config.list_physical_devices("TPU")):
            devs.append(DeviceInfo(id=f"/TPU:{i}", kind="tpu", name="TPU",
                                   supports_fp64=False, supports_bf16=True))
    except Exception:
        pass
    return devs


def _detect_paddle(cpu: DeviceInfo) -> List[DeviceInfo]:
    """CUDA and ROCm GPUs, plus Kunlun XPU and other plug-in devices (NPU, ...).

    Every probe is optional: Paddle's device API differs between releases, so
    anything missing simply leaves that field unknown (``None``).
    """
    import paddle
    pdev = paddle.device
    devs: List[DeviceInfo] = []

    def has(flag: str) -> bool:
        fn = getattr(pdev, flag, None)
        try:
            return bool(fn()) if fn is not None else False
        except Exception:
            return False

    rocm = has("is_compiled_with_rocm")
    if has("is_compiled_with_cuda") or rocm:
        try:
            count = int(pdev.cuda.device_count())
        except Exception:
            count = 0
        smi = None
        for i in range(count):
            name, total, free, cc = "GPU", None, None, None
            try:
                p = pdev.cuda.get_device_properties(i)
                name, total = p.name, int(p.total_memory)
                if not rocm:
                    cc = (int(p.major), int(p.minor))
            except Exception:
                pass
            mem_info = getattr(pdev.cuda, "mem_get_info", None)   # newer releases
            if mem_info is not None:
                try:
                    f_, t_ = mem_info(i)
                    free, total = int(f_), (total if total is not None else int(t_))
                except Exception:
                    free = None
            if not rocm and (free is None or total is None or cc is None):
                smi = smi if smi is not None else _nvidia_smi()
                row = next((r for r in smi if r["index"] == i), None)
                if row:
                    name = name if name != "GPU" else row["name"]
                    total = total if total is not None else row["total"]
                    free = free if free is not None else row["free"]
                    cc = cc or row["cc"]
            devs.append(_cuda_device(i, name, total, free, cc,
                                     kind="rocm" if rocm else "cuda", dev_id=f"gpu:{i}"))
    if has("is_compiled_with_xpu"):
        try:
            n_xpu = int(pdev.xpu.device_count())
        except Exception:
            n_xpu = 0
        for i in range(n_xpu):
            devs.append(DeviceInfo(id=f"xpu:{i}", kind="xpu", name="Kunlun XPU"))
    try:
        for ident in (getattr(pdev, "get_available_custom_device", lambda: [])() or []):
            ident = str(ident)
            devs.append(DeviceInfo(id=ident, kind=ident.split(":")[0], name=f"{ident.split(':')[0]} (plug-in)"))
    except Exception:
        pass
    return devs


_DETECTORS = {
    "torch": _detect_torch, "pytorch": _detect_torch,
    "jax": _detect_jax,
    "tensorflow": _detect_tf, "tf": _detect_tf,
    "paddle": _detect_paddle, "paddlepaddle": _detect_paddle,
}


def _format_device(backend: str, dev: DeviceInfo, profile: Optional[HardwareProfile] = None) -> str:
    """Render a device as the string the backend constructor accepts."""
    b = backend.lower()
    if b in ("torch", "pytorch"):
        return dev.id if dev.kind != "cpu" else "cpu"
    if b == "jax":
        return "cpu" if dev.kind == "cpu" else ("tpu" if dev.kind == "tpu" else "gpu")
    if b in ("tensorflow", "tf"):
        if dev.kind == "cpu":
            return "/CPU:0"
        return dev.id if dev.id.startswith("/") else "/GPU:0"
    if b in ("paddle", "paddlepaddle"):
        return "cpu" if dev.kind == "cpu" else dev.id
    return dev.id


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def detect_hardware(backend: str = "torch") -> HardwareProfile:
    """
    Inspect the machine as the given backend sees it.  Never raises.

    The framework behind ``backend`` is imported if present; if it is not
    installed the profile simply lists no accelerators (CPU only).
    """
    notes: List[str] = []
    cores, physical = _cpu_counts()
    total, avail = _system_memory()
    cpu = DeviceInfo(
        id="cpu", kind="cpu", name=_cpu_name(), total_memory=total,
        free_memory=avail, fp64_ratio=0.5, supports_tf32=False, supports_bf16=_cpu_supports_bf16(),
    )
    devs: List[DeviceInfo] = []
    det = _DETECTORS.get(str(backend).lower())
    if det is None:
        notes.append(f"unknown backend {backend!r}; reporting CPU only")
    else:
        try:
            devs = det(cpu)
        except ImportError:
            notes.append(f"backend {backend!r} is not installed; reporting CPU only")
        except Exception as exc:  # a broken driver must not break training setup
            _log.debug("accelerator probe failed", exc_info=True)
            notes.append(f"accelerator probe failed ({type(exc).__name__}: {exc}); reporting CPU only")
    return HardwareProfile(
        backend=str(backend).lower(), cpu=cpu, devices=tuple(devs),
        cpu_cores=cores, cpu_cores_physical=physical, notes=tuple(notes),
    )


def recommended_device(backend: str = "torch") -> str:
    """Shortcut: ``detect_hardware(backend).recommended_device()``."""
    return detect_hardware(backend).recommended_device()


# -- calibration ------------------------------------------------------------

def _bench(fn, sync, budget_s: float) -> float:
    """Median-ish seconds per call of ``fn`` within about ``budget_s``."""
    fn(); sync()                                       # warm-up / compile
    times: List[float] = []
    t_end = time.perf_counter() + budget_s
    while time.perf_counter() < t_end or len(times) < 3:
        t0 = time.perf_counter()
        fn(); sync()
        times.append(time.perf_counter() - t0)
        if len(times) >= 50:
            break
    times.sort()
    return times[len(times) // 2]


def _matmul_gflops(backend: str, dev: DeviceInfo, dtype: str, n: int, budget_s: float) -> Optional[float]:
    b = backend.lower()
    flops = 2.0 * n ** 3
    np_dt = "float64" if dtype == "float64" else "float32"
    if b in ("torch", "pytorch"):
        import torch
        td = torch.float64 if dtype == "float64" else torch.float32
        device = _format_device(b, dev)
        a = torch.randn(n, n, dtype=td, device=device)
        c = torch.randn(n, n, dtype=td, device=device)
        def sync():
            if device.startswith("cuda"):
                torch.cuda.synchronize(device)
            elif device == "mps":
                torch.mps.synchronize()
        # Measure true fp32 rate, not TF32: calibration decides fp32-vs-fp64 policy.
        prev = None
        if device.startswith("cuda"):
            prev = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = False
        try:
            return flops / _bench(lambda: a @ c, sync, budget_s) / 1e9
        finally:
            if prev is not None:
                torch.backends.cuda.matmul.allow_tf32 = prev
    if b == "jax":
        import jax, jax.numpy as jnp
        if dtype == "float64" and not jax.config.jax_enable_x64:
            return None   # x64 is a process-global switch; calibration will not flip it
        platform = {"cpu": "cpu", "tpu": "tpu"}.get(dev.kind, "gpu")
        target = jax.devices(platform)[0]
        a = jax.device_put(jnp.ones((n, n), dtype=np_dt), target)
        # Measure true fp32, not TF32/bf16 passes: calibration decides the
        # fp32-vs-fp64 policy (same rule as the torch branch).
        f = jax.jit(lambda x, y: jnp.matmul(x, y, precision=jax.lax.Precision.HIGHEST))
        out = {}
        def run():
            out["v"] = f(a, a)
        return flops / _bench(run, lambda: out["v"].block_until_ready(), budget_s) / 1e9
    if b in ("tensorflow", "tf"):
        import tensorflow as tf
        prev_tf32 = None
        try:
            prev_tf32 = bool(tf.config.experimental.tensor_float_32_execution_enabled())
            tf.config.experimental.enable_tensor_float_32_execution(False)   # true fp32
        except Exception:
            prev_tf32 = None
        try:
            with tf.device(_format_device(b, dev)):
                a = tf.random.normal((n, n), dtype=tf.float64 if dtype == "float64" else tf.float32)
                out = {}
                def run():
                    out["v"] = tf.matmul(a, a)
                # Reading one element waits for the matmul without copying the
                # whole result back, which would dominate the timing on a GPU.
                return flops / _bench(run, lambda: out["v"][0, 0].numpy(), budget_s) / 1e9
        finally:
            if prev_tf32 is not None:
                try:
                    tf.config.experimental.enable_tensor_float_32_execution(prev_tf32)
                except Exception:
                    pass
    if b in ("paddle", "paddlepaddle"):
        import paddle
        prev_dev = paddle.device.get_device()
        flag = "FLAGS_enable_cublas_tensor_op_math"      # TF32 for cuBLAS matmuls
        prev_flag = None
        try:
            prev_flag = paddle.get_flags([flag])[flag]
            paddle.set_flags({flag: False})               # true fp32
        except Exception:
            prev_flag = None
        paddle.set_device(_format_device(b, dev))
        try:
            a = paddle.randn([n, n], dtype=np_dt)
            out = {}
            def run():
                out["v"] = paddle.matmul(a, a)
            return flops / _bench(run, lambda: out["v"][0, 0].numpy(), budget_s) / 1e9
        finally:
            paddle.set_device(prev_dev)
            if prev_flag is not None:
                try:
                    paddle.set_flags({flag: prev_flag})
                except Exception:
                    pass
    return None


def calibrate_hardware(
    profile: Optional[HardwareProfile] = None,
    *,
    backend: Optional[str] = None,
    seconds: float = 0.5,
    all_devices: bool = False,
) -> HardwareProfile:
    """
    Measure fp32 and fp64 matmul throughput on the best device (and the CPU)
    and replace the table-based fp64 ratios with measured ones.

    Costs roughly ``4 * seconds`` of wall time (two dtypes on each of the best
    accelerator and the CPU).  With ``all_devices=True`` every accelerator is
    measured, adding about ``2 * seconds`` per extra device.  Any failure leaves
    the corresponding device unchanged; the call never raises.

    Parameters
    ----------
    profile     : profile to refine (default: ``detect_hardware(backend)``)
    backend     : backend name when ``profile`` is None
    seconds     : time budget per measurement
    all_devices : measure every accelerator, not just the best one
                  (needed for ``best_device(prefer="speed")``)
    """
    prof = profile or detect_hardware(backend or "torch")
    notes = list(prof.notes)

    def measure(dev: DeviceInfo) -> DeviceInfo:
        n = 768 if dev.kind == "cpu" else 2048     # smaller CPU matrices are dominated by launch overhead
        try:
            g32 = _matmul_gflops(prof.backend, dev, "float32", n, seconds)
            g64 = None if not dev.supports_fp64 else _matmul_gflops(prof.backend, dev, "float64", n, seconds)
        except Exception as exc:
            notes.append(f"calibration of {dev.id} failed ({type(exc).__name__}); keeping table values")
            return dev
        if not g32:
            return dev
        ratio = (g64 / g32) if g64 else dev.fp64_ratio
        return replace(dev, gflops_fp32=g32, gflops_fp64=g64,
                       fp64_ratio=ratio, measured=g64 is not None)

    if all_devices or not prof.devices:
        targets = {d.id for d in prof.devices}
    else:
        targets = {prof.best_device().id}
        notes.append(f"calibrated {sorted(targets)[0]} only; pass all_devices=True to measure the others"
                     if len(prof.devices) > 1 else "")
        notes = [n for n in notes if n]
    devices = tuple(measure(d) if d.id in targets else d for d in prof.devices)
    cpu = measure(prof.cpu)
    return replace(prof, devices=devices, cpu=cpu, source="calibrated", notes=tuple(notes))


# -- applying a plan ---------------------------------------------------------

_THREADPOOL_HANDLE: Any = None     # keeps a threadpoolctl limit alive for the process


def _limit_blas_threads(n: int) -> bool:
    """Cap native BLAS/OpenMP thread pools with ``threadpoolctl`` if installed."""
    global _THREADPOOL_HANDLE
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        return False
    _THREADPOOL_HANDLE = threadpool_limits(limits=int(n))
    return True


def apply_runtime_settings(backend: Any, training: Any) -> List[str]:
    """
    Apply the hardware-derived fields of a ``TrainingConfig`` to the running
    framework.  Fields that are ``None`` ("unmanaged") are left untouched, so
    this is a no-op for configs made without a hardware profile.

    ====================  ============================  ==============================
    backend               ``allow_tf32``                ``num_threads``
    ====================  ============================  ==============================
    torch                 matmul + cuDNN TF32 flags     ``torch.set_num_threads``
    jax                   default matmul precision      not applicable (XLA owns its
                                                        pool; set XLA flags before import)
    tensorflow            ``enable_tensor_float_32_     intra-op thread pool
                          execution``
    paddle                cuBLAS tensor-op-math flag    ``paddle.set_num_threads`` when
                                                        present, else ``threadpoolctl``
    ====================  ============================  ==============================

    Settings the framework refuses (for example TensorFlow thread pools after
    initialisation) are skipped; the return value lists what was actually
    applied.
    """
    applied: List[str] = []
    name = str(getattr(backend, "name", "")).lower()
    tf32 = getattr(training, "allow_tf32", None)
    threads = getattr(training, "num_threads", None)

    def attempt(label: str, fn: Any) -> None:
        try:
            if fn() is not False:
                applied.append(label)
        except Exception:
            _log.debug("could not apply %s", label, exc_info=True)   # e.g. TF thread pools already initialised

    if name == "torch":
        if tf32 is not None:
            attempt(f"tf32={bool(tf32)}", lambda: backend.configure(enable_tf32=bool(tf32)))
        if threads:
            def _t() -> None:
                import torch
                torch.set_num_threads(int(threads))
            attempt(f"threads={int(threads)}", _t)
    elif name == "jax":
        if tf32 is not None:
            attempt(f"matmul_precision={'tensorfloat32' if tf32 else 'highest'}",
                    lambda: backend.configure(enable_tf32=bool(tf32)))
    elif name == "tensorflow":
        if tf32 is not None:
            attempt(f"tf32={bool(tf32)}", lambda: backend.configure(enable_tf32=bool(tf32)))
        if threads:
            def _t() -> None:
                import tensorflow as tf
                tf.config.threading.set_intra_op_parallelism_threads(int(threads))
            attempt(f"threads={int(threads)}", _t)
    elif name in ("paddle", "paddlepaddle"):
        if tf32 is not None:
            attempt(f"tf32={bool(tf32)}", lambda: backend.configure(enable_tf32=bool(tf32)))
        if threads:
            def _t() -> bool:
                import paddle
                setter = getattr(paddle, "set_num_threads", None)
                if setter is not None:
                    setter(int(threads))
                    return True
                return _limit_blas_threads(int(threads))
            attempt(f"threads={int(threads)}", _t)
    return applied


def apply_precision(backend: Any, dtype: str = "float64") -> None:
    """
    Make ``backend`` create tensors in ``dtype`` (``"float32"`` or ``"float64"``).

    Call this **before** building the model and sampling points: tensors that
    already exist keep their dtype, and ``TrainingConfig.dtype`` alone cannot
    change them.  For JAX, ``"float64"`` also switches on x64 (a process-wide
    setting that must precede array creation).
    """
    if dtype not in ("float32", "float64"):
        raise ValueError("dtype must be 'float32' or 'float64'.")
    name = str(getattr(backend, "name", "")).lower()
    if name == "torch":
        import torch
        backend.configure(dtype=getattr(torch, dtype))
    elif name == "jax":
        import jax.numpy as jnp
        if dtype == "float64":
            backend.configure(enable_x64=True)
        backend.configure(dtype=getattr(jnp, dtype))
    elif name == "tensorflow":
        import tensorflow as tf
        backend.configure(dtype=getattr(tf, dtype))
    elif name in ("paddle", "paddlepaddle"):
        backend.configure(dtype=dtype)
    else:
        raise ValueError(f"apply_precision: unsupported backend {name!r}.")