"""Readers and writers for experimental data.

Every reader returns a :class:`Dataset` (or an :class:`ImageStack` for camera data): the independent
variable ``x``, the measurement ``y``, optional ``xerr`` / ``yerr``, extra named ``columns``, parsed ``meta``
data (header comments, HDF5/NetCDF attributes, FITS cards, instrument settings) and units.

======================  ==============================================================  =================
Function                Formats                                                         Needs
======================  ==============================================================  =================
:func:`read_csv`        CSV/TSV/whitespace tables, ``# key: value`` metadata, units in  nothing
                        headers (``t [s]``), decimal commas, missing values
:func:`read_hdf5`       HDF5 (datasets, attributes)                                     ``h5py``
:func:`read_netcdf`     NetCDF3 and NetCDF4 (scale/offset/fill applied)                 ``netCDF4``, or
                                                                                        ``scipy`` / ``h5py``
:func:`read_fits`       FITS images and ASCII-free binary tables                        nothing (built in)
:func:`read_root`       CERN ROOT trees                                                 ``uproot``
:func:`read_oscilloscope`  Tektronix, Rigol, Keysight/Agilent, LeCroy and generic        nothing
                        scope CSV exports
:func:`read_spectrometer`  Ocean Optics/OceanView text, JCAMP-DX (uncompressed), generic  nothing
                        two-column spectra
:func:`read_image_stack`   folders / cubes of ``.npy``, ``.fits``, ``.png``, ``.tif``     PIL/tifffile for tif
:func:`read`            dispatches on the file extension
======================  ==============================================================  =================
"""
from __future__ import annotations

import csv
import io as _io
import os
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

__all__ = [
    "Dataset", "ImageStack", "read", "read_csv", "write_csv", "read_hdf5", "list_hdf5", "read_netcdf",
    "read_fits", "read_root", "read_oscilloscope", "read_spectrometer", "read_image_stack",
]

PathLike = Union[str, "os.PathLike[str]"]
_MISSING = {"", "na", "n/a", "nan", "--", "null", "none", "-nan", "#n/a", "inf?"}
_XNAMES = ("x", "t", "time", "wavelength", "lambda", "wavenumber", "freq", "frequency", "energy", "position",
           "angle", "theta", "2theta", "channel", "temperature")
_YNAMES = ("y", "signal", "intensity", "counts", "count", "voltage", "volt", "value", "amplitude", "absorbance",
           "transmission", "reflectance", "ch1")
_YERR = ("yerr", "y_err", "err", "error", "sigma", "dy", "y_sigma", "uncertainty", "sy", "ey", "y_error")
_XERR = ("xerr", "x_err", "dx", "x_sigma", "sx", "ex", "x_error")


# ============================================================================= containers
@dataclass
class Dataset:
    """One measured curve with optional uncertainties and context.

    ``x``/``y`` are 1-D for curves; ``y`` may be an N-D array for images read with :func:`read_fits`.
    ``columns`` holds every column read (including those used as x/y). ``units`` maps column name to unit
    string; ``x_unit`` / ``y_unit`` are shortcuts.
    """

    x: Optional[np.ndarray] = None
    y: Optional[np.ndarray] = None
    yerr: Optional[np.ndarray] = None
    xerr: Optional[np.ndarray] = None
    columns: Dict[str, np.ndarray] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)
    units: Dict[str, str] = field(default_factory=dict)
    x_label: str = "x"
    y_label: str = "y"
    name: str = ""
    source: str = ""

    def __post_init__(self) -> None:
        for k in ("x", "y", "yerr", "xerr"):
            v = getattr(self, k)
            if v is not None:
                setattr(self, k, np.asarray(v))

    def __len__(self) -> int:
        return 0 if self.y is None else int(np.shape(self.y)[0])

    @property
    def x_unit(self) -> str:
        return self.units.get(self.x_label, "")

    @property
    def y_unit(self) -> str:
        return self.units.get(self.y_label, "")

    def copy(self) -> "Dataset":
        import copy
        return copy.deepcopy(self)

    def _apply(self, idx: Any) -> "Dataset":
        d = self.copy()
        for k in ("x", "y", "yerr", "xerr"):
            v = getattr(d, k)
            if v is not None and np.ndim(v) >= 1 and np.shape(v)[0] == len(self):
                setattr(d, k, v[idx])
        d.columns = {k: (v[idx] if np.ndim(v) >= 1 and np.shape(v)[0] == len(self) else v)
                     for k, v in d.columns.items()}
        return d

    def sorted(self) -> "Dataset":
        """Copy ordered by increasing ``x``."""
        if self.x is None:
            raise ValueError("no x to sort by")
        return self._apply(np.argsort(self.x, kind="stable"))

    def select(self, mask: Any) -> "Dataset":
        """Copy restricted to a boolean mask / index array / slice."""
        return self._apply(mask)

    def between(self, lo: Optional[float] = None, hi: Optional[float] = None) -> "Dataset":
        """Copy restricted to ``lo <= x <= hi``."""
        m = np.ones(len(self), dtype=bool)
        if lo is not None:
            m &= self.x >= lo
        if hi is not None:
            m &= self.x <= hi
        return self.select(m)

    def dropna(self) -> "Dataset":
        """Copy without points where x, y or the errors are not finite."""
        m = np.ones(len(self), dtype=bool)
        for k in ("x", "y", "yerr", "xerr"):
            v = getattr(self, k)
            if v is not None and np.issubdtype(np.asarray(v).dtype, np.number):
                m &= np.isfinite(v.reshape(len(self), -1)).all(axis=1) if v.ndim > 1 else np.isfinite(v)
        return self.select(m)

    def x_quantity(self) -> Any:
        """``x`` as a :class:`physresearch.units.Quantity` (needs the unit to be known and SymPy installed)."""
        from ..units import Quantity
        return Quantity(self.x, self.x_unit or "1")

    def y_quantity(self) -> Any:
        from ..units import Quantity
        return Quantity(self.y, self.y_unit or "1")

    def fit(self, model: Any, p0: Any = None, **kw: Any) -> Any:
        """Convenience: :func:`physresearch.experiment.fitting.curve_fit` using this dataset's x, y and errors."""
        from .fitting import curve_fit
        kw.setdefault("yerr", self.yerr)
        kw.setdefault("xerr", self.xerr)
        return curve_fit(model, self.x, self.y, p0, **kw)

    def __repr__(self) -> str:
        shp = None if self.y is None else tuple(np.shape(self.y))
        return (f"Dataset(name={self.name!r}, n={len(self)}, y.shape={shp}, columns={list(self.columns)}, "
                f"x_unit={self.x_unit!r}, y_unit={self.y_unit!r}, meta_keys={len(self.meta)})")


@dataclass
class ImageStack:
    """A stack of frames ``data[n, h, w]`` (a single image is ``n = 1``)."""

    data: np.ndarray
    meta: Dict[str, Any] = field(default_factory=dict)
    times: Optional[np.ndarray] = None
    files: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.data = np.asarray(self.data)
        if self.data.ndim == 2:
            self.data = self.data[None]
        if self.data.ndim != 3:
            raise ValueError("an image stack must be 2-D or 3-D")

    def __len__(self) -> int:
        return self.data.shape[0]

    @property
    def shape(self) -> Tuple[int, ...]:
        return self.data.shape

    def mean(self) -> np.ndarray:
        return np.nanmean(self.data.astype(float), axis=0)

    def median(self) -> np.ndarray:
        return np.nanmedian(self.data.astype(float), axis=0)

    def std(self) -> np.ndarray:
        return np.nanstd(self.data.astype(float), axis=0, ddof=1 if len(self) > 1 else 0)

    def sum(self, axis: Any = 0) -> np.ndarray:
        return np.nansum(self.data.astype(float), axis=axis)


# ============================================================================= helpers
def _read_text(path: PathLike, encoding: Optional[str] = None) -> str:
    raw = Path(path).read_bytes()
    if encoding:
        return raw.decode(encoding)
    for enc in ("utf-8-sig", "utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1", errors="replace")


def _num(s: str, decimal: str = ".") -> float:
    t = s.strip().strip('"').strip("'")
    if t.lower() in _MISSING:
        return float("nan")
    if decimal == ",":
        t = t.replace(".", "").replace(",", ".") if ("," in t and "." in t) else t.replace(",", ".")
    return float(t)


def _try_num(s: str, decimal: str = ".") -> Optional[float]:
    try:
        return _num(s, decimal)
    except ValueError:
        return None


def _autoconvert(v: str) -> Any:
    t = v.strip().strip('"')
    if re.fullmatch(r"[+-]?\d+", t):
        try:
            return int(t)
        except ValueError:
            pass
    x = _try_num(t)
    if x is not None and t.lower() not in _MISSING:
        return x
    low = t.lower()
    if low in ("true", "false"):
        return low == "true"
    return t


_UNIT_RE = re.compile(r"^(?P<name>.*?)\s*(?:\[(?P<u1>[^\]]*)\]|\((?P<u2>[^)]*)\)|\s/\s(?P<u3>\S.*))\s*$")


def _split_name_unit(h: str) -> Tuple[str, str]:
    h = h.strip().strip('"').strip()
    m = _UNIT_RE.match(h)
    if m and m.group("name"):
        return m.group("name").strip(), (m.group("u1") or m.group("u2") or m.group("u3") or "").strip()
    return h, ""


def _pick(columns: Dict[str, np.ndarray], key: Union[None, int, str], defaults: Sequence[str],
          exclude: Sequence[str] = ()) -> Optional[str]:
    names = list(columns)
    if key is not None:
        if isinstance(key, (int, np.integer)):
            return names[int(key)]
        lower = {n.lower(): n for n in names}
        if key in columns:
            return key
        if str(key).lower() in lower:
            return lower[str(key).lower()]
        raise KeyError(f"column {key!r} not found; available: {names}")
    lower = {n.lower(): n for n in names if n not in exclude}
    for d in defaults:
        if d in lower:
            return lower[d]
    return None


def _assemble(columns: Dict[str, np.ndarray], units: Dict[str, str], meta: Dict[str, Any], *,
              x: Any = None, y: Any = None, yerr: Any = None, xerr: Any = None, name: str = "",
              source: str = "") -> Dataset:
    """Choose the x / y / error columns (explicit, by well-known names, or first two 1-D columns)."""
    oned = {k: v for k, v in columns.items() if np.ndim(v) == 1}
    n = None
    if oned:
        lengths = [np.shape(v)[0] for v in oned.values()]
        n = max(set(lengths), key=lengths.count)
        oned = {k: v for k, v in oned.items() if np.shape(v)[0] == n}
    xk = _pick(oned, x, _XNAMES)
    yk = _pick(oned, y, _YNAMES, exclude=[xk] if xk else [])
    if xk is None and yk is None and len(oned) >= 2:
        xk, yk = list(oned)[:2]
    elif xk is None and yk is not None:
        others = [k for k in oned if k != yk]
        xk = others[0] if others and x is None and False else (others[0] if others else None)
    elif yk is None and xk is not None:
        others = [k for k in oned if k != xk]
        yk = others[0] if others else None
    if xk is None and yk is None and len(oned) == 1:
        yk = list(oned)[0]
    used = [k for k in (xk, yk) if k]
    ek = _pick(oned, yerr, _YERR, exclude=used) if (yerr is not None or len(oned) > 2) else None
    # also accept "<column>_err" style names, e.g. "signal_err" next to "signal"
    if ek is None and yerr is None and yk:
        ek = _pick(oned, None, [f"{yk}{s}".lower() for s in ("_err", "_error", "_sigma")], exclude=used)
    exk = _pick(oned, xerr, _XERR, exclude=used + ([ek] if ek else [])) if (xerr is not None or len(oned) > 2) else None
    return Dataset(
        x=oned[xk] if xk else None, y=oned[yk] if yk else None,
        yerr=oned[ek] if ek else None, xerr=oned[exk] if exk else None,
        columns=dict(columns), meta=meta, units=units,
        x_label=xk or "x", y_label=yk or "y", name=name, source=source)


# ============================================================================= CSV
def _detect_delimiter(lines: List[str]) -> Optional[str]:
    sample = [ln for ln in lines[:20] if ln.strip()]
    if not sample:
        return None
    best, best_score = None, 0
    for d in (",", ";", "\t", "|"):
        counts = [ln.count(d) for ln in sample]
        if min(counts) > 0 and len(set(counts)) <= 2:
            score = min(counts)
            if score > best_score:
                best, best_score = d, score
    return best


def read_csv(path: PathLike, *, delimiter: Optional[str] = None, comment: str = "#", header: Union[bool, str] = "auto",
             x: Union[None, int, str] = None, y: Union[None, int, str] = None,
             yerr: Union[None, int, str] = None, xerr: Union[None, int, str] = None,
             skip_rows: int = 0, decimal: str = ".", encoding: Optional[str] = None,
             names: Optional[Sequence[str]] = None) -> Dataset:
    """Read a delimited or whitespace-separated table.

    * Leading ``# key: value`` (or ``key = value``) comment lines become ``meta`` (numbers converted).
    * The header (auto-detected: the first row containing a non-numeric field) may carry units,
      ``"time [s]"``, ``"V (mV)"`` or ``"E / eV"``, which are split off into ``units``.
    * Missing markers (``NA``, ``nan``, empty, ``--``) become NaN. ``decimal=","`` reads European numbers.
    * ``x`` / ``y`` / ``yerr`` / ``xerr`` select columns by name or index; otherwise well-known names are
      used (``x, t, time, wavelength ...``; ``err, sigma, dy ...``) and finally the first two columns.
    """
    text = _read_text(path, encoding)
    raw_lines = text.splitlines()[skip_rows:]
    meta: Dict[str, Any] = {}
    body: List[str] = []
    for ln in raw_lines:
        s = ln.strip()
        if not s:
            continue
        if comment and s.startswith(comment):
            m = re.match(r"^" + re.escape(comment) + r"+\s*([^:=\s][^:=]*?)\s*[:=]\s*(.*)$", s)
            if m and not body:
                meta[m.group(1).strip()] = _autoconvert(m.group(2))
            elif not body:
                meta.setdefault("comments", []).append(s.lstrip(comment).strip())
            continue
        body.append(ln.rstrip("\r\n"))
    if not body:
        raise ValueError(f"{path}: no data rows")
    delim = delimiter if delimiter is not None else _detect_delimiter(body)

    def split(ln: str) -> List[str]:
        if delim is None:
            return ln.split()
        return next(csv.reader([ln], delimiter=delim, skipinitialspace=True))

    rows = [split(ln) for ln in body]
    first = rows[0]
    first_numeric = [(_try_num(c, decimal) is not None) or (c.strip().lower() in _MISSING) for c in first]
    has_header = (not all(first_numeric)) if header == "auto" else bool(header)
    if has_header:
        raw_names = [c.strip() for c in first]
        rows = rows[1:]
    else:
        raw_names = []
    if not rows:
        raise ValueError(f"{path}: header but no data rows")
    ncol = max(len(r) for r in rows)
    # drop a trailing empty column produced by a trailing delimiter
    if all((len(r) == ncol and r[-1].strip() == "") or len(r) == ncol - 1 for r in rows) and ncol > 1:
        ncol -= 1
    data = np.full((len(rows), ncol), np.nan)
    for i, r in enumerate(rows):
        if len(r) < ncol:
            raise ValueError(f"{path}: row {i + 1 + (1 if has_header else 0)} has {len(r)} fields, expected {ncol}")
        for j in range(ncol):
            try:
                data[i, j] = _num(r[j], decimal)
            except ValueError:
                raise ValueError(f"{path}: cannot parse {r[j]!r} as a number (row {i + 1}, column {j + 1})") from None
    if names is not None:
        raw_names = list(names)
    if not raw_names:
        raw_names = [f"col{j}" for j in range(ncol)]
    raw_names = raw_names[:ncol] + [f"col{j}" for j in range(len(raw_names), ncol)]
    cols: Dict[str, np.ndarray] = {}
    units: Dict[str, str] = {}
    for j, h in enumerate(raw_names):
        nm, un = _split_name_unit(h)
        nm = nm or f"col{j}"
        base, k = nm, 2
        while nm in cols:
            nm = f"{base}_{k}"
            k += 1
        cols[nm] = data[:, j]
        if un:
            units[nm] = un
    return _assemble(cols, units, meta, x=x, y=y, yerr=yerr, xerr=xerr, name=Path(path).stem, source=str(path))


def write_csv(ds: Dataset, path: PathLike, *, delimiter: str = ",", include_meta: bool = True,
              float_format: str = "%.17g") -> None:
    """Write a dataset as CSV with ``# key: value`` metadata and ``name [unit]`` headers (round-trips with
    :func:`read_csv`). Only 1-D columns of the common length are written."""
    cols: Dict[str, np.ndarray] = {}
    n = len(ds)
    if ds.columns:
        for k, v in ds.columns.items():
            if np.ndim(v) == 1 and np.shape(v)[0] == n:
                cols[k] = v
    for lab, arr in ((ds.x_label, ds.x), (ds.y_label, ds.y)):
        if arr is not None and np.ndim(arr) == 1 and lab not in cols:
            cols[lab] = arr
    if ds.yerr is not None and "yerr" not in cols:
        cols["yerr"] = ds.yerr
    if ds.xerr is not None and "xerr" not in cols:
        cols["xerr"] = ds.xerr
    # keep x first and y second so a plain read gives them back
    order = [k for k in (ds.x_label, ds.y_label) if k in cols] + [k for k in cols if k not in (ds.x_label, ds.y_label)]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        if include_meta:
            for k, v in ds.meta.items():
                if k == "comments":
                    for c in v:
                        fh.write(f"# {c}\n")
                else:
                    fh.write(f"# {k}: {v}\n")
        hdr = [f"{k} [{ds.units[k]}]" if ds.units.get(k) else k for k in order]
        fh.write(delimiter.join(hdr) + "\n")
        for i in range(n):
            fh.write(delimiter.join(float_format % cols[k][i] for k in order) + "\n")


# ============================================================================= HDF5 / NetCDF / ROOT
def _need(module: str, pip: str, what: str) -> Any:
    try:
        return __import__(module)
    except ImportError as exc:
        raise ImportError(f"{what} needs the optional package {pip!r}: pip install {pip}") from exc


def _h5_clean_attrs(attrs: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in attrs.items():
        if isinstance(v, bytes):
            v = v.decode("utf-8", "replace")
        elif isinstance(v, np.ndarray) and v.dtype.kind in "SO":
            v = [s.decode() if isinstance(s, bytes) else s for s in v.tolist()]
        elif isinstance(v, np.generic):
            v = v.item()
        out[str(k)] = v
    return out


def list_hdf5(path: PathLike) -> Dict[str, Tuple[Tuple[int, ...], str]]:
    """``{dataset path: (shape, dtype)}`` of an HDF5 file, for deciding what to read."""
    h5py = _need("h5py", "h5py", "HDF5 reading")
    out: Dict[str, Tuple[Tuple[int, ...], str]] = {}
    with h5py.File(path, "r") as f:
        f.visititems(lambda n, o: out.__setitem__(n, (tuple(o.shape), str(o.dtype))) if isinstance(o, h5py.Dataset) else None)
    return out


def read_hdf5(path: PathLike, *, group: str = "/", x: Union[None, int, str] = None, y: Union[None, int, str] = None,
              yerr: Union[None, int, str] = None, xerr: Union[None, int, str] = None) -> Dataset:
    """Read every numeric dataset below ``group`` into ``columns`` (keys are paths relative to ``group``),
    file/group attributes into ``meta`` and dataset ``units`` attributes into ``units``. ``x``/``y``/... select
    datasets by (relative) path; otherwise common names or the first two equal-length 1-D datasets are used."""
    h5py = _need("h5py", "h5py", "HDF5 reading")
    cols: Dict[str, np.ndarray] = {}
    units: Dict[str, str] = {}
    meta: Dict[str, Any] = {}
    with h5py.File(path, "r") as f:
        g = f[group]
        meta.update(_h5_clean_attrs(g.attrs))

        def visit(name: str, obj: Any) -> None:
            if isinstance(obj, h5py.Dataset) and obj.dtype.kind in "iufbc":
                arr = obj[()]
                key = name.split("/")[-1] if name.count("/") == 0 else name
                cols[key] = np.asarray(arr)
                at = _h5_clean_attrs(obj.attrs)
                u = at.get("units") or at.get("unit")
                if u:
                    units[key] = str(u)

        if isinstance(g, h5py.Dataset):
            visit(group.split("/")[-1], g)
        else:
            g.visititems(visit)
    if not cols:
        raise ValueError(f"{path}: no numeric datasets under {group!r}")
    return _assemble(cols, units, meta, x=x, y=y, yerr=yerr, xerr=xerr, name=Path(path).stem, source=str(path))


def read_netcdf(path: PathLike, *, variables: Optional[Sequence[str]] = None, x: Union[None, int, str] = None,
                y: Union[None, int, str] = None, yerr: Union[None, int, str] = None,
                xerr: Union[None, int, str] = None) -> Dataset:
    """Read NetCDF variables (all numeric ones by default). ``scale_factor``/``add_offset`` are applied and
    ``_FillValue``/``missing_value`` become NaN; global attributes go to ``meta`` and ``units`` attributes to
    ``units``. Uses ``netCDF4`` if installed, else ``scipy.io`` (NetCDF3) and finally ``h5py`` (NetCDF4)."""
    cols: Dict[str, np.ndarray] = {}
    units: Dict[str, str] = {}
    meta: Dict[str, Any] = {}

    def finish(arr: Any, attrs: Dict[str, Any]) -> np.ndarray:
        a = np.asarray(arr)
        if a.dtype.kind not in "iufc":
            return a
        a = a.astype(float) if a.dtype.kind in "iu" and ("scale_factor" in attrs or "_FillValue" in attrs) else a
        for fv in (attrs.get("_FillValue"), attrs.get("missing_value")):
            if fv is not None and a.dtype.kind == "f":
                a = np.where(a == np.asarray(fv).item(), np.nan, a)
        if "scale_factor" in attrs or "add_offset" in attrs:
            a = a.astype(float) * float(np.asarray(attrs.get("scale_factor", 1.0)).item()) + \
                float(np.asarray(attrs.get("add_offset", 0.0)).item())
        return a

    try:
        import netCDF4  # type: ignore
        with netCDF4.Dataset(str(path)) as ds:
            meta = {k: (v.item() if isinstance(v, np.generic) else v) for k, v in
                    ((k, ds.getncattr(k)) for k in ds.ncattrs())}
            for name, var in ds.variables.items():
                if variables is not None and name not in variables:
                    continue
                var.set_auto_maskandscale(False)
                at = {k: var.getncattr(k) for k in var.ncattrs()}
                arr = finish(var[:], at)
                if arr.dtype.kind in "iufc":
                    cols[name] = arr
                    if "units" in at:
                        units[name] = str(at["units"])
    except ImportError:
        scipy_ok = True
        try:
            from scipy.io import netcdf_file
            with netcdf_file(str(path), "r", mmap=False) as nf:
                meta = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in nf._attributes.items()}
                for name, var in nf.variables.items():
                    if variables is not None and name not in variables:
                        continue
                    at = {k: v for k, v in var._attributes.items()}
                    arr = finish(np.array(var.data, copy=True), at)
                    if arr.dtype.kind in "iufc":
                        cols[name] = arr
                        if "units" in at:
                            u = at["units"]
                            units[name] = u.decode() if isinstance(u, bytes) else str(u)
        except (TypeError, ValueError, OSError):
            scipy_ok = False
        if not scipy_ok:
            h5py = _need("h5py", "netCDF4", "reading NetCDF4 files")
            with h5py.File(path, "r") as f:
                meta = _h5_clean_attrs(f.attrs)
                for name, obj in f.items():
                    if isinstance(obj, h5py.Dataset) and (variables is None or name in variables):
                        at = _h5_clean_attrs(obj.attrs)
                        arr = finish(obj[()], at)
                        if arr.dtype.kind in "iufc":
                            cols[name] = arr
                            if "units" in at:
                                units[name] = str(at["units"])
    if not cols:
        raise ValueError(f"{path}: no numeric variables found")
    return _assemble(cols, units, meta, x=x, y=y, yerr=yerr, xerr=xerr, name=Path(path).stem, source=str(path))


def read_root(path: PathLike, tree: Optional[str] = None, *, branches: Optional[Sequence[str]] = None,
              cut: Optional[str] = None, entry_stop: Optional[int] = None, x: Union[None, int, str] = None,
              y: Union[None, int, str] = None, yerr: Union[None, int, str] = None,
              xerr: Union[None, int, str] = None) -> Dataset:
    """Read a ROOT ``TTree`` or ``RNTuple`` through ``uproot`` (``tree`` defaults to the first one). Numeric branches become
    columns; jagged branches are kept as object arrays."""
    uproot = _need("uproot", "uproot", "ROOT file reading")
    with uproot.open(str(path)) as f:
        if tree is None:
            trees = [k.split(";")[0] for k, cls in f.classnames().items() if cls == "TTree" or cls.endswith("RNTuple")]
            if not trees:
                raise ValueError(f"{path}: no TTree or RNTuple found")
            tree = trees[0]
        t = f[tree]
        arrays = t.arrays(list(branches) if branches else None, cut=cut, entry_stop=entry_stop, library="np")
        meta = {"tree": tree, "num_entries": int(t.num_entries)}
    cols: Dict[str, np.ndarray] = {}
    for k, v in arrays.items():
        v = np.asarray(v)
        cols[k] = v
    flat = {k: v for k, v in cols.items() if v.dtype.kind in "iufb"}
    ds = _assemble(flat, {}, meta, x=x, y=y, yerr=yerr, xerr=xerr, name=f"{Path(path).stem}:{tree}", source=str(path))
    ds.columns.update({k: v for k, v in cols.items() if k not in flat})
    return ds


# ============================================================================= FITS (built in)
def _fits_value(raw: str) -> Any:
    v = raw.split("/")[0].strip() if not raw.strip().startswith("'") else raw
    if v.startswith("'"):
        m = re.match(r"'((?:[^']|'')*)'", v)
        return m.group(1).replace("''", "'").rstrip() if m else v
    if v == "T":
        return True
    if v == "F":
        return False
    try:
        return int(v)
    except ValueError:
        try:
            return float(v.replace("D", "E").replace("d", "e"))
        except ValueError:
            return v


def _fits_parse_header(buf: bytes, pos: int) -> Tuple[Dict[str, Any], List[str], int]:
    header: Dict[str, Any] = {}
    history: List[str] = []
    while True:
        block = buf[pos:pos + 2880]
        if len(block) < 2880:
            raise ValueError("truncated FITS header")
        pos += 2880
        done = False
        for i in range(0, 2880, 80):
            card = block[i:i + 80].decode("ascii", "replace")
            key = card[:8].strip()
            if key == "END":
                done = True
                break
            if card[8:10] == "= ":
                header[key] = _fits_value(card[10:])
            elif key in ("COMMENT", "HISTORY"):
                history.append(card[8:].strip())
        if done:
            return header, history, pos


_FITS_IMG = {8: ">u1", 16: ">i2", 32: ">i4", 64: ">i8", -32: ">f4", -64: ">f8"}
_FITS_TAB = {"L": "u1", "B": "u1", "I": ">i2", "J": ">i4", "K": ">i8", "E": ">f4", "D": ">f8", "C": ">c8",
             "M": ">c16", "A": "S", "X": "u1"}


def read_fits(path: PathLike, hdu: Union[int, str, None] = None, *, x: Union[None, int, str] = None,
              y: Union[None, int, str] = None, yerr: Union[None, int, str] = None,
              xerr: Union[None, int, str] = None) -> Dataset:
    """Read a FITS image or binary-table HDU with no dependency (checked against ``astropy`` in the tests).

    ``hdu`` is an index or ``EXTNAME`` (default: the first HDU holding data). For images the array is in
    ``Dataset.y`` (``BSCALE``/``BZERO`` applied) with the header in ``meta``; for tables every column is in
    ``columns`` (``TSCAL``/``TZERO`` applied, ``TUNIT`` to ``units``). Compressed images and variable-length
    columns are not supported (use ``astropy`` for those)."""
    buf = Path(path).read_bytes()
    pos, idx = 0, 0
    found = None
    while pos < len(buf):
        header, history, data_pos = _fits_parse_header(buf, pos)
        naxis = int(header.get("NAXIS", 0))
        dims = [int(header.get(f"NAXIS{k}", 0)) for k in range(1, naxis + 1)]
        bitpix = int(header.get("BITPIX", 8))
        n_items = int(np.prod(dims)) if dims else 0
        gcount, pcount = int(header.get("GCOUNT", 1)), int(header.get("PCOUNT", 0))
        nbytes = abs(bitpix) // 8 * gcount * (pcount + n_items) if naxis else 0
        pad = (-nbytes) % 2880
        is_target = (hdu == idx) if isinstance(hdu, int) else (str(header.get("EXTNAME", "")) == hdu if hdu else (nbytes > 0))
        if is_target and (nbytes > 0 or hdu is not None):
            found = (header, history, data_pos, dims, bitpix, nbytes)
            break
        pos = data_pos + nbytes + pad
        idx += 1
    if found is None:
        raise ValueError(f"{path}: HDU {hdu!r} with data not found")
    header, history, data_pos, dims, bitpix, nbytes = found
    raw = buf[data_pos:data_pos + nbytes]
    meta = dict(header)
    if history:
        meta["HISTORY"] = history
    xtension = str(header.get("XTENSION", "")).strip()
    if xtension == "BINTABLE":
        nrows, rowlen, nf = int(header["NAXIS2"]), int(header["NAXIS1"]), int(header["TFIELDS"])
        dt_fields = []
        for k in range(1, nf + 1):
            tform = str(header[f"TFORM{k}"]).strip()
            m = re.match(r"(\d*)([A-Z])", tform)
            if not m:
                raise ValueError(f"unsupported TFORM {tform!r}")
            rep = int(m.group(1)) if m.group(1) else 1
            code = m.group(2)
            if code in ("P", "Q"):
                raise ValueError("variable-length FITS columns need astropy")
            name = str(header.get(f"TTYPE{k}", f"col{k}")).strip() or f"col{k}"
            if code == "A":
                dt_fields.append((name, f"S{rep}"))
            elif code == "X":
                dt_fields.append((name, "u1", ((rep + 7) // 8,)))
            elif rep == 1:
                dt_fields.append((name, _FITS_TAB[code]))
            else:
                dt_fields.append((name, _FITS_TAB[code], (rep,)))
        dt = np.dtype(dt_fields)
        if dt.itemsize != rowlen:
            raise ValueError("FITS table row length mismatch")
        table = np.frombuffer(raw[:nrows * rowlen], dtype=dt)
        cols: Dict[str, np.ndarray] = {}
        units: Dict[str, str] = {}
        for k, (name, *_rest) in enumerate(dt_fields, start=1):
            col = table[name]
            tform = str(header[f"TFORM{k}"]).strip()
            if tform.endswith("L"):
                col = col == ord("T")
            elif col.dtype.kind in "iuf":
                sc, zr = header.get(f"TSCAL{k}"), header.get(f"TZERO{k}")
                if sc is not None or zr is not None:
                    col = col.astype(float) * float(sc if sc is not None else 1.0) + float(zr if zr is not None else 0.0)
                else:
                    col = col.astype(col.dtype.newbyteorder("="))
            elif col.dtype.kind == "S":
                col = np.char.rstrip(np.char.decode(col, "ascii", "replace"))
            else:
                col = col.astype(col.dtype.newbyteorder("="))
            cols[name] = np.ascontiguousarray(col)
            u = header.get(f"TUNIT{k}")
            if u:
                units[name] = str(u)
        num = {k: v for k, v in cols.items() if v.dtype.kind in "iufb"}
        ds = _assemble(num, units, meta, x=x, y=y, yerr=yerr, xerr=xerr, name=str(header.get("EXTNAME", Path(path).stem)),
                       source=str(path))
        ds.columns.update({k: v for k, v in cols.items() if k not in num})
        return ds
    if xtension == "TABLE":
        raise ValueError("FITS ASCII tables need astropy")
    if "ZIMAGE" in header:
        raise ValueError("compressed FITS images need astropy")
    arr = np.frombuffer(raw[:abs(bitpix) // 8 * int(np.prod(dims))], dtype=_FITS_IMG[bitpix]).reshape(dims[::-1])
    bscale, bzero = header.get("BSCALE"), header.get("BZERO")
    if bscale is not None or bzero is not None:
        bs, bz = float(bscale if bscale is not None else 1.0), float(bzero if bzero is not None else 0.0)
        if bitpix == 16 and bs == 1.0 and bz == 32768.0:
            arr = (arr.astype(np.int32) + 32768).astype(np.uint16)
        else:
            arr = arr.astype(float) * bs + bz
    else:
        arr = arr.astype(arr.dtype.newbyteorder("="))
    units = {"y": str(header["BUNIT"])} if "BUNIT" in header else {}
    ds = Dataset(y=np.ascontiguousarray(arr), meta=meta, units=units, y_label="y",
                 name=str(header.get("EXTNAME", Path(path).stem)), source=str(path))
    if arr.ndim == 1 and "CRVAL1" in header:
        n = arr.shape[0]
        crpix = float(header.get("CRPIX1", 1.0))
        ds.x = float(header["CRVAL1"]) + (np.arange(1, n + 1) - crpix) * float(header.get("CDELT1", header.get("CD1_1", 1.0)))
        if "CUNIT1" in header:
            ds.units["x"] = str(header["CUNIT1"])
    return ds


# ============================================================================= instruments
def _split_line(ln: str) -> List[str]:
    for d in (",", ";", "\t"):
        if d in ln:
            return [c.strip().strip('"') for c in ln.split(d)]
    return ln.split()


def read_oscilloscope(path: PathLike, *, encoding: Optional[str] = None) -> Dataset:
    """Read an oscilloscope CSV export (Tektronix, Rigol, Keysight/Agilent, LeCroy, generic).

    Header rows of the form ``key,value`` become ``meta``; the data block is the first run of numeric rows.
    Handles a separate time column, a sample-index column with ``Start``/``Increment`` (Rigol), or a single
    channel column with ``Sample Interval`` / ``XIncrement`` (time axis is rebuilt). Extra channels go in
    ``columns``. ``x`` is time (seconds unless the header says otherwise), ``y`` the first channel; trailing
    empty fields are ignored.
    """
    text = _read_text(path, encoding)
    lines = [ln for ln in text.splitlines()]
    meta: Dict[str, Any] = {}
    rows: List[List[str]] = []
    first_data = None
    header_names: Optional[List[str]] = None
    prev_row: Optional[List[str]] = None
    toks = [_split_line(ln) if ln.strip() else [] for ln in lines]

    def numeric_prefix(t: List[str]) -> List[float]:
        vals: List[float] = []
        for c in t:
            if c == "":
                continue
            v = _try_num(c)
            if v is None:
                return []
            vals.append(v)
        return vals

    for i, t in enumerate(toks):
        vals = numeric_prefix(t)
        if len(vals) >= 2 and i + 1 < len(toks) and len(numeric_prefix(toks[i + 1])) == len(vals):
            first_data = i
            break
    if first_data is None:  # single-column data
        for i, t in enumerate(toks):
            if len(numeric_prefix(t)) == 1 and i + 3 < len(toks) and all(len(numeric_prefix(toks[i + k])) == 1 for k in (1, 2, 3)):
                first_data = i
                break
    if first_data is None:
        raise ValueError(f"{path}: no numeric data block found")
    pre = toks[:first_data]
    for t in pre:
        t = [c for c in t]
        if len(t) >= 2 and t[0] != "" and any(c != "" for c in t[1:]):
            key = t[0]
            val = [c for c in t[1:] if c != ""]
            conv = [_autoconvert(c) for c in val]
            if len(val) == 1:
                meta[key] = conv[0]
            elif len(val) == 2 and isinstance(conv[0], (int, float)) and isinstance(conv[1], str):
                meta[key] = conv[0]                  # "Sample Interval,4e-09,s": value stays numeric
                meta[f"{key} unit"] = conv[1]
            else:
                meta[key] = conv
    for t in reversed(pre):
        if (t and numeric_prefix(t) == [] and sum(1 for c in t if c) >= 2
                and all(_try_num(c) is None for c in t if c)):
            header_names = t
            break
    block = []
    for t in toks[first_data:]:
        v = numeric_prefix(t)
        if not v:
            if block:
                break
            continue
        block.append(v)
    ncol = min(len(b) for b in block)
    arr = np.array([b[:ncol] for b in block], dtype=float)
    low = {str(k).lower(): v for k, v in meta.items()}

    def meta_get(*keys: str) -> Optional[Any]:
        for k in keys:
            if k.lower() in low:
                return low[k.lower()]
        return None

    units: Dict[str, str] = {}
    hdr = [h for h in (header_names or []) if h != ""]
    start, inc = meta_get("start"), meta_get("increment", "xincrement", "sample interval", "horizontal interval")
    # Rigol: "X,CH1,Start,Increment" header + "Sequence,Volt,<start>,<inc>" unit row
    if header_names and any(h.lower() == "start" for h in header_names) and any(h.lower() == "increment" for h in header_names):
        names_l = [h.lower() for h in header_names]
        unit_row = None
        for t in pre[::-1]:
            if t and len(t) >= 4 and (numeric_prefix(t[2:4]) if len(t) > 3 else []):
                unit_row = t
                break
        if unit_row is not None:
            start, inc = _try_num(unit_row[names_l.index("start")]), _try_num(unit_row[names_l.index("increment")])
            hdr = [header_names[0], header_names[1]]
            u0 = unit_row[1] if len(unit_row) > 1 else ""
            if u0:
                units[hdr[1]] = u0
    names: List[str]
    if hdr and len(hdr) >= ncol:
        names = [str(h) for h in hdr[:ncol]]
    else:
        names = ["x"] + [f"ch{k}" for k in range(1, ncol)] if ncol >= 2 else ["ch1"]
    if ncol == 1:
        dt = float(inc) if isinstance(inc, (int, float)) else None
        if dt is None:
            raise ValueError(f"{path}: single data column and no sample interval in the header")
        t0 = meta_get("horizontal delay", "xorigin", "start")
        t0 = float(t0) if isinstance(t0, (int, float)) and meta_get("start") is None else (float(start) if isinstance(start, (int, float)) else 0.0)
        cols = {"time": t0 + dt * np.arange(arr.shape[0]), names[0]: arr[:, 0]}
        xk = "time"
    else:
        c0 = arr[:, 0]
        is_index = (isinstance(start, (int, float)) and isinstance(inc, (int, float)) and
                    np.all(np.diff(c0) == np.diff(c0)[0]) and float(c0[0]) in (0.0, 1.0) and np.all(c0 == np.round(c0)))
        if is_index:
            t = float(start) + float(inc) * (c0 - c0[0])
            names[0] = "time"
        else:
            t = c0
        cols = {names[0]: t}
        for j in range(1, ncol):
            cols[names[j]] = arr[:, j]
        xk = names[0]
    xu = meta_get("horizontal units", "x units", "xunits", "xunit")
    yu = meta_get("vertical units", "y units", "yunits", "yunit")
    if isinstance(xu, str):
        units[xk] = xu
    else:
        units.setdefault(xk, "s")
    yk = [k for k in cols if k != xk and k != "time"][0] if len([k for k in cols if k != xk]) else [k for k in cols if k != xk][0]
    if isinstance(yu, str):
        units[yk] = yu
    ds = _assemble(cols, units, meta, x=xk, y=yk, name=Path(path).stem, source=str(path))
    return ds


def read_spectrometer(path: PathLike, *, encoding: Optional[str] = None) -> Dataset:
    """Read a spectrum from an Ocean Optics/OceanView/SpectraSuite text export, a JCAMP-DX file
    (``XYDATA=(X++(Y..Y))`` and ``XYPOINTS`` in plain AFFN form) or a generic two-column text file.
    ``x`` is wavelength (or wavenumber...), ``y`` the intensity."""
    text = _read_text(path, encoding)
    lines = text.splitlines()
    low = text[:4000].lower()
    meta: Dict[str, Any] = {}
    if ">>>>>begin" in low:
        start = next(i for i, ln in enumerate(lines) if ln.lower().startswith(">>>>>begin"))
        for ln in lines[:start]:
            if ":" in ln:
                k, v = ln.split(":", 1)
                meta[k.strip()] = _autoconvert(v)
        data = []
        dec = "," if re.search(r"decimal\s*separator.*comma", text[:3000], re.I) else "."
        for ln in lines[start + 1:]:
            if ln.lower().startswith(">>>>>end"):
                break
            t = ln.split("\t") if "\t" in ln else ln.split()
            if len(t) >= 2:
                a, b = _try_num(t[0], dec), _try_num(t[1], dec)
                if a is not None and b is not None:
                    data.append((a, b))
        if not data:
            data_arr = np.empty((0, 2))
        arr = np.array(data)
        # a decimal comma file also uses it in the header values
        return Dataset(x=arr[:, 0], y=arr[:, 1], meta=meta, x_label="wavelength", y_label="intensity",
                       units={"wavelength": "nm"}, name=Path(path).stem, source=str(path))
    if any(ln.lstrip().startswith("##TITLE") or ln.lstrip().startswith("##JCAMP") for ln in lines[:5]):
        return _read_jcamp(lines, path)
    ds = read_csv(path, encoding=encoding)
    if ds.x is None or ds.y is None:
        raise ValueError(f"{path}: expected two columns (wavelength, intensity)")
    return ds


def _read_jcamp(lines: List[str], path: PathLike) -> Dataset:
    meta: Dict[str, Any] = {}
    xs: List[float] = []
    ys: List[float] = []
    mode = None
    for ln in lines:
        s = ln.strip()
        if s.startswith("$$") or not s:
            continue
        if s.startswith("##"):
            key, _, val = s[2:].partition("=")
            key = key.replace(" ", "").replace("-", "").replace("_", "").upper()
            if key in ("XYDATA", "XYPOINTS", "PEAKTABLE"):
                mode = (key, val.strip())
                continue
            if key == "END":
                mode = None
                continue
            mode = None
            meta[key] = _autoconvert(val)
            continue
        if mode is None:
            continue
        if re.search(r"[@%A-DF-Za-df-z]", s.replace("E", "").replace("e", "")):
            raise ValueError("compressed (SQZ/DIF) JCAMP-DX data are not supported")
        if mode[0] == "XYDATA":
            t = re.split(r"[\s,;]+", s)
            nums = [float(v) for v in t if v]
            if len(nums) < 2:
                continue
            xv, yv = nums[0], nums[1:]
            xs.append(xv)
            ys.append(yv)  # type: ignore[arg-type]
        else:
            for pair in re.split(r"\s*;\s*", s) if ";" in s else [s]:
                t = [v for v in re.split(r"[\s,]+", pair.strip()) if v]
                for a in range(0, len(t) - 1, 2):
                    xs.append(float(t[a]))
                    ys.append(float(t[a + 1]))  # type: ignore[arg-type]
    if not xs:
        raise ValueError(f"{path}: no JCAMP-DX data table found")
    xf, yf = float(meta.get("XFACTOR", 1.0)), float(meta.get("YFACTOR", 1.0))
    if isinstance(ys[0], list):
        first = float(meta.get("FIRSTX", xs[0] * xf))
        last = float(meta.get("LASTX", 0.0))
        yall = np.concatenate([np.asarray(v, dtype=float) for v in ys]) * yf
        n = int(meta.get("NPOINTS", yall.size))
        yall = yall[:n]
        x = np.linspace(first, last, yall.size) if "LASTX" in meta else first + np.arange(yall.size) * float(meta.get("DELTAX", 1.0))
        y = yall
    else:
        x, y = np.array(xs) * xf, np.array(ys) * yf
    units = {}
    if "XUNITS" in meta:
        units["x"] = str(meta["XUNITS"])
    if "YUNITS" in meta:
        units["y"] = str(meta["YUNITS"])
    return Dataset(x=x, y=y, meta=meta, units=units, name=str(meta.get("TITLE", Path(path).stem)), source=str(path))


# ============================================================================= image stacks
def _natural_key(s: str) -> List[Any]:
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def _read_frame(p: Path) -> np.ndarray:
    ext = p.suffix.lower()
    if ext == ".npy":
        return np.load(p)
    if ext in (".fits", ".fit", ".fts"):
        return np.asarray(read_fits(p).y)
    if ext in (".tif", ".tiff"):
        try:
            import tifffile  # type: ignore
            return np.asarray(tifffile.imread(str(p)))
        except ImportError:
            try:
                from PIL import Image  # type: ignore
                return np.asarray(Image.open(p))
            except ImportError as exc:
                raise ImportError("reading TIFF needs 'tifffile' or 'Pillow'") from exc
    if ext in (".png", ".jpg", ".jpeg", ".bmp"):
        from PIL import Image  # type: ignore  # installed with matplotlib
        a = np.asarray(Image.open(p))
        if a.dtype == np.uint8:                       # float in [0, 1]
            a = a.astype(float) / 255.0
        elif a.dtype == np.uint16:
            a = a.astype(float) / 65535.0
        return a
    raise ValueError(f"unsupported image format {ext!r}")


def read_image_stack(source: PathLike, *, pattern: str = "*", dataset: Optional[str] = None,
                     hdu: Union[int, str, None] = None, grayscale: bool = True,
                     sort: bool = True) -> ImageStack:
    """Read camera data into an :class:`ImageStack` ``(n, h, w)``.

    ``source`` may be a directory (frames matching ``pattern``, natural filename order, formats ``.npy``,
    ``.fits``, ``.png``, ``.tif``), a single ``.npy``/``.npz`` cube, a FITS file (a 3-D cube or one image),
    or an HDF5 file (``dataset`` is the path of a 2-D/3-D dataset, default the first 3-D one). RGB frames are
    averaged to grayscale unless ``grayscale=False`` (then the colour axis is kept as extra stack frames is not
    supported; pass ``grayscale=True``). 8- and 16-bit ``.png``/``.jpg``/``.bmp`` frames are returned as floats
    in [0, 1]; ``.tif``, ``.fits`` and ``.npy`` frames keep their native values (raw counts).
    """
    p = Path(source)
    meta: Dict[str, Any] = {"source": str(p)}
    if p.is_dir():
        files = [f for f in p.glob(pattern) if f.is_file() and f.suffix.lower() in
                 (".npy", ".fits", ".fit", ".fts", ".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp")]
        if not files:
            raise FileNotFoundError(f"no image files matching {pattern!r} in {p}")
        if sort:
            files.sort(key=lambda f: _natural_key(f.name))
        frames = []
        for f in files:
            a = _read_frame(f)
            if a.ndim == 3 and a.shape[-1] in (3, 4):
                a = a[..., :3].mean(axis=-1) if grayscale else a
            frames.append(a)
        shapes = {f.shape for f in frames}
        if len(shapes) != 1:
            raise ValueError(f"frames have different shapes: {sorted(shapes)}")
        return ImageStack(np.stack(frames), meta=meta, files=[str(f) for f in files])
    ext = p.suffix.lower()
    if ext == ".npy":
        return ImageStack(np.load(p), meta=meta, files=[str(p)])
    if ext == ".npz":
        z = np.load(p)
        key = dataset or list(z.keys())[0]
        return ImageStack(z[key], meta=meta, files=[str(p)])
    if ext in (".fits", ".fit", ".fts"):
        d = read_fits(p, hdu)
        meta.update(d.meta)
        return ImageStack(np.asarray(d.y), meta=meta, files=[str(p)])
    if ext in (".h5", ".hdf5", ".hdf"):
        h5py = _need("h5py", "h5py", "HDF5 reading")
        with h5py.File(p, "r") as f:
            if dataset is None:
                cand: List[str] = []
                f.visititems(lambda n, o: cand.append(n) if isinstance(o, h5py.Dataset) and o.ndim in (2, 3) else None)
                if not cand:
                    raise ValueError(f"{p}: no 2-D/3-D dataset")
                dataset = next((c for c in cand if f[c].ndim == 3), cand[0])
            arr = f[dataset][()]
            meta.update(_h5_clean_attrs(f[dataset].attrs))
        return ImageStack(arr, meta=meta, files=[str(p)])
    return ImageStack(_read_frame(p), meta=meta, files=[str(p)])


# ============================================================================= dispatcher
def read(path: PathLike, **kw: Any) -> Union[Dataset, ImageStack]:
    """Read any supported file, choosing the reader from the extension (``.csv .txt .dat .tsv`` tables,
    ``.h5 .hdf5``, ``.nc .cdf``, ``.fits .fit .fts``, ``.root``, ``.jdx .dx .jcm`` JCAMP spectra, ``.npy``,
    ``.npz``). Keyword arguments go to the specific reader."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext in (".csv", ".txt", ".dat", ".tsv", ".asc", ".tab"):
        return read_csv(p, **kw)
    if ext in (".h5", ".hdf5", ".hdf", ".he5"):
        return read_hdf5(p, **kw)
    if ext in (".nc", ".cdf", ".nc4"):
        return read_netcdf(p, **kw)
    if ext in (".fits", ".fit", ".fts"):
        return read_fits(p, **kw)
    if ext == ".root":
        return read_root(p, **kw)
    if ext in (".jdx", ".dx", ".jcm"):
        return read_spectrometer(p, **kw)
    if ext == ".npy":
        a = np.load(p)
        return Dataset(y=a, name=p.stem, source=str(p)) if a.ndim == 1 else ImageStack(a)
    if ext == ".npz":
        z = np.load(p)
        cols = {k: z[k] for k in z.files}
        return _assemble(cols, {}, {}, name=p.stem, source=str(p), **{k: v for k, v in kw.items() if k in ("x", "y", "yerr", "xerr")})
    raise ValueError(f"cannot infer the format of {p.name!r}; call the specific read_* function")