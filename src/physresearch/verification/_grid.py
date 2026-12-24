"""Gridded-solution container used by the verification tools.

Every check in :mod:`physresearch.verification` works on fields sampled on a tensor
grid, because conservation laws, divergences and constraint residuals are
statements about integrals and derivatives. The container accepts data from any
source: plain arrays, a callable ``f(points) -> values`` (for example the
``model_fn`` returned by a solver), or the dictionary returned by ``autosolve``
(which is evaluated on a grid you choose, since its own evaluation points are
scattered).

Only NumPy and SciPy are used. No tensor backend is imported.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.integrate import trapezoid

__all__ = ["GriddedSolution"]


class GriddedSolution:
    """Named fields on a tensor grid.

    Parameters
    ----------
    axes : mapping name -> 1-D increasing array. The order of the mapping is the
        axis order of every field array (``indexing="ij"``).
    fields : mapping name -> array of shape ``tuple(len(a) for a in axes.values())``.
    periodic : names of axes treated as periodic by :meth:`derivative`
        (spectral derivative, requires a uniform grid that excludes the
        duplicate end point).
    """

    def __init__(
        self,
        axes: Mapping[str, Sequence[float]],
        fields: Mapping[str, Any],
        *,
        periodic: Sequence[str] = (),
    ) -> None:
        self.axes: Dict[str, np.ndarray] = {k: np.asarray(v, dtype=float) for k, v in axes.items()}
        if not self.axes:
            raise ValueError("at least one axis is required")
        for name, a in self.axes.items():
            if a.ndim != 1 or len(a) < 3:
                raise ValueError(f"axis '{name}' must be 1-D with at least 3 points")
            if np.any(np.diff(a) <= 0):
                raise ValueError(f"axis '{name}' must be strictly increasing")
        shape = tuple(len(a) for a in self.axes.values())
        self.fields: Dict[str, np.ndarray] = {}
        for k, v in fields.items():
            arr = np.asarray(v)
            if arr.shape != shape:
                raise ValueError(f"field '{k}' has shape {arr.shape}, expected {shape}")
            self.fields[k] = arr
        unknown = set(periodic) - set(self.axes)
        if unknown:
            raise ValueError(f"unknown periodic axes {sorted(unknown)}")
        self.periodic = tuple(periodic)

    # ------------------------------------------------------------------ builders
    @classmethod
    def from_callable(
        cls,
        fn: Callable[[np.ndarray], Any],
        axes: Mapping[str, Sequence[float]],
        field_names: Optional[Sequence[str]] = None,
        *,
        periodic: Sequence[str] = (),
        to_numpy: Optional[Callable[[Any], np.ndarray]] = None,
        batch: int = 200_000,
    ) -> "GriddedSolution":
        """Evaluate ``fn(points)`` on the grid. ``points`` has shape (N, n_axes).

        ``fn`` may return (N,) or (N, k). ``to_numpy`` converts a backend tensor
        (for example ``lambda t: t.detach().cpu().numpy()``) when ``fn`` is a
        tensor model; for tensor models pass a wrapper that builds the tensor.
        """
        ax = {k: np.asarray(v, dtype=float) for k, v in axes.items()}
        mesh = np.meshgrid(*ax.values(), indexing="ij")
        pts = np.stack([m.ravel() for m in mesh], axis=-1)
        chunks = []
        for i in range(0, len(pts), batch):
            out = fn(pts[i:i + batch])
            out = to_numpy(out) if to_numpy is not None else np.asarray(out)
            chunks.append(out.reshape(len(pts[i:i + batch]), -1))
        full = np.concatenate(chunks, axis=0)
        k = full.shape[1]
        names = list(field_names) if field_names is not None else (["u"] if k == 1 else [f"u{i}" for i in range(k)])
        if len(names) != k:
            raise ValueError(f"fn returned {k} outputs but {len(names)} field names were given")
        shape = tuple(len(a) for a in ax.values())
        return cls(ax, {n: full[:, j].reshape(shape) for j, n in enumerate(names)}, periodic=periodic)

    @classmethod
    def from_autosolve(
        cls,
        solution: Mapping[str, Any],
        axes: Mapping[str, Sequence[float]],
        *,
        periodic: Sequence[str] = (),
        to_numpy: Optional[Callable[[Any], np.ndarray]] = None,
        make_input: Optional[Callable[[np.ndarray], Any]] = None,
    ) -> "GriddedSolution":
        """Grid the result of :func:`physresearch.autosolve`.

        ``autosolve`` evaluates at scattered points, so the solution's
        ``model_fn`` is sampled on ``axes`` instead. ``model_fn`` takes backend
        tensors: pass ``make_input`` (NumPy array -> backend tensor, e.g.
        ``backend.tensor``-style) and ``to_numpy`` for the way back.
        """
        model_fn = solution["model_fn"]
        names = list(solution["values"].keys())
        mk = make_input or (lambda a: a)

        def fn(p: np.ndarray) -> Any:
            return model_fn(mk(p))

        return cls.from_callable(fn, axes, names, periodic=periodic, to_numpy=to_numpy)

    # ------------------------------------------------------------------ helpers
    @property
    def shape(self) -> Tuple[int, ...]:
        return tuple(len(a) for a in self.axes.values())

    def axis_index(self, name: str) -> int:
        try:
            return list(self.axes).index(name)
        except ValueError:
            raise KeyError(f"unknown axis '{name}'. Axes: {list(self.axes)}") from None

    def coordinate(self, name: str) -> np.ndarray:
        """The coordinate ``name`` broadcast to the full grid shape."""
        i = self.axis_index(name)
        shp = [1] * len(self.axes)
        shp[i] = -1
        return np.broadcast_to(self.axes[name].reshape(shp), self.shape)

    def __getitem__(self, name: str) -> np.ndarray:
        return self.fields[name]

    def derivative(self, field: Union[str, np.ndarray], axis: str, order: int = 1) -> np.ndarray:
        """Derivative along a named axis.

        Periodic axes use a spectral derivative; others use second-order central
        differences (``np.gradient`` with ``edge_order=2``), applied repeatedly
        for higher orders.
        """
        f = self.fields[field] if isinstance(field, str) else np.asarray(field)
        i = self.axis_index(axis)
        x = self.axes[axis]
        if axis in self.periodic:
            n = len(x)
            h = x[1] - x[0]
            if not np.allclose(np.diff(x), h, rtol=1e-6, atol=0):
                raise ValueError(f"periodic axis '{axis}' must be uniform")
            k = 2.0 * np.pi * np.fft.fftfreq(n, d=h)
            shp = [1] * f.ndim
            shp[i] = -1
            fk = np.fft.fft(f, axis=i)
            mult = (1j * k.reshape(shp)) ** order
            if order % 2 == 1 and n % 2 == 0:
                mult = mult.copy()
                nyq = [slice(None)] * f.ndim
                nyq[i] = n // 2
                mult[tuple(nyq)] = 0.0
            out = np.fft.ifft(fk * mult, axis=i)
            return out.real if np.isrealobj(f) else out
        out = f
        for _ in range(order):
            out = np.gradient(out, x, axis=i, edge_order=2)
        return out

    def integrate(self, values: Union[str, np.ndarray], over: Sequence[str]) -> np.ndarray:
        """Trapezoid integral over the named axes (periodic axes use the
        rectangle rule, which is spectrally accurate for periodic data)."""
        arr = self.fields[values] if isinstance(values, str) else np.asarray(values)
        names = list(over)
        order = sorted((self.axis_index(n) for n in names), reverse=True)
        lookup = {self.axis_index(n): n for n in names}
        for idx in order:
            name = lookup[idx]
            x = self.axes[name]
            if name in self.periodic:
                h = x[1] - x[0]
                arr = arr.sum(axis=idx) * h
            else:
                arr = trapezoid(arr, x, axis=idx)
        return arr

    def slice_axis(self, axis: str, index: int) -> "GriddedSolution":
        i = self.axis_index(axis)
        axes = {k: v for k, v in self.axes.items() if k != axis}
        fields = {k: np.take(v, index, axis=i) for k, v in self.fields.items()}
        return GriddedSolution(axes, fields, periodic=[p for p in self.periodic if p != axis])