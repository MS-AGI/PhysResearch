"""Preprocessing of experimental data (NumPy/SciPy only).

* **Baseline**: :func:`baseline_correct` (asymmetric least squares, iterative polynomial, SNIP,
  rolling minimum, median).
* **Calibration**: :func:`calibrate` (polynomial axis/gain calibration from reference points, with
  uncertainties), :func:`correct_frames` (bias/dark/flat-field).
* **Outliers**: :func:`detect_outliers` / :func:`remove_outliers` (Hampel, MAD, IQR, z-score, Grubbs).
* **Pixels**: :func:`find_bad_pixels`, :func:`fix_bad_pixels`, :func:`clean_cosmic_rays`.
* **Resampling**: :func:`resample`, :func:`rebin`, :func:`decimate`, :func:`uniform_grid`.
* **Deconvolution**: :func:`deconvolve` (Richardson-Lucy, Wiener, Tikhonov, Van Cittert) for a known
  instrument function, and :func:`lsf_from_edge` to measure one; kernel helpers.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import fft as sp_fft
from scipy import interpolate, ndimage, signal, sparse, stats
from scipy.sparse.linalg import spsolve

__all__ = [
    "baseline_correct", "Calibration", "calibrate", "correct_frames",
    "detect_outliers", "remove_outliers", "find_bad_pixels", "fix_bad_pixels", "clean_cosmic_rays",
    "resample", "rebin", "decimate", "uniform_grid",
    "gaussian_kernel", "lorentzian_kernel", "voigt_kernel", "deconvolve", "lsf_from_edge",
]

ArrayLike = Union[Sequence[float], np.ndarray]


def _mad_sigma(a: np.ndarray) -> float:
    """Robust standard deviation from the median absolute deviation (consistent for Gaussians)."""
    a = a[np.isfinite(a)]
    if a.size == 0:
        return float("nan")
    return float(1.4826 * np.median(np.abs(a - np.median(a))))


# ============================================================================= baseline
def baseline_correct(y: ArrayLike, x: Optional[ArrayLike] = None, method: str = "als", *,
                     lam: float = 1e5, p: float = 0.01, n_iter: int = 50, degree: int = 3,
                     window: Optional[int] = None, tol: float = 1e-6) -> Tuple[np.ndarray, np.ndarray]:
    """Estimate and subtract a smooth baseline. Returns ``(y - baseline, baseline)``.

    ``method``:

    * ``"als"``     asymmetric least squares (Eilers & Boelens 2005): ``lam`` smoothness (1e2..1e9),
      ``p`` asymmetry (0.001..0.1; small = baseline hugs the bottom, for positive peaks).
    * ``"poly"``    iterative polynomial of ``degree`` clipped to the data from above (modified polyfit,
      Lieberman & Gemperline); good for slowly varying backgrounds, uses ``x`` if given.
    * ``"snip"``    Statistics-sensitive Non-linear Iterative Peak-clipping (Morhac); ``window`` is the
      half-width in samples of the widest peak to remove. Robust for spectra with many peaks.
    * ``"min"``     rolling minimum then rolling mean over ``window`` (rolling-ball-like).
    * ``"median"``  rolling median over ``window`` (only for narrow features on a smooth baseline).
    """
    y = np.asarray(y, dtype=float)
    if y.ndim != 1:
        raise ValueError("baseline_correct works on 1-D data")
    n = y.size
    finite = np.isfinite(y)
    if not finite.all():
        idx = np.arange(n)
        y_work = np.interp(idx, idx[finite], y[finite])
    else:
        y_work = y
    m = method.lower()
    if m == "als":
        D = sparse.diags([1.0, -2.0, 1.0], [0, -1, -2], shape=(n, n - 2))
        H = lam * (D @ D.T)
        w = np.ones(n)
        z = y_work.copy()
        for _ in range(n_iter):
            W = sparse.spdiags(w, 0, n, n)
            z_new = spsolve((W + H).tocsc(), w * y_work)
            w_new = p * (y_work > z_new) + (1 - p) * (y_work < z_new)
            done = np.linalg.norm(z_new - z) <= tol * max(np.linalg.norm(z), 1e-300)
            z, w = z_new, w_new
            if done:
                break
        base = z
    elif m == "poly":
        xs = np.arange(n, dtype=float) if x is None else np.asarray(x, dtype=float)
        xs = (xs - xs.mean()) / (xs.std() or 1.0)
        cur = y_work.copy()
        base = cur
        for _ in range(n_iter):
            coef = np.polynomial.polynomial.polyfit(xs, cur, degree)
            base = np.polynomial.polynomial.polyval(xs, coef)
            new = np.minimum(y_work, base)
            if np.linalg.norm(new - cur) <= tol * max(np.linalg.norm(cur), 1e-300):
                cur = new
                break
            cur = new
        coef = np.polynomial.polynomial.polyfit(xs, cur, degree)
        base = np.polynomial.polynomial.polyval(xs, coef)
    elif m == "snip":
        half = int(window) if window else max(3, n // 20)
        # LLS transform keeps the clipping sensible for counting data spanning decades
        v = np.log(np.log(np.sqrt(np.clip(y_work - y_work.min(), 0, None) + 1.0) + 1.0) + 1.0)
        for k in range(1, half + 1):
            left, right = v[:-2 * k], v[2 * k:]
            mid = v[k:-k]
            v[k:-k] = np.minimum(mid, 0.5 * (left + right))
        base = (np.exp(np.exp(v) - 1.0) - 1.0) ** 2 - 1.0 + y_work.min()
    elif m == "min":
        w = int(window) if window else max(5, n // 10)
        base = ndimage.minimum_filter1d(y_work, w, mode="nearest")
        base = ndimage.uniform_filter1d(base, w, mode="nearest")
        base = np.minimum(base, y_work)
    elif m == "median":
        w = int(window) if window else max(5, n // 10)
        base = ndimage.median_filter(y_work, size=w, mode="nearest")
    else:
        raise ValueError(f"unknown baseline method {method!r}")
    base = np.asarray(base, dtype=float)
    out = y - base
    out[~finite] = np.nan
    return out, base


# ============================================================================= calibration
@dataclass
class Calibration:
    """Polynomial map ``true = c0 + c1*measured + c2*measured^2 ...`` fitted to reference points."""

    coef: np.ndarray
    cov: np.ndarray
    rms: float
    residuals: np.ndarray
    order: int
    x_ref: np.ndarray
    y_ref: np.ndarray

    def __call__(self, measured: ArrayLike) -> np.ndarray:
        return np.polynomial.polynomial.polyval(np.asarray(measured, dtype=float), self.coef)

    apply = __call__

    def uncertainty(self, measured: ArrayLike) -> np.ndarray:
        """1-sigma uncertainty of the calibrated value from the coefficient covariance."""
        m = np.asarray(measured, dtype=float)
        V = np.vander(m.ravel(), self.order + 1, increasing=True)
        return np.sqrt(np.einsum("ij,jk,ik->i", V, self.cov, V)).reshape(m.shape)

    def inverse(self, true: ArrayLike, bracket: Optional[Tuple[float, float]] = None) -> np.ndarray:
        """Measured value that maps to ``true`` (exact for order 1, root-finding above)."""
        t = np.asarray(true, dtype=float)
        if self.order == 1:
            return (t - self.coef[0]) / self.coef[1]
        lo, hi = bracket if bracket else (float(self.x_ref.min()), float(self.x_ref.max()))
        span = hi - lo
        out = np.empty(t.size)
        for i, tv in enumerate(t.ravel()):
            c = self.coef.copy()
            c[0] -= tv
            roots = np.polynomial.polynomial.polyroots(c)
            roots = roots[np.abs(roots.imag) < 1e-9].real
            if roots.size == 0:
                out[i] = np.nan
                continue
            mid = 0.5 * (lo + hi)
            out[i] = roots[np.argmin(np.abs(roots - mid))] if not bracket else \
                roots[np.argmin(np.abs(roots - np.clip(roots, lo - span, hi + span)))]
        return out.reshape(t.shape)


def calibrate(measured: ArrayLike, reference: ArrayLike, order: int = 1,
              sigma: Optional[ArrayLike] = None) -> Calibration:
    """Fit a polynomial calibration from ``measured`` reference values (e.g. detector pixels, ADC counts)
    to their known ``reference`` values (e.g. wavelengths of lamp lines, standard energies).

    ``sigma`` are 1-sigma uncertainties of the reference values (weights). The returned object is callable
    and gives calibrated axes and their propagated uncertainty. Needs ``order + 1`` or more points; with
    exactly that many the calibration is an exact interpolation and ``rms`` is zero.
    """
    m = np.asarray(measured, dtype=float).ravel()
    r = np.asarray(reference, dtype=float).ravel()
    if m.size != r.size:
        raise ValueError("measured and reference must have equal length")
    if m.size < order + 1:
        raise ValueError(f"order {order} needs at least {order + 1} reference points")
    w = np.ones(m.size) if sigma is None else 1.0 / np.asarray(sigma, dtype=float)
    mu, sc = float(m.mean()), float(m.std()) or 1.0
    t = (m - mu) / sc
    A = np.vander(t, order + 1, increasing=True)
    coef_t, *_ = np.linalg.lstsq(A * w[:, None], r * w, rcond=None)
    # back to powers of the raw measured variable
    k = order + 1
    T = np.zeros((k, k))
    for j in range(k):
        for i in range(j + 1):
            T[i, j] = math.comb(j, i) * (-mu) ** (j - i) / sc ** j
    coef = T @ coef_t
    res = np.polynomial.polynomial.polyval(m, coef) - r
    dof = m.size - k
    Aw = A * w[:, None]
    cov_t = np.linalg.pinv(Aw.T @ Aw)
    if sigma is None and dof > 0:
        cov_t = cov_t * float(np.sum(res ** 2) / dof)
    elif sigma is None:
        cov_t = cov_t * 0.0
    cov = T @ cov_t @ T.T
    rms = float(np.sqrt(np.mean(res ** 2)))
    return Calibration(coef=coef, cov=cov, rms=rms, residuals=res, order=order, x_ref=m, y_ref=r)


def correct_frames(raw: np.ndarray, *, bias: Optional[np.ndarray] = None, dark: Optional[np.ndarray] = None,
                   flat: Optional[np.ndarray] = None, flat_dark: Optional[np.ndarray] = None,
                   exposure: Optional[float] = None, dark_exposure: Optional[float] = None,
                   normalize_flat: bool = True, min_flat: float = 1e-6) -> np.ndarray:
    """Standard detector reduction: ``(raw - bias - dark*texp/tdark) / flat_normalised``.

    ``flat`` is a raw flat-field frame; it is reduced with ``bias`` and ``flat_dark`` (or ``dark``) and
    divided by its mean so the output keeps the units of ``raw``. Pixels with ``flat < min_flat`` (after
    normalisation) become NaN. Works on single frames or stacks ``(n, h, w)``.
    """
    # ``dark`` and ``flat_dark`` are bias-free (thermal-signal-only) master darks; ``raw`` and ``flat`` still contain
    # the bias. This is exactly the documented ``raw - bias - dark * texp / tdark``.
    out = np.asarray(raw, dtype=float).copy()
    if bias is not None:
        out = out - np.asarray(bias, dtype=float)
    if dark is not None:
        d = np.asarray(dark, dtype=float)
        if exposure is not None and dark_exposure is not None:
            d = d * (float(exposure) / float(dark_exposure))
        out = out - d
    if flat is not None:
        f = np.asarray(flat, dtype=float).copy()
        if bias is not None:
            f = f - np.asarray(bias, dtype=float)
        fd = flat_dark if flat_dark is not None else (dark if dark is not None and exposure is None else None)
        if fd is not None:
            f = f - np.asarray(fd, dtype=float)
        if normalize_flat:
            m = np.nanmean(f)
            f = f / m
        f = np.where(f < min_flat, np.nan, f)
        out = out / f
    return out


# ============================================================================= outliers
def detect_outliers(y: ArrayLike, method: str = "hampel", *, window: int = 11, threshold: float = 3.5,
                    alpha: float = 0.05, scale_floor: float = 0.8) -> np.ndarray:
    """Boolean mask of outliers (True = outlier). NaNs are flagged too.

    ``method``: ``"hampel"`` (rolling median +/- ``threshold`` robust sigmas, local so it survives trends and
    peaks), ``"mad"`` (global median/MAD), ``"zscore"`` (global mean/std), ``"iqr"`` (Tukey fences with
    ``threshold`` as the fence multiplier, 1.5 classic), ``"grubbs"`` (iterated Grubbs test at level
    ``alpha``; assumes normal data).

    The Hampel scale is a MAD over only ``window`` points and is itself very noisy: without a floor, a window
    that happens to be tight makes ordinary points look like outliers (about 35x the nominal false-alarm rate
    for the defaults). The local scale is therefore never allowed below ``scale_floor`` times the median of the
    local scales (the typical noise level, which still follows trends and peaks); ``scale_floor=0`` gives the
    plain local Hampel filter.
    """
    y = np.asarray(y, dtype=float)
    bad = ~np.isfinite(y)
    m = method.lower()
    yy = np.where(bad, np.nan, y)
    if m == "hampel":
        half = max(1, int(window) // 2)
        filled = np.where(bad, np.nanmedian(yy) if (~bad).any() else 0.0, y)
        pad = np.pad(filled, half, mode="reflect") if filled.size > half else np.pad(filled, half, mode="edge")
        win = np.lib.stride_tricks.sliding_window_view(pad, 2 * half + 1)
        med = np.median(win, axis=1)
        mad = 1.4826 * np.median(np.abs(win - med[:, None]), axis=1)
        floor = 1e-12 * max(float(np.nanmax(np.abs(filled))), 1.0)
        typical = float(np.median(mad)) if mad.size else 0.0
        out = np.abs(filled - med) > threshold * np.maximum(np.maximum(mad, float(scale_floor) * typical), floor)
    elif m == "mad":
        s = _mad_sigma(yy)
        out = np.abs(yy - np.nanmedian(yy)) > threshold * max(s, 1e-300)
    elif m == "zscore":
        out = np.abs(yy - np.nanmean(yy)) > threshold * max(float(np.nanstd(yy)), 1e-300)
    elif m == "iqr":
        q1, q3 = np.nanpercentile(yy, [25, 75])
        k = threshold if threshold != 3.5 else 1.5
        out = (yy < q1 - k * (q3 - q1)) | (yy > q3 + k * (q3 - q1))
    elif m == "grubbs":
        out = np.zeros(y.shape, dtype=bool)
        idx = np.where(~bad)[0]
        vals = y[idx].copy()
        while vals.size > 2:
            mu, sd = vals.mean(), vals.std(ddof=1)
            if sd == 0:
                break
            dev = np.abs(vals - mu)
            k = int(np.argmax(dev))
            G = dev[k] / sd
            n = vals.size
            t = stats.t.isf(alpha / (2 * n), n - 2)
            Gc = (n - 1) / math.sqrt(n) * math.sqrt(t ** 2 / (n - 2 + t ** 2))
            if G > Gc:
                out[idx[k]] = True
                idx = np.delete(idx, k)
                vals = np.delete(vals, k)
            else:
                break
    else:
        raise ValueError(f"unknown outlier method {method!r}")
    return np.asarray(out | bad, dtype=bool)


def remove_outliers(x: ArrayLike, y: ArrayLike, method: str = "hampel", *, replace: str = "interp",
                    yerr: Optional[ArrayLike] = None, **kw: Any):
    """Detect outliers in ``y`` and ``drop`` them, set them to ``nan`` or replace them by linear ``interp``olation.

    Returns ``(x, y, mask)`` or ``(x, y, yerr, mask)`` when ``yerr`` is given. ``mask`` is True where a point
    was flagged (relative to the input arrays).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = detect_outliers(y, method, **kw)
    if replace == "drop":
        res = (x[~mask], y[~mask]) + ((np.asarray(yerr, dtype=float)[~mask],) if yerr is not None else ())
    elif replace == "nan":
        yn = y.copy()
        yn[mask] = np.nan
        res = (x, yn) + ((np.asarray(yerr, dtype=float),) if yerr is not None else ())
    elif replace == "interp":
        yn = y.copy()
        if (~mask).sum() >= 2:
            yn[mask] = np.interp(x[mask], x[~mask], y[~mask])
        res = (x, yn) + ((np.asarray(yerr, dtype=float),) if yerr is not None else ())
    else:
        raise ValueError("replace must be 'drop', 'nan' or 'interp'")
    return res + (mask,)


# ============================================================================= pixels
def find_bad_pixels(frames: np.ndarray, *, kind: str = "all", threshold: float = 5.0,
                    flat: Optional[np.ndarray] = None, dark: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """Locate hot, dead and noisy pixels.

    ``frames`` is a stack ``(n, h, w)`` or one frame ``(h, w)``. Criteria (``threshold`` robust sigmas):

    * hot    - temporal-mean (or ``dark``) far above the frame's median;
    * dead   - mean far below the median, or exactly zero variance across a varying stack (stuck pixel),
               or very low response in the ``flat`` frame;
    * noisy  - temporal standard deviation far above its median (needs a stack).

    Returns ``{"hot", "dead", "noisy", "any"}`` boolean masks.
    """
    a = np.asarray(frames, dtype=float)
    if a.ndim == 2:
        a = a[None]
    if a.ndim != 3:
        raise ValueError("frames must be (h, w) or (n, h, w)")
    n = a.shape[0]
    mean = np.nanmean(a, axis=0) if dark is None else np.asarray(dark, dtype=float)
    med = np.nanmedian(mean)
    sig = _mad_sigma(mean.ravel()) or float(np.nanstd(mean))
    hot = mean > med + threshold * sig
    dead = mean < med - threshold * sig
    noisy = np.zeros_like(hot)
    if n > 2:
        sd = np.nanstd(a, axis=0, ddof=1)
        sd_med = np.nanmedian(sd)
        sd_sig = _mad_sigma(sd.ravel()) or float(np.nanstd(sd))
        noisy = sd > sd_med + threshold * sd_sig
        stuck = (sd == 0) & (sd_med > 0)
        dead = dead | stuck
    if flat is not None:
        f = np.asarray(flat, dtype=float)
        fm = np.nanmedian(f)
        fs = _mad_sigma(f.ravel()) or float(np.nanstd(f))
        dead = dead | (f < fm - threshold * fs)
    mask: Dict[str, np.ndarray] = {"hot": hot, "dead": dead, "noisy": noisy}
    if kind != "all":
        keep = {"hot", "dead", "noisy"} & {kind}
        for k in ("hot", "dead", "noisy"):
            if k not in keep:
                mask[k] = np.zeros_like(hot)
    mask["any"] = mask["hot"] | mask["dead"] | mask["noisy"]
    return mask


def fix_bad_pixels(image: np.ndarray, mask: np.ndarray, method: str = "median", size: int = 3) -> np.ndarray:
    """Replace flagged pixels by the median (or mean) of the good pixels in a ``size x size`` neighbourhood,
    widening the neighbourhood until at least one good pixel is found. Works on frames and stacks."""
    img = np.asarray(image, dtype=float)
    if img.ndim == 3:
        return np.stack([fix_bad_pixels(f, mask, method, size) for f in img])
    bad = np.asarray(mask, dtype=bool) | ~np.isfinite(img)
    out = img.copy()
    h, w = img.shape
    for (i, j) in zip(*np.nonzero(bad)):
        r = max(1, size // 2)
        while True:
            i0, i1, j0, j1 = max(0, i - r), min(h, i + r + 1), max(0, j - r), min(w, j + r + 1)
            patch = img[i0:i1, j0:j1]
            good = ~bad[i0:i1, j0:j1]
            if good.any():
                out[i, j] = np.median(patch[good]) if method == "median" else float(np.mean(patch[good]))
                break
            r += 1
            if r > max(h, w):
                out[i, j] = np.nan
                break
    return out


def clean_cosmic_rays(stack: np.ndarray, threshold: float = 5.0, spatial: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """Remove transient spikes (cosmic rays, hot events) from a stack ``(n, h, w)`` or a single frame.

    For stacks each pixel is compared with its temporal median (robust sigma per pixel, floored by the
    frame noise) and replaced by the median when it exceeds ``threshold`` sigmas. Single frames use a
    spatial median filter. Returns ``(clean, mask)``.
    """
    a = np.asarray(stack, dtype=float)
    if a.ndim == 2 or (a.ndim == 3 and a.shape[0] < 4) or spatial and a.ndim == 2:
        frame = a if a.ndim == 2 else a[0]
        med = ndimage.median_filter(frame, size=5, mode="nearest")
        sig = _mad_sigma((frame - med).ravel()) or 1e-12
        mask = (frame - med) > threshold * sig
        out = np.where(mask, med, frame)
        return (out if a.ndim == 2 else out[None]), (mask if a.ndim == 2 else mask[None])
    med = np.nanmedian(a, axis=0)
    dev = a - med
    sig_px = 1.4826 * np.nanmedian(np.abs(dev), axis=0)
    floor = _mad_sigma(dev.ravel()) or 1e-12
    sig_px = np.maximum(sig_px, 0.5 * floor)
    mask = dev > threshold * sig_px
    return np.where(mask, med, a), mask


# ============================================================================= resampling
def uniform_grid(x: ArrayLike, n: Optional[int] = None, dx: Optional[float] = None) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    lo, hi = float(np.nanmin(x)), float(np.nanmax(x))
    if dx is not None:
        return lo + dx * np.arange(int(math.floor((hi - lo) / dx + 1e-9)) + 1)
    n = int(n) if n else x.size
    return np.linspace(lo, hi, n)


def resample(x: ArrayLike, y: ArrayLike, new_x: Optional[ArrayLike] = None, *, n: Optional[int] = None,
             dx: Optional[float] = None, method: str = "linear", yerr: Optional[ArrayLike] = None,
             fill: Union[float, str] = "nan") -> Union[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Interpolate ``y(x)`` onto ``new_x`` (or a uniform grid of ``n`` points / spacing ``dx``).

    ``method``: ``linear``, ``cubic`` (spline), ``pchip`` and ``akima`` (shape-preserving: no overshoot),
    ``nearest``, ``fourier`` (band-limited, uniform input only). Points outside the data range become NaN
    (``fill="nan"``), the edge value (``"edge"``) or a number. With ``yerr`` and ``linear`` the uncertainty is
    propagated assuming independent errors (``sigma^2 = w^2 s1^2 + (1-w)^2 s2^2``); other methods interpolate
    ``yerr`` linearly (a conservative approximation).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    order = np.argsort(x)
    x, y = x[order], y[order]
    ye = None if yerr is None else np.asarray(yerr, dtype=float)[order]
    good = np.isfinite(x) & np.isfinite(y)
    x, y = x[good], y[good]
    if ye is not None:
        ye = ye[good]
    if new_x is None:
        new_x = uniform_grid(x, n=n, dx=dx)
    nx = np.asarray(new_x, dtype=float)
    m = method.lower()
    if m == "linear":
        yi = np.interp(nx, x, y)
    elif m == "cubic":
        yi = interpolate.CubicSpline(x, y)(nx)
    elif m == "pchip":
        yi = interpolate.PchipInterpolator(x, y)(nx)
    elif m == "akima":
        yi = interpolate.Akima1DInterpolator(x, y)(nx)
    elif m == "nearest":
        yi = interpolate.interp1d(x, y, kind="nearest", bounds_error=False, fill_value=(y[0], y[-1]))(nx)
    elif m == "fourier":
        d = np.diff(x)
        if not np.allclose(d, d[0], rtol=1e-6, atol=0):
            raise ValueError("fourier resampling needs uniformly spaced input; use resample(..., method='cubic') first")
        N = x.size
        Y = np.fft.rfft(y)
        k = np.arange(Y.size)
        T = N * d[0]
        # sinc-like trigonometric interpolation evaluated directly at nx
        ph = np.exp(2j * np.pi * np.outer(nx - x[0], k) / T)
        wgt = np.ones(Y.size)
        wgt[1:] = 2.0
        if N % 2 == 0:
            wgt[-1] = 1.0
        yi = np.real(ph @ (Y * wgt)) / N
    else:
        raise ValueError(f"unknown resample method {method!r}")
    outside = (nx < x[0]) | (nx > x[-1])
    if fill == "nan":
        yi = np.where(outside, np.nan, yi)
    elif fill == "edge":
        yi = np.where(nx < x[0], y[0], np.where(nx > x[-1], y[-1], yi))
    else:
        yi = np.where(outside, float(fill), yi)
    if ye is None:
        return nx, yi
    if m == "linear":
        j = np.clip(np.searchsorted(x, nx) - 1, 0, x.size - 2)
        w = np.clip((nx - x[j]) / (x[j + 1] - x[j]), 0.0, 1.0)
        yei = np.sqrt((1 - w) ** 2 * ye[j] ** 2 + w ** 2 * ye[j + 1] ** 2)
    else:
        yei = np.interp(nx, x, ye)
    yei = np.where(outside, np.nan if fill == "nan" else yei, yei)
    return nx, yi, yei


def rebin(x: ArrayLike, y: ArrayLike, factor: Optional[int] = None, *, edges: Optional[ArrayLike] = None,
          yerr: Optional[ArrayLike] = None, mode: str = "mean") -> Tuple[np.ndarray, ...]:
    """Bin data into coarser bins, propagating uncertainties.

    Either integer ``factor`` (consecutive groups; the remainder is dropped) or explicit ``edges`` on x.
    ``mode="mean"`` returns the (weighted if ``yerr``) mean per bin with its standard error; ``"sum"`` returns
    totals (counts), which conserve the integral. Returns ``(x_bin, y_bin[, yerr_bin])`` with bin centres as
    the mean x of the members. Empty bins are NaN.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ye = None if yerr is None else np.asarray(yerr, dtype=float)
    if (factor is None) == (edges is None):
        raise ValueError("give exactly one of factor or edges")
    if factor is not None:
        f = int(factor)
        nb = x.size // f
        groups = np.repeat(np.arange(nb), f)
        sel = slice(0, nb * f)
        xs, ys = x[sel], y[sel]
        es = ye[sel] if ye is not None else None
    else:
        e = np.asarray(edges, dtype=float)
        groups = np.digitize(x, e) - 1
        nb = e.size - 1
        ok = (groups >= 0) & (groups < nb)
        xs, ys, groups = x[ok], y[ok], groups[ok]
        es = ye[ok] if ye is not None else None
    xo = np.full(nb, np.nan)
    yo = np.full(nb, np.nan)
    eo = np.full(nb, np.nan)
    for b in range(nb):
        s = groups == b
        k = int(s.sum())
        if k == 0:
            continue
        xo[b] = xs[s].mean()
        yv = ys[s]
        if mode == "sum":
            yo[b] = yv.sum()
            eo[b] = np.sqrt(np.sum(es[s] ** 2)) if es is not None else (math.sqrt(k) * yv.std(ddof=1) if k > 1 else np.nan)
        elif mode == "mean":
            if es is not None:
                w = 1.0 / es[s] ** 2
                yo[b] = np.sum(w * yv) / w.sum()
                eo[b] = 1.0 / math.sqrt(w.sum())
            else:
                yo[b] = yv.mean()
                eo[b] = yv.std(ddof=1) / math.sqrt(k) if k > 1 else np.nan
        else:
            raise ValueError("mode must be 'mean' or 'sum'")
    return (xo, yo, eo) if (ye is not None or mode == "mean" or mode == "sum") else (xo, yo)


def decimate(x: ArrayLike, y: ArrayLike, q: int, *, zero_phase: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """Anti-aliased downsampling by an integer ``q`` (low-pass filter, then keep every ``q``-th point).
    Requires uniformly sampled data."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    yd = signal.decimate(y, int(q), zero_phase=zero_phase)
    return x[::int(q)][:yd.size], yd


# ============================================================================= deconvolution
def gaussian_kernel(fwhm: float, dx: float, half_width: Optional[float] = None) -> np.ndarray:
    """Unit-area sampled Gaussian with the given FWHM (same units as ``dx``)."""
    s = fwhm / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    hw = half_width if half_width is not None else 5.0 * s
    k = int(math.ceil(hw / dx))
    t = np.arange(-k, k + 1) * dx
    g = np.exp(-0.5 * (t / s) ** 2)
    return g / g.sum()


def lorentzian_kernel(fwhm: float, dx: float, half_width: Optional[float] = None) -> np.ndarray:
    hw = half_width if half_width is not None else 20.0 * fwhm
    k = int(math.ceil(hw / dx))
    t = np.arange(-k, k + 1) * dx
    g = 1.0 / (1.0 + (2.0 * t / fwhm) ** 2)
    return g / g.sum()


def voigt_kernel(fwhm_gauss: float, fwhm_lorentz: float, dx: float, half_width: Optional[float] = None) -> np.ndarray:
    from scipy.special import voigt_profile
    sg = fwhm_gauss / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    gam = fwhm_lorentz / 2.0
    hw = half_width if half_width is not None else max(5.0 * sg, 20.0 * fwhm_lorentz)
    k = int(math.ceil(hw / dx))
    t = np.arange(-k, k + 1) * dx
    g = voigt_profile(t, sg, gam)
    return g / g.sum()


def _centered_psf(kernel: np.ndarray, shape: Tuple[int, ...]) -> np.ndarray:
    """Embed a kernel in an array of ``shape`` with its centre at index 0 (for FFT convolution)."""
    out = np.zeros(shape)
    sl = tuple(slice(0, s) for s in kernel.shape)
    out[sl] = kernel
    for ax, s in enumerate(kernel.shape):
        out = np.roll(out, -(s // 2), axis=ax)
    return out


def deconvolve(y: ArrayLike, kernel: Union[ArrayLike, Callable[[np.ndarray], np.ndarray]], *,
               method: str = "richardson_lucy", dx: Optional[float] = None, n_iter: int = 50,
               reg: float = 1e-3, noise_to_signal: Optional[float] = None, pad: Optional[int] = None,
               background: float = 0.0, relaxation: float = 1.0) -> np.ndarray:
    """Remove an instrument response (line-spread / point-spread function) from data on a **uniform** grid.

    ``kernel`` is the sampled response (any length, odd preferred; normalised to unit sum internally) or a
    callable evaluated on the offsets ``k*dx`` (needs ``dx``). 1-D or 2-D data.

    ``method``:

    * ``"richardson_lucy"`` iterative, positivity-preserving, appropriate for Poisson (counting) data;
      ``n_iter`` is the regulariser (more iterations amplify noise). ``background`` is subtracted first
      and added back.
    * ``"wiener"``     ``H* / (|H|^2 + NSR)`` with ``noise_to_signal`` (default ``reg``).
    * ``"tikhonov"``   ``H* / (|H|^2 + reg)`` (same form, constant regularisation).
    * ``"van_cittert"`` ``n_iter`` linear iterations ``x += relaxation (y - h*x)``.

    Boundaries are handled by reflective padding (``pad`` samples, default: kernel half-width x 2).
    """
    d = np.asarray(y, dtype=float)
    if callable(kernel):
        if dx is None:
            raise ValueError("a callable kernel needs dx")
        # sample far enough that the response has decayed; user supplies shape through the callable
        k = max(8, min(d.shape[0] // 2 - 1, 200))
        kv = np.asarray(kernel(np.arange(-k, k + 1) * dx), dtype=float)
    else:
        kv = np.asarray(kernel, dtype=float)
    if kv.ndim != d.ndim:
        raise ValueError("kernel and data must have the same number of dimensions")
    s = kv.sum()
    if s == 0:
        raise ValueError("kernel sums to zero")
    kv = kv / s
    p = int(pad) if pad is not None else int(2 * max(kv.shape))
    p = min(p, min(d.shape) - 1)
    dp = np.pad(d, p, mode="reflect") if p > 0 else d
    H = np.fft.rfftn(_centered_psf(kv, dp.shape))
    axes = tuple(range(dp.ndim))  # give axes whenever s is given

    def conv(a):
        return sp_fft.irfftn(np.fft.rfftn(a) * H, s=dp.shape, axes=axes)

    m = method.lower()
    if m == "richardson_lucy":
        obs = np.clip(dp - background, 1e-12, None)
        est = np.full_like(obs, obs.mean())
        Hc = np.conj(H)
        for _ in range(n_iter):
            ratio = obs / np.clip(conv(est), 1e-12, None)
            est = est * sp_fft.irfftn(np.fft.rfftn(ratio) * Hc, s=dp.shape, axes=axes)
        est = est + background
    elif m in ("wiener", "tikhonov"):
        lam = reg if (m == "tikhonov" or noise_to_signal is None) else noise_to_signal
        G = np.conj(H) / (np.abs(H) ** 2 + lam)
        est = sp_fft.irfftn(np.fft.rfftn(dp) * G, s=dp.shape, axes=axes)
    elif m == "van_cittert":
        est = dp.copy()
        for _ in range(n_iter):
            est = est + relaxation * (dp - conv(est))
    else:
        raise ValueError(f"unknown deconvolution method {method!r}")
    if p > 0:
        sl = tuple(slice(p, -p) for _ in range(d.ndim))
        est = est[sl]
    return est


def lsf_from_edge(x: ArrayLike, y: ArrayLike, *, smooth: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Line-spread function from a measured edge (step response): its derivative, normalised to unit area.

    Returns ``(x_mid, lsf)``. Use a clean, high-contrast edge, optionally ``smooth`` (moving-average samples)
    to tame noise before differentiating.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if smooth and smooth > 1:
        y = np.convolve(y, np.ones(int(smooth)) / int(smooth), mode="same")
    d = np.diff(y) / np.diff(x)
    xm = 0.5 * (x[1:] + x[:-1])
    if np.sum(d) < 0:
        d = -d
    area = np.sum(0.5 * (d[1:] + d[:-1]) * np.diff(xm))
    return xm, d / area if area != 0 else d