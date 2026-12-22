"""Line shapes, peak finding and multi-peak fitting for spectra and signals.

Profiles are parameterised by *area*, centre and FWHM so that fitted areas are directly comparable and
the parameters are close to orthogonal: :func:`gaussian`, :func:`lorentzian`, :func:`voigt`,
:func:`pseudo_voigt`, :func:`pearson_vii`, :func:`asymmetric_lorentzian`-style skewed lines through
:func:`skew_gaussian`, and :func:`breit_wigner` (Fano). :func:`find_peaks_snr` locates peaks with a robust noise
estimate and :func:`fit_peaks` fits any number of them plus a polynomial background, with weighted least
squares, shared widths and uncertainties.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import signal, special

from .fitting import FitResult, curve_fit

__all__ = [
    "gaussian", "lorentzian", "voigt", "pseudo_voigt", "pearson_vii", "skew_gaussian", "fano",
    "voigt_fwhm", "PROFILES", "Peak", "find_peaks_snr", "fit_peaks", "estimate_noise",
]

ArrayLike = Union[Sequence[float], np.ndarray]
_C_G = 2.0 * math.sqrt(2.0 * math.log(2.0))           # FWHM = _C_G * sigma
_LN2 = math.log(2.0)


# ----------------------------------------------------------------------------- profiles (unit-area x area)
def gaussian(x: ArrayLike, area: float, center: float, fwhm: float) -> np.ndarray:
    """Gaussian of integral ``area`` and full width at half maximum ``fwhm``."""
    s = fwhm / _C_G
    x = np.asarray(x, dtype=float)
    return area / (s * math.sqrt(2.0 * math.pi)) * np.exp(-0.5 * ((x - center) / s) ** 2)


def lorentzian(x: ArrayLike, area: float, center: float, fwhm: float) -> np.ndarray:
    """Lorentzian (Cauchy) of integral ``area`` and FWHM ``fwhm``."""
    g = fwhm / 2.0
    x = np.asarray(x, dtype=float)
    return area * g / (math.pi * ((x - center) ** 2 + g ** 2))


def voigt(x: ArrayLike, area: float, center: float, fwhm_gauss: float, fwhm_lorentz: float) -> np.ndarray:
    """Voigt profile (Gaussian convolved with Lorentzian) of integral ``area``; the two FWHMs are those of the
    components. Evaluated with the Faddeeva function (accurate in the far wings)."""
    s = fwhm_gauss / _C_G
    gam = fwhm_lorentz / 2.0
    return area * special.voigt_profile(np.asarray(x, dtype=float) - center, s, gam)


def voigt_fwhm(fwhm_gauss: float, fwhm_lorentz: float) -> float:
    """Total FWHM of a Voigt profile (Olivero & Longbothum 1977, accurate to ~0.02 %)."""
    fl, fg = fwhm_lorentz, fwhm_gauss
    return 0.5346 * fl + math.sqrt(0.2166 * fl ** 2 + fg ** 2)


def pseudo_voigt(x: ArrayLike, area: float, center: float, fwhm: float, eta: float) -> np.ndarray:
    """Linear mix ``eta * Lorentzian + (1-eta) * Gaussian`` of equal FWHM (cheap Voigt stand-in); ``0<=eta<=1``."""
    return eta * lorentzian(x, area, center, fwhm) + (1.0 - eta) * gaussian(x, area, center, fwhm)


def pearson_vii(x: ArrayLike, area: float, center: float, fwhm: float, m: float) -> np.ndarray:
    """Pearson VII (``m = 1`` Lorentzian, ``m -> inf`` Gaussian). Unit-area normalised, ``m > 1/2``."""
    x = np.asarray(x, dtype=float)
    a = fwhm / (2.0 * math.sqrt(2.0 ** (1.0 / m) - 1.0))
    norm = special.gamma(m) / (a * math.sqrt(math.pi) * special.gamma(m - 0.5))
    return area * norm * (1.0 + ((x - center) / a) ** 2) ** (-m)


def skew_gaussian(x: ArrayLike, area: float, center: float, fwhm: float, skew: float) -> np.ndarray:
    """Skew-normal peak (asymmetric tails): ``2/s phi(z) Phi(skew z)`` with ``center`` the location parameter."""
    s = fwhm / _C_G
    z = (np.asarray(x, dtype=float) - center) / s
    return area * 2.0 / s * special.ndtr(skew * z) * np.exp(-0.5 * z ** 2) / math.sqrt(2.0 * math.pi)


def fano(x: ArrayLike, area: float, center: float, fwhm: float, q: float) -> np.ndarray:
    """Fano / Breit-Wigner-Fano line ``A (q + e)^2 / (1 + e^2)`` with ``e = 2 (x - center)/fwhm``.
    For ``|q| -> inf`` it tends to a Lorentzian; ``area`` scales the amplitude (``area/(pi fwhm/2)`` at q->inf
    gives the Lorentzian height) so the parameter is only a scale for finite ``q``."""
    e = 2.0 * (np.asarray(x, dtype=float) - center) / fwhm
    return area / (math.pi * fwhm / 2.0) * (q + e) ** 2 / ((1.0 + e ** 2) * (1.0 + q ** 2))


# name -> (callable, shape parameter names, default shape guesses, bounds of shape params)
PROFILES: Dict[str, Tuple[Callable[..., np.ndarray], Tuple[str, ...], Tuple[float, ...], Tuple[Tuple[float, float], ...]]] = {
    "gaussian": (gaussian, (), (), ()),
    "lorentzian": (lorentzian, (), (), ()),
    "pseudo_voigt": (pseudo_voigt, ("eta",), (0.5,), ((0.0, 1.0),)),
    "pearson_vii": (pearson_vii, ("m",), (2.0,), ((0.55, 200.0),)),
    "skew_gaussian": (skew_gaussian, ("skew",), (0.1,), ((-20.0, 20.0),)),
    "voigt": (voigt, ("fwhm_lorentz",), (None,), ((0.0, np.inf),)),   # fwhm -> fwhm_gauss
}


# ----------------------------------------------------------------------------- noise + peak finding
def estimate_noise(y: ArrayLike, method: str = "diff") -> float:
    """Robust standard deviation of the noise on ``y``.

    ``"diff"`` uses the MAD of second differences (insensitive to smooth structure and peaks, assumes
    uncorrelated noise); ``"mad"`` uses the MAD of the data about their median (assumes a flat signal)."""
    y = np.asarray(y, dtype=float)
    y = y[np.isfinite(y)]
    if method == "diff":
        d = y[2:] - 2.0 * y[1:-1] + y[:-2]
        return float(1.4826 * np.median(np.abs(d - np.median(d))) / math.sqrt(6.0))
    if method == "mad":
        return float(1.4826 * np.median(np.abs(y - np.median(y))))
    raise ValueError("method must be 'diff' or 'mad'")


@dataclass
class Peak:
    index: int
    x: float
    height: float
    fwhm: float
    prominence: float
    snr: float
    area: float
    left_x: float
    right_x: float


def find_peaks_snr(x: ArrayLike, y: ArrayLike, *, min_snr: float = 5.0, noise: Optional[float] = None,
                   smooth: int = 0, min_distance: Optional[float] = None, min_fwhm: Optional[float] = None,
                   max_peaks: Optional[int] = None, negative: bool = False) -> List[Peak]:
    """Locate peaks whose prominence exceeds ``min_snr`` times the noise; sorted by decreasing height.

    ``x`` may be non-uniform (positions, widths and areas are interpolated into x units). ``smooth`` is a
    Savitzky-Golay window (odd, samples) applied only to *find* peaks; reported heights use the raw data.
    ``min_distance`` and ``min_fwhm`` are in x units (``min_fwhm`` defaults to 3 sample spacings, which rejects
    single-sample noise spikes). Set ``negative`` to find dips.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if negative:
        y = -y
    n = noise if noise is not None else estimate_noise(y)
    ys = signal.savgol_filter(y, smooth, 3) if smooth and smooth >= 5 else y
    dx = float(np.median(np.diff(x)))
    dist = max(1, int(round(min_distance / abs(dx)))) if min_distance else None
    idx, props = signal.find_peaks(ys, prominence=min_snr * n, distance=dist)
    if idx.size == 0:
        return []
    widths, wh, lpos, rpos = signal.peak_widths(ys, idx, rel_height=0.5, prominence_data=(props["prominences"], props["left_bases"], props["right_bases"]))
    ar = np.arange(x.size, dtype=float)
    lx, rx = np.interp(lpos, ar, x), np.interp(rpos, ar, x)
    out: List[Peak] = []
    # features narrower than ~3 samples are not resolved: single-sample noise spikes
    floor_fwhm = min_fwhm if min_fwhm is not None else 3.0 * abs(dx)
    for k, i in enumerate(idx):
        fw = abs(rx[k] - lx[k])
        if fw < floor_fwhm:
            continue
        h = float(y[i])
        pr = float(props["prominences"][k])
        out.append(Peak(index=int(i), x=float(x[i]), height=(-h if negative else h), fwhm=float(fw), prominence=pr,
                        snr=pr / n if n > 0 else float("inf"), area=float(pr * fw * 1.0644),
                        left_x=float(lx[k]), right_x=float(rx[k])))
    out.sort(key=lambda p: -p.prominence)
    return out[:max_peaks] if max_peaks else out


# ----------------------------------------------------------------------------- multi-peak fit
def fit_peaks(x: ArrayLike, y: ArrayLike, peaks: Optional[Union[int, Sequence[Union[float, Peak, Dict[str, float]]]]] = None, *,
              profile: str = "voigt", background: Union[int, str, None] = 1, yerr: Optional[ArrayLike] = None,
              xerr: Optional[ArrayLike] = None, min_snr: float = 5.0, share_width: bool = False,
              share_shape: bool = False, bounds_halfwidth: Optional[float] = None,
              absolute_sigma: Optional[bool] = None, loss: str = "linear") -> FitResult:
    """Fit one or several peaks on a polynomial background, with parameter uncertainties.

    ``peaks``: ``None`` (auto-detect with :func:`find_peaks_snr`), an ``int`` (the strongest N detected), or a
    list of centres / :class:`Peak` / dicts with ``center`` (and optional ``area``, ``fwhm``). ``profile``:
    ``gaussian``, ``lorentzian``, ``voigt`` (the two widths are ``fwhm_gauss`` and ``fwhm_lorentz``),
    ``pseudo_voigt``, ``pearson_vii``, ``skew_gaussian``. ``background``: polynomial degree
    (``0``..``n``, default linear) or ``None``/``"none"`` for no background. ``share_width`` forces one FWHM
    for all peaks (e.g. an instrument-limited resolution); ``share_shape`` ties the shape parameter
    (``eta``, ``m``...). ``bounds_halfwidth`` bounds the centres (default: half the data span / n peaks).

    Parameter names are ``bg0, bg1, ...`` and ``p1_area, p1_center, p1_fwhm`` (+ shape) per peak; with
    ``share_width`` the width is ``fwhm`` and with ``share_shape`` the shape is shared without a prefix.
    Areas, not heights, are fitted; ``fit.peak_table()``-style summaries are in ``result.params``.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile!r}; choose from {sorted(PROFILES)}")
    fn, shape_names, shape_guess, shape_bounds = PROFILES[profile]
    guesses: List[Dict[str, float]] = []
    if peaks is None or isinstance(peaks, int):
        found = find_peaks_snr(x, y, min_snr=min_snr, max_peaks=peaks if isinstance(peaks, int) else None)
        if not found:
            raise ValueError("no peaks found; pass explicit centres or lower min_snr")
        for p in found:
            guesses.append(dict(center=p.x, fwhm=p.fwhm, area=p.area))
    else:
        for p in peaks:
            if isinstance(p, Peak):
                guesses.append(dict(center=p.x, fwhm=p.fwhm, area=p.area))
            elif isinstance(p, dict):
                guesses.append(dict(p))
            else:
                guesses.append(dict(center=float(p)))
    span = float(x.max() - x.min())
    dxm = float(np.median(np.abs(np.diff(x))))
    npk = len(guesses)
    bg = None if background in (None, "none") else int(background)
    # fill defaults
    ysm = y - (np.percentile(y, 10) if bg is not None else 0.0)
    for g in guesses:
        c = g["center"]
        g.setdefault("fwhm", max(3 * dxm, span / (10 * npk)))
        if "area" not in g:
            j = int(np.argmin(np.abs(x - c)))
            g["area"] = float(max(ysm[j], 1e-12) * g["fwhm"] * 1.0644)
    half = bounds_halfwidth if bounds_halfwidth is not None else 0.5 * span / npk

    names: List[str] = []
    p0: List[float] = []
    lo: List[float] = []
    hi: List[float] = []
    if bg is not None:
        c0 = float(np.percentile(y, 10))
        for k in range(bg + 1):
            names.append(f"bg{k}")
            p0.append(c0 if k == 0 else 0.0)
            lo.append(-np.inf)
            hi.append(np.inf)
    two_width = profile == "voigt"
    # per-peak layout
    layout: List[List[str]] = []
    for i, g in enumerate(guesses, start=1):
        pre = f"p{i}_"
        cols = []
        for nm, v, a, b in ((pre + "area", g["area"], -np.inf if profile in ("skew_gaussian", "fano") else 0.0, np.inf),
                            (pre + "center", g["center"], g["center"] - half, g["center"] + half)):
            names.append(nm); p0.append(v); lo.append(a); hi.append(b); cols.append(nm)
        if two_width:
            wnames = ["fwhm_gauss", "fwhm_lorentz"] if share_width else [pre + "fwhm_gauss", pre + "fwhm_lorentz"]
            for w in wnames:
                if w not in names:
                    names.append(w); p0.append(g["fwhm"] * 0.6); lo.append(1e-12); hi.append(span); 
                cols.append(w)
        else:
            w = "fwhm" if share_width else pre + "fwhm"
            if w not in names:
                names.append(w); p0.append(g["fwhm"]); lo.append(dxm * 0.3); hi.append(span)
            cols.append(w)
        if not two_width:
            for sname, sg, sb in zip(shape_names, shape_guess, shape_bounds):
                w = sname if share_shape else pre + sname
                if w not in names:
                    names.append(w); p0.append(g.get(sname, sg)); lo.append(sb[0]); hi.append(sb[1])
                cols.append(w)
        layout.append(cols)
    idx = {nm: k for k, nm in enumerate(names)}
    nbg = (bg + 1) if bg is not None else 0

    def model(xx, *p):
        xx = np.asarray(xx, dtype=float)
        out = np.zeros_like(xx)
        if nbg:
            xs = (xx - x.mean()) / (span or 1.0)
            out = out + np.polynomial.polynomial.polyval(xs, [p[k] for k in range(nbg)])
        for cols in layout:
            out = out + fn(xx, *[p[idx[c]] for c in cols])
        return out

    # background in a scaled variable improves conditioning, so rescale the initial guess of bg1..:
    xs0 = (x - x.mean()) / (span or 1.0)
    if nbg > 1:
        pre_fit = np.polynomial.polynomial.polyfit(xs0, y, nbg - 1)
        for k in range(1, nbg):
            p0[k] = float(pre_fit[k]) * 0.0
    res = curve_fit(model, x, y, p0=p0, yerr=yerr, xerr=xerr, bounds=(np.array(lo), np.array(hi)),
                    param_names=names, absolute_sigma=absolute_sigma, loss=loss)
    return res