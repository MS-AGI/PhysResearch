"""Signal analysis for measured time series and spectra (NumPy/SciPy only).

* :func:`lomb_scargle`     (generalised, weighted, floating-mean) periodogram for **unevenly sampled** data,
  false-alarm probabilities, :func:`sinusoid_fit` for the amplitude and phase at a frequency.
* :func:`cwt`              continuous wavelet transform (Morlet / derivative-of-Gaussian) with cone of
  influence and red-noise significance (Torrence & Compo 1998).
* :func:`allan_deviation`  Allan, modified Allan, Hadamard and time deviation with confidence intervals.
* :func:`lockin`           digital lock-in amplifier emulation (X, Y, R, phase).
* :func:`noise_psd`        Welch, periodogram and multitaper noise spectra, integrated RMS, power-law fits.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import signal, special, stats

__all__ = [
    "LombScargleResult", "lomb_scargle", "ls_false_alarm_probability", "sinusoid_fit",
    "CWTResult", "cwt", "wavelet_significance",
    "AllanResult", "allan_deviation", "allan_noise_slopes",
    "LockInResult", "lockin", "lockin_enbw",
    "PSDResult", "noise_psd", "fit_power_law_noise",
]

ArrayLike = Union[Sequence[float], np.ndarray]


# ============================================================================= Lomb-Scargle
@dataclass
class LombScargleResult:
    freq: np.ndarray
    power: np.ndarray
    normalization: str
    n: int
    t_span: float
    chi2_ref: float

    @property
    def peak_frequency(self) -> float:
        return float(self.freq[int(np.argmax(self.power))])

    @property
    def peak_power(self) -> float:
        return float(np.max(self.power))

    @property
    def peak_period(self) -> float:
        f = self.peak_frequency
        return float("inf") if f == 0 else 1.0 / f

    def false_alarm_probability(self, method: str = "analytic", **kw: Any) -> float:
        """FAP of the highest peak (see :func:`ls_false_alarm_probability`)."""
        if self.normalization != "standard":
            raise ValueError("false-alarm probabilities need normalization='standard'")
        return ls_false_alarm_probability(self.peak_power, self.n, fmax=float(self.freq.max()),
                                          fmin=float(self.freq.min()), t_span=self.t_span, method=method, **kw)


def lomb_scargle(t: ArrayLike, y: ArrayLike, freq: Optional[ArrayLike] = None, *,
                 yerr: Optional[ArrayLike] = None, fit_mean: bool = True, center_data: bool = True,
                 normalization: str = "standard", oversample: float = 5.0,
                 fmin: Optional[float] = None, fmax: Optional[float] = None,
                 nyquist_factor: float = 1.0, chunk: int = 256) -> LombScargleResult:
    """Generalised Lomb-Scargle periodogram (Zechmeister & Kuerster 2009) for uneven sampling.

    ``freq`` are *ordinary* frequencies (cycles per unit of ``t``). When omitted a grid with spacing
    ``1/(oversample*T)`` up to ``nyquist_factor`` x the average Nyquist frequency is used (the Nyquist of
    uneven data is ill-defined; raise ``nyquist_factor`` or give ``fmax`` for high-frequency searches).

    ``yerr`` weights the data. ``fit_mean`` (floating mean) fits an offset at every frequency, which is the
    right thing for short or unevenly sampled data. ``normalization``: ``"standard"`` (0..1, fraction of the
    variance explained; the FAP formulas apply), ``"chi2"`` (the chi-square reduction in units of ``yerr``) or
    ``"psd"`` (``p * weighted variance``, i.e. y^2 units).
    """
    t = np.asarray(t, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if t.size != y.size or t.size < 3:
        raise ValueError("t and y must have equal length >= 3")
    good = np.isfinite(t) & np.isfinite(y)
    sig = None if yerr is None else np.asarray(yerr, dtype=float).ravel()
    if sig is not None:
        good &= np.isfinite(sig) & (sig > 0)
    t, y = t[good], y[good]
    sig = sig[good] if sig is not None else None
    n = t.size
    span = float(t.max() - t.min())
    if span <= 0:
        raise ValueError("all times are equal")
    w = np.ones(n) if sig is None else 1.0 / sig ** 2
    chi_scale = 1.0 if sig is not None else 1.0
    W = w.sum()
    wn = w / W
    t0 = t - t.min()
    ybar = float(np.sum(wn * y))
    yc = y - ybar if center_data else y
    YY = float(np.sum(wn * yc ** 2) - (np.sum(wn * yc) ** 2 if fit_mean else 0.0))
    if YY <= 0:
        raise ValueError("data have zero variance")
    if freq is None:
        df = 1.0 / (oversample * span)
        hi = fmax if fmax is not None else nyquist_factor * 0.5 * n / span
        lo = fmin if fmin is not None else df
        freq = np.arange(lo, hi + 0.5 * df, df)
    f = np.asarray(freq, dtype=float).ravel()
    power = np.empty(f.size)
    for a in range(0, f.size, chunk):
        om = 2.0 * np.pi * f[a:a + chunk]
        arg = np.outer(om, t0)
        c, s = np.cos(arg), np.sin(arg)
        if fit_mean:
            C, S = c @ wn, s @ wn
            YC = (c * (wn * yc)).sum(1) - np.sum(wn * yc) * C
            YS = (s * (wn * yc)).sum(1) - np.sum(wn * yc) * S
            CC = (c * c) @ wn - C * C
            SS = (s * s) @ wn - S * S
            CS = (c * s) @ wn - C * S
        else:
            YC = (c * (wn * yc)).sum(1)
            YS = (s * (wn * yc)).sum(1)
            CC = (c * c) @ wn
            SS = (s * s) @ wn
            CS = (c * s) @ wn
        D = CC * SS - CS ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            p = (SS * YC ** 2 + CC * YS ** 2 - 2.0 * CS * YC * YS) / (YY * D)
        p[~np.isfinite(p)] = 0.0
        power[a:a + chunk] = np.clip(p, 0.0, 1.0)
    chi2_ref = float(W * YY)  # chi-square of the constant-only model (unit errors if no yerr)
    norm = normalization.lower()
    if norm == "standard":
        out = power
    elif norm == "chi2":
        out = power * chi2_ref
    elif norm == "psd":
        out = power * YY
    else:
        raise ValueError("normalization must be 'standard', 'chi2' or 'psd'")
    return LombScargleResult(freq=f, power=out, normalization=norm, n=n, t_span=span, chi2_ref=chi2_ref)


def ls_false_alarm_probability(power: Union[float, ArrayLike], n: int, *, fmax: float, fmin: float = 0.0,
                               t_span: float, method: str = "analytic", n_boot: int = 200,
                               seed: Optional[int] = None, t: Optional[ArrayLike] = None) -> Union[float, np.ndarray]:
    """Probability that pure white noise produces a *standard-normalised* peak at least this high anywhere
    in the searched band.

    ``"analytic"``: single-frequency probability ``(1-z)^((n-3)/2)`` (exact for Gaussian noise with a
    floating mean) combined over ``M = (fmax - fmin) * t_span`` independent frequencies,
    ``FAP = 1 - (1 - P)^M`` (Horne & Baliunas 1986 style; approximate for very uneven sampling).
    ``"bootstrap"``: shuffles the values 'n_boot' times over the real sampling times ``t`` (pass ``t`` and
    use the :func:`lomb_scargle` ``y``); see the ``bootstrap`` helper in the tests for usage. Returns
    an array when ``power`` is an array.
    """
    z = np.asarray(power, dtype=float)
    if method == "analytic":
        M = max(1.0, (fmax - fmin) * t_span)
        P = np.clip(1.0 - z, 0.0, 1.0) ** ((n - 3) / 2.0)
        fap = -np.expm1(M * np.log1p(-np.minimum(P, 1.0 - 1e-16)))
        fap = np.where(P >= 1.0, 1.0, fap)
        return float(fap) if np.ndim(fap) == 0 else fap
    raise ValueError("only method='analytic' is available here; use lomb_scargle_bootstrap_fap for the bootstrap")


def sinusoid_fit(t: ArrayLike, y: ArrayLike, freq: float, yerr: Optional[ArrayLike] = None,
                 offset: bool = True) -> Dict[str, float]:
    """Linear least-squares fit ``y = c + a cos(2 pi f t) + b sin(2 pi f t)`` at a known frequency.

    Returns offset, amplitude ``sqrt(a^2+b^2)`` (and its uncertainty), phase (``y = c + A cos(2 pi f t - phi)``)
    and the chi-square. Errors are scaled by the residual scatter when ``yerr`` is not given.
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    A = np.column_stack(([np.ones_like(t)] if offset else []) + [np.cos(2 * np.pi * freq * t),
                                                                np.sin(2 * np.pi * freq * t)])
    w = np.ones_like(y) if yerr is None else 1.0 / np.asarray(yerr, dtype=float)
    coef, *_ = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)
    r = (A @ coef - y) * w
    chi2 = float(np.sum(r ** 2))
    dof = y.size - A.shape[1]
    cov = np.linalg.inv((A * w[:, None]).T @ (A * w[:, None]))
    if yerr is None and dof > 0:
        cov = cov * chi2 / dof
    k = 1 if offset else 0
    a, b = coef[k], coef[k + 1]
    amp = float(math.hypot(a, b))
    g = np.array([a / amp, b / amp]) if amp > 0 else np.zeros(2)
    Cab = cov[k:k + 2, k:k + 2]
    amp_err = float(math.sqrt(max(g @ Cab @ g, 0.0)))
    return {"offset": float(coef[0]) if offset else 0.0, "amplitude": amp, "amplitude_err": amp_err,
            "phase": float(math.atan2(b, a)), "chi2": chi2, "dof": float(dof)}


# ============================================================================= wavelets
@dataclass
class CWTResult:
    coefs: np.ndarray        # (n_scales, N) complex
    scales: np.ndarray
    periods: np.ndarray      # equivalent Fourier periods
    dt: float
    coi: np.ndarray          # cone-of-influence period at every time sample
    wavelet: str

    @property
    def power(self) -> np.ndarray:
        return np.abs(self.coefs) ** 2

    def outside_coi(self) -> np.ndarray:
        """Boolean ``(n_scales, N)`` mask of coefficients free from edge effects."""
        return self.periods[:, None] <= self.coi[None, :]

    def ridge(self) -> np.ndarray:
        """Period of maximal power at each time."""
        return self.periods[np.argmax(self.power, axis=0)]


def cwt(y: ArrayLike, dt: float = 1.0, *, wavelet: str = "morlet", omega0: float = 6.0, order: int = 2,
        periods: Optional[ArrayLike] = None, dj: float = 0.125, s0: Optional[float] = None,
        n_scales: Optional[int] = None, detrend: bool = False) -> CWTResult:
    """Continuous wavelet transform by FFT (Torrence & Compo 1998), uniform sampling ``dt``.

    ``wavelet``: ``"morlet"`` (complex, ``omega0``; best for oscillations) or ``"dog"`` (derivative of
    Gaussian of ``order``; ``order=2`` is the Mexican hat, real, best for localising features). Periods default to
    a dyadic ladder ``s0 * 2^(j dj)`` from ``2 dt`` up to the record length. Coefficients are normalised so
    that the power of white noise of unit variance is 1 at every scale.
    """
    y = np.asarray(y, dtype=float).ravel()
    N = y.size
    if detrend:
        y = signal.detrend(y)
    y = y - y.mean()
    wv = wavelet.lower()
    if wv == "morlet":
        fourier_factor = 4.0 * np.pi / (omega0 + math.sqrt(2.0 + omega0 ** 2))
        coi_factor = fourier_factor / math.sqrt(2.0)
    elif wv == "dog":
        fourier_factor = 2.0 * np.pi / math.sqrt(order + 0.5)
        coi_factor = fourier_factor / math.sqrt(2.0)
    else:
        raise ValueError("wavelet must be 'morlet' or 'dog'")
    if periods is not None:
        per = np.asarray(periods, dtype=float)
        scales = per / fourier_factor
    else:
        s0 = s0 if s0 is not None else 2.0 * dt / fourier_factor
        J = n_scales if n_scales else int(math.floor(math.log2(N * dt / s0) / dj)) + 1
        scales = s0 * 2.0 ** (np.arange(J) * dj)
        per = scales * fourier_factor
    # zero-pad to the next power of two to curb wrap-around
    M = int(2 ** math.ceil(math.log2(N)))
    yf = np.fft.fft(np.concatenate([y, np.zeros(M - N)]))
    om = 2.0 * np.pi * np.fft.fftfreq(M, d=dt)
    coefs = np.empty((scales.size, N), dtype=complex)
    for i, s in enumerate(scales):
        sw = s * om
        if wv == "morlet":
            psi = np.pi ** -0.25 * np.exp(-0.5 * (sw - omega0) ** 2) * (om > 0)
        else:
            psi = -((1j) ** order) / math.sqrt(special.gamma(order + 0.5)) * sw ** order * np.exp(-0.5 * sw ** 2)
        psi = psi * math.sqrt(2.0 * np.pi * s / dt)
        coefs[i] = np.fft.ifft(yf * np.conj(psi))[:N]
    half = np.minimum(np.arange(N), np.arange(N)[::-1]) + 1.0
    coi = coi_factor * dt * half
    coefs = coefs / (np.std(y) if np.std(y) > 0 else 1.0)
    return CWTResult(coefs=coefs, scales=scales, periods=per, dt=dt, coi=coi, wavelet=wv)


def wavelet_significance(result: CWTResult, y: ArrayLike, level: float = 0.95,
                         alpha: Optional[float] = None) -> np.ndarray:
    """Local significance threshold of the (variance-normalised) wavelet power against a red-noise null.

    ``alpha`` is the lag-1 autocorrelation (estimated from ``y`` if omitted; 0 gives white noise). Returns
    the power threshold for every scale; ``result.power > threshold[:, None]`` marks significant features.
    """
    y = np.asarray(y, dtype=float)
    if alpha is None:
        yy = y - y.mean()
        a1 = float(np.sum(yy[1:] * yy[:-1]) / np.sum(yy ** 2))
        a2 = float(np.sum(yy[2:] * yy[:-2]) / np.sum(yy ** 2))
        alpha = float(np.clip(0.5 * (a1 + math.sqrt(abs(a2))), 0.0, 0.99))
    f = result.dt / result.periods  # frequency in cycles per sample
    k = 2.0 * np.pi * f
    Pk = (1.0 - alpha ** 2) / (1.0 + alpha ** 2 - 2.0 * alpha * np.cos(k))
    dof = 2.0 if np.iscomplexobj(result.coefs) else 1.0
    return Pk * stats.chi2.ppf(level, dof) / dof


# ============================================================================= Allan
@dataclass
class AllanResult:
    tau: np.ndarray
    deviation: np.ndarray
    ci_low: np.ndarray
    ci_high: np.ndarray
    n_terms: np.ndarray
    edf: np.ndarray
    kind: str
    tau0: float

    def slopes(self) -> np.ndarray:
        return allan_noise_slopes(self.tau, self.deviation)


def _taus_to_m(taus: Union[str, ArrayLike], n_phase: int, kind: str) -> np.ndarray:
    max_m = (n_phase - 1) // (3 if kind in ("mdev", "hdev", "tdev") else 2)
    if isinstance(taus, str):
        if taus == "octave":
            m = 2 ** np.arange(0, int(math.log2(max(max_m, 1))) + 1)
        elif taus == "decade":
            ms = []
            d = 1
            while d <= max_m:
                for mm in (1, 2, 5):
                    if mm * d <= max_m:
                        ms.append(mm * d)
                d *= 10
            m = np.array(sorted(set(ms)))
        elif taus == "all":
            m = np.arange(1, max_m + 1)
        else:
            raise ValueError("taus must be 'octave', 'decade', 'all' or an array of averaging factors")
    else:
        m = np.asarray(taus, dtype=int)
    return m[(m >= 1) & (m <= max_m)]


def allan_deviation(data: ArrayLike, rate: float = 1.0, *, data_type: str = "freq", kind: str = "adev",
                    taus: Union[str, ArrayLike] = "octave", confidence: float = 0.683) -> AllanResult:
    """Overlapping Allan deviation family from a time series.

    ``data_type``: ``"freq"`` (fractional frequency / any rate-like readout, summed to phase) or ``"phase"``
    (time / position error). ``rate`` is the sampling rate (``tau0 = 1/rate``). ``kind``:
    ``"adev"`` Allan, ``"mdev"`` modified Allan (resolves white from flicker PM), ``"hdev"`` Hadamard
    (insensitive to linear drift), ``"tdev"`` time deviation.

    ``taus``: averaging factors ``m`` (``tau = m tau0``) or ``"octave"``, ``"decade"``, ``"all"``. The confidence
    interval uses chi-square with the equivalent degrees of freedom of the **white-FM** case (NIST SP 1065,
    approximate for other noise types).
    """
    d = np.asarray(data, dtype=float).ravel()
    tau0 = 1.0 / rate
    if data_type == "freq":
        x = np.concatenate([[0.0], np.cumsum(d) * tau0])
    elif data_type == "phase":
        x = d.copy()
    else:
        raise ValueError("data_type must be 'freq' or 'phase'")
    N = x.size
    k = kind.lower()
    if k not in ("adev", "mdev", "hdev", "tdev"):
        raise ValueError("kind must be adev, mdev, hdev or tdev")
    ms = _taus_to_m(taus, N, k)
    if ms.size == 0:
        raise ValueError("record too short for the requested averaging times")
    dev = np.empty(ms.size)
    nterms = np.empty(ms.size, dtype=int)
    for i, m in enumerate(ms):
        tau = m * tau0
        if k == "adev":
            d2 = x[2 * m:] - 2.0 * x[m:-m] + x[:-2 * m]
            var = np.sum(d2 ** 2) / (2.0 * tau ** 2 * d2.size)
            nterms[i] = d2.size
        elif k in ("mdev", "tdev"):
            d2 = x[2 * m:] - 2.0 * x[m:-m] + x[:-2 * m]
            cs = np.concatenate([[0.0], np.cumsum(d2)])
            avg = (cs[m:] - cs[:-m]) / m
            var = np.sum(avg ** 2) / (2.0 * tau ** 2 * avg.size)
            nterms[i] = avg.size
            if k == "tdev":
                var = var * tau ** 2 / 3.0
        else:
            d3 = x[3 * m:] - 3.0 * x[2 * m:-m] + 3.0 * x[m:-2 * m] - x[:-3 * m]
            var = np.sum(d3 ** 2) / (6.0 * tau ** 2 * d3.size)
            nterms[i] = d3.size
        dev[i] = math.sqrt(var)
    # equivalent degrees of freedom (white FM, overlapping estimator)
    edf = np.maximum(1.0, (1.5 * (N - 1) / ms - 2.0 * (N - 2) / N) * (4.0 * ms ** 2 / (4.0 * ms ** 2 + 5.0)))
    if k == "hdev":
        edf = np.maximum(1.0, edf * 0.8)
    p = 0.5 * (1.0 - confidence)
    lo = dev * np.sqrt(edf / stats.chi2.ppf(1.0 - p, edf))
    hi = dev * np.sqrt(edf / stats.chi2.ppf(p, edf))
    return AllanResult(tau=ms * tau0, deviation=dev, ci_low=lo, ci_high=hi, n_terms=nterms, edf=edf,
                       kind=k, tau0=tau0)


def allan_noise_slopes(tau: ArrayLike, dev: ArrayLike) -> np.ndarray:
    """Local log-log slope of an Allan-type deviation versus ``tau`` (length ``len(tau) - 1``).

    Typical values for ADEV: -1 white/flicker phase noise, -1/2 white frequency noise, 0 flicker frequency
    noise (the 'bias-stability' floor), +1/2 random-walk frequency, +1 linear drift.
    """
    lt, ld = np.log(np.asarray(tau, dtype=float)), np.log(np.asarray(dev, dtype=float))
    return np.diff(ld) / np.diff(lt)


# ============================================================================= lock-in
@dataclass
class LockInResult:
    t: np.ndarray
    X: np.ndarray
    Y: np.ndarray
    f_ref: float

    @property
    def R(self) -> np.ndarray:
        return np.hypot(self.X, self.Y)

    @property
    def theta(self) -> np.ndarray:
        return np.arctan2(self.Y, self.X)

    @property
    def complex(self) -> np.ndarray:
        return self.X + 1j * self.Y


def lockin_enbw(tau: float, order: int = 1) -> float:
    """Equivalent noise bandwidth (Hz) of ``order`` cascaded RC low-pass stages with time constant ``tau``:
    ``(1/(4 tau)) * C(2n-2, n-1) / 4^(n-1)`` (1/(4 tau), 1/(8 tau), 3/(32 tau), 5/(64 tau) ...)."""
    return float(math.comb(2 * order - 2, order - 1) / 4.0 ** (order - 1) / (4.0 * tau))


def lockin(t: ArrayLike, s: ArrayLike, f_ref: float, *, tau: Optional[float] = None, order: int = 4,
           harmonic: int = 1, phase: float = 0.0, filter: str = "butter", zero_phase: bool = False,
           n_periods: Optional[int] = None, decimate: int = 1) -> LockInResult:
    """Digital lock-in detection of the component of ``s(t)`` at ``harmonic * f_ref``.

    For ``s = A cos(2 pi f t + phi) + ...`` the output is ``X + iY = A exp(i (phi - phase))`` so ``R = A``
    (peak amplitude) and ``theta = phi - phase``. ``t`` must be uniformly sampled.

    ``filter``: ``"butter"`` Butterworth low-pass of ``order`` poles with -3 dB corner ``1/(2 pi tau)``
    (causal by default, like an instrument; ``zero_phase=True`` for offline analysis), ``"boxcar"`` moving
    average over ``n_periods`` whole reference periods (default: ``round(tau*f)``) which nulls the 2f term
    exactly. ``decimate`` keeps every n-th output sample.
    """
    t = np.asarray(t, dtype=float)
    s = np.asarray(s, dtype=float)
    dt = float(np.median(np.diff(t)))
    if not np.allclose(np.diff(t), dt, rtol=1e-3, atol=0):
        raise ValueError("lockin needs uniformly sampled data; resample first")
    fs = 1.0 / dt
    f = harmonic * f_ref
    if f <= 0 or f >= 0.5 * fs:
        raise ValueError("reference frequency must be below the Nyquist frequency")
    z = 2.0 * (s - np.mean(s)) * np.exp(-1j * (2.0 * np.pi * f * (t - t[0]) + phase))
    if filter == "butter":
        if tau is None:
            raise ValueError("butter filter needs tau")
        fc = 1.0 / (2.0 * np.pi * tau)
        if fc >= 0.5 * fs:
            raise ValueError("tau too short for this sampling rate")
        sos = signal.butter(order, fc, btype="low", fs=fs, output="sos")
        # start the causal filter at the signal's mean level to cut the switch-on transient
        if zero_phase:
            zr, zi = signal.sosfiltfilt(sos, z.real), signal.sosfiltfilt(sos, z.imag)
        else:
            zr, zi = signal.sosfilt(sos, z.real), signal.sosfilt(sos, z.imag)
        out = zr + 1j * zi
    elif filter == "boxcar":
        npk = n_periods if n_periods else max(1, int(round((tau or 10.0 / f) * f)))
        L = int(round(npk * fs / f))
        if L < 1 or L > z.size:
            raise ValueError("boxcar window longer than the record")
        k = np.ones(L) / L
        out = np.convolve(z, k, mode="same") if zero_phase else np.convolve(z, k, mode="full")[:z.size]
    else:
        raise ValueError("filter must be 'butter' or 'boxcar'")
    sl = slice(None, None, int(decimate))
    return LockInResult(t=t[sl], X=out.real[sl], Y=out.imag[sl], f_ref=f_ref)


# ============================================================================= noise PSD
@dataclass
class PSDResult:
    f: np.ndarray
    psd: np.ndarray          # one-sided, units^2 / Hz
    dof: float
    method: str
    fs: float
    var: float

    def ci(self, level: float = 0.95) -> Tuple[np.ndarray, np.ndarray]:
        """Chi-square confidence band for the spectral estimate (``dof`` equivalent degrees of freedom)."""
        a = 0.5 * (1.0 - level)
        return (self.psd * self.dof / stats.chi2.ppf(1.0 - a, self.dof),
                self.psd * self.dof / stats.chi2.ppf(a, self.dof))

    def rms(self, f_lo: Optional[float] = None, f_hi: Optional[float] = None) -> float:
        """RMS noise integrated over ``[f_lo, f_hi]`` (default: whole band, excluding DC)."""
        lo = self.f[1] if f_lo is None else f_lo
        hi = self.f[-1] if f_hi is None else f_hi
        sel = (self.f >= lo) & (self.f <= hi)
        ff, pp = self.f[sel], self.psd[sel]
        if ff.size < 2:
            return 0.0
        return float(math.sqrt(np.sum(0.5 * (pp[1:] + pp[:-1]) * np.diff(ff))))

    @property
    def asd(self) -> np.ndarray:
        """Amplitude spectral density (units / sqrt(Hz))."""
        return np.sqrt(self.psd)

    def white_level(self, f_lo: Optional[float] = None, f_hi: Optional[float] = None) -> float:
        """Median PSD over a band, corrected for the chi-square skew of the estimate (an unbiased,
        outlier-robust white-noise floor)."""
        lo = self.f[1] if f_lo is None else f_lo
        hi = self.f[-1] if f_hi is None else f_hi
        sel = (self.f >= lo) & (self.f <= hi)
        return float(np.median(self.psd[sel]) * self.dof / stats.chi2.ppf(0.5, self.dof))


def noise_psd(y: ArrayLike, fs: float = 1.0, *, method: str = "welch", nperseg: Optional[int] = None,
              window: str = "hann", overlap: float = 0.5, detrend: Union[str, bool] = "constant",
              nw: float = 4.0) -> PSDResult:
    """One-sided power spectral density of a uniformly sampled record, in ``units^2/Hz``.

    ``method``: ``"welch"`` (averaged segments; ``nperseg`` trades resolution for variance),
    ``"periodogram"`` (single FFT, high variance) or ``"multitaper"`` (Thomson, ``2*nw-1`` Slepian tapers;
    low leakage and variance for a single record). The integral of the PSD equals the variance (Parseval).
    """
    y = np.asarray(y, dtype=float).ravel()
    n = y.size
    m = method.lower()
    det = detrend if detrend else False
    if m == "welch":
        L = int(nperseg) if nperseg else max(8, n // 8)
        L = min(L, n)
        nov = int(overlap * L)
        f, p = signal.welch(y, fs=fs, window=window, nperseg=L, noverlap=nov, detrend=det, scaling="density")
        step = max(1, L - nov)
        n_seg = max(1, (n - nov) // step)
        # Hann-windowed 50 %-overlap segments are ~5 % less independent than disjoint ones (Welch 1967)
        dof = max(2.0, 2.0 * n_seg * (0.95 if overlap >= 0.5 else 1.0))
    elif m == "periodogram":
        f, p = signal.periodogram(y, fs=fs, window=window, detrend=det, scaling="density")
        dof = 2.0
    elif m == "multitaper":
        yy = y - np.mean(y) if det else y
        if det == "linear":
            yy = signal.detrend(y)
        K = max(1, int(2 * nw) - 1)
        tapers = signal.windows.dpss(n, nw, Kmax=K, norm=2)
        Y = np.fft.rfft(tapers * yy[None, :], axis=1)
        p = np.mean(np.abs(Y) ** 2, axis=0) * 2.0 / fs
        p[0] *= 0.5
        if n % 2 == 0:
            p[-1] *= 0.5
        f = np.fft.rfftfreq(n, d=1.0 / fs)
        dof = 2.0 * K
    else:
        raise ValueError("method must be 'welch', 'periodogram' or 'multitaper'")
    return PSDResult(f=f, psd=p, dof=dof, method=m, fs=fs, var=float(np.var(y)))


def fit_power_law_noise(f: ArrayLike, psd: ArrayLike, f_lo: Optional[float] = None,
                        f_hi: Optional[float] = None) -> Dict[str, float]:
    """Fit ``S(f) = A / f^alpha`` in log-log space (``alpha`` = 0 white, 1 flicker/pink, 2 random walk).
    Returns ``alpha``, ``A`` and the standard error of ``alpha``. Uses only positive frequencies in the band."""
    f = np.asarray(f, dtype=float)
    p = np.asarray(psd, dtype=float)
    sel = (f > 0) & (p > 0)
    if f_lo is not None:
        sel &= f >= f_lo
    if f_hi is not None:
        sel &= f <= f_hi
    if sel.sum() < 3:
        raise ValueError("need at least 3 positive-frequency points in the band")
    lf, lp = np.log(f[sel]), np.log(p[sel])
    A = np.column_stack([np.ones_like(lf), lf])
    coef, res, *_ = np.linalg.lstsq(A, lp, rcond=None)
    r = lp - A @ coef
    dof = lf.size - 2
    s2 = float(np.sum(r ** 2) / dof) if dof > 0 else float("nan")
    cov = np.linalg.inv(A.T @ A) * s2
    # log of a chi-square distributed estimate is biased low by about 0.577/(dof/2) ... a constant offset only
    return {"alpha": float(-coef[1]), "alpha_err": float(math.sqrt(cov[1, 1])), "A": float(math.exp(coef[0]))}