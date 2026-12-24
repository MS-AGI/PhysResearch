
"""Experimental data pipeline: read instrument files, clean and calibrate data, analyse signals, fit with
uncertainties and decide where to measure next.

::

    from physresearch import experiment as ex

    ds   = ex.read_csv("run42.csv")                       # or read_hdf5 / read_fits / read_oscilloscope ...
    y, _ = ex.baseline_correct(ds.y, ds.x, "als")         # preprocessing
    fit  = ex.fit_peaks(ds.x, y, profile="voigt", yerr=ds.yerr)
    print(fit.summary())                                  # values, errors, chi2, AIC/BIC
    ex.next_measurement(model, fit.values, candidates)    # where to measure next

Modules: :mod:`~physresearch.experiment.io` (readers), :mod:`~physresearch.experiment.preprocess` (baseline, calibration,
outliers, bad pixels, resampling, deconvolution), :mod:`~physresearch.experiment.signals` (Lomb-Scargle, wavelets,
Allan variance, lock-in, noise PSD), :mod:`~physresearch.experiment.lineshapes` (profiles, peak finding and fitting),
:mod:`~physresearch.experiment.fitting` (weighted / orthogonal-distance fits, model comparison) and
:mod:`~physresearch.experiment.design` (Fisher-information experiment design). NumPy and SciPy only; HDF5, NetCDF4 and
ROOT readers use optional ``h5py`` / ``netCDF4`` / ``uproot``.
"""
from . import design, fitting, io, lineshapes, preprocess, signals
from .io import (Dataset, ImageStack, read, read_csv, write_csv, read_hdf5, list_hdf5, read_netcdf, read_fits,
                 read_root, read_oscilloscope, read_spectrometer, read_image_stack)
from .preprocess import (baseline_correct, Calibration, calibrate, correct_frames, detect_outliers, remove_outliers,
                         find_bad_pixels, fix_bad_pixels, clean_cosmic_rays, resample, rebin, decimate,
                         uniform_grid, gaussian_kernel, lorentzian_kernel, voigt_kernel, deconvolve, lsf_from_edge)
from .signals import (LombScargleResult, lomb_scargle, ls_false_alarm_probability, sinusoid_fit, CWTResult, cwt,
                      wavelet_significance, AllanResult, allan_deviation, allan_noise_slopes, LockInResult, lockin,
                      lockin_enbw, PSDResult, noise_psd, fit_power_law_noise)
from .lineshapes import (gaussian, lorentzian, voigt, pseudo_voigt, pearson_vii, skew_gaussian, fano, voigt_fwhm,
                         PROFILES, Peak, find_peaks_snr, fit_peaks, estimate_noise)
from .fitting import (FitResult, curve_fit, odr_fit, york_fit, linear_fit, poly_fit, ModelComparison, compare_models,
                      akaike_weights, f_test, likelihood_ratio_test, residual_diagnostics)
from .design import (jacobian, fisher_information, parameter_covariance, criterion_value, DesignResult,
                     next_measurement, design_points, discriminating_point, points_needed)

__all__ = (
    ["design", "fitting", "io", "lineshapes", "preprocess", "signals"]
    + ["Dataset", "ImageStack", "read", "read_csv", "write_csv", "read_hdf5", "list_hdf5", "read_netcdf", "read_fits",
       "read_root", "read_oscilloscope", "read_spectrometer", "read_image_stack"]
    + ["baseline_correct", "Calibration", "calibrate", "correct_frames", "detect_outliers", "remove_outliers",
       "find_bad_pixels", "fix_bad_pixels", "clean_cosmic_rays", "resample", "rebin", "decimate", "uniform_grid",
       "gaussian_kernel", "lorentzian_kernel", "voigt_kernel", "deconvolve", "lsf_from_edge"]
    + ["LombScargleResult", "lomb_scargle", "ls_false_alarm_probability", "sinusoid_fit", "CWTResult", "cwt",
       "wavelet_significance", "AllanResult", "allan_deviation", "allan_noise_slopes", "LockInResult", "lockin",
       "lockin_enbw", "PSDResult", "noise_psd", "fit_power_law_noise"]
    + ["gaussian", "lorentzian", "voigt", "pseudo_voigt", "pearson_vii", "skew_gaussian", "fano", "voigt_fwhm",
       "PROFILES", "Peak", "find_peaks_snr", "fit_peaks", "estimate_noise"]
    + ["FitResult", "curve_fit", "odr_fit", "york_fit", "linear_fit", "poly_fit", "ModelComparison", "compare_models",
       "akaike_weights", "f_test", "likelihood_ratio_test", "residual_diagnostics"]
    + ["jacobian", "fisher_information", "parameter_covariance", "criterion_value", "DesignResult",
       "next_measurement", "design_points", "discriminating_point", "points_needed"]
)