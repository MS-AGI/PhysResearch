"""Plots for uncertainty results (matplotlib is imported lazily)."""
from __future__ import annotations

from typing import Any, Optional

import numpy as np

from .profile import ProfileResult, delta_threshold

__all__ = ["plot_profiles", "plot_trace"]


def plot_profiles(res: ProfileResult, *, level: Optional[float] = None, ax: Any = None):
    """One panel per profiled parameter: the rise of chi2 with the confidence threshold marked."""
    import matplotlib.pyplot as plt
    lvl = res.level if level is None else level
    thr = delta_threshold(lvl, res.df, res.dof)
    names = list(res.profiles)
    if ax is None:
        fig, axes = plt.subplots(1, len(names), figsize=(3.6 * len(names), 3.0), squeeze=False)
        axes = axes[0]
    else:
        fig, axes = ax.figure, np.atleast_1d(ax)
    for a, k in zip(axes, names):
        pr = res.profiles[k]
        a.plot(pr["grid"], pr["delta"], "-o", ms=3)
        a.axhline(thr, color="r", ls="--", lw=1)
        a.axvline(res.params[k], color="k", lw=0.8)
        a.set_xlabel(k)
        a.set_ylabel(r"$\Delta\chi^2$")
    fig.tight_layout()
    return fig, axes


def plot_trace(res: Any, *, max_walkers: int = 8):
    """Trace plot of an :class:`~physresearch.uq.mcmc.MCMCResult` (all parameters, a few walkers)."""
    import matplotlib.pyplot as plt
    d = res.chain.shape[2]
    fig, axes = plt.subplots(d, 1, figsize=(7, 1.8 * d), sharex=True, squeeze=False)
    for j in range(d):
        axes[j, 0].plot(res.chain[:, :max_walkers, j], lw=0.5, alpha=0.7)
        axes[j, 0].axvline(res.burn, color="k", ls=":")
        axes[j, 0].set_ylabel(res.names[j])
    axes[-1, 0].set_xlabel("step")
    fig.tight_layout()
    return fig, axes