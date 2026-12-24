"""Affine-invariant ensemble MCMC (Goodman & Weare 2010, the "stretch move") for posterior sampling.

The log-posterior is ``loglike + logprior``: the Gaussian likelihood of :class:`~physresearch.uq.Problem` (``-chi2/2`` for
known noise, ``-(n/2) log chi2`` when the noise level is marginalised) plus a :class:`~physresearch.uq.priors.PriorSet`
(default: uniform over finite bounds, otherwise flat). Walkers start in a small Gaussian ball around the best fit
scaled by the Fisher covariance.

Diagnostics are always computed and attached: split R-hat per parameter, integrated autocorrelation time, effective
sample size and acceptance fraction; a warning is raised when they say the chain is not trustworthy.
"""
from __future__ import annotations

import warnings
from typing import Any, Callable, Dict, Optional, Sequence

import numpy as np

from ._problem import Problem, as_problem
from .fisher import covariance_from_information
from .priors import PriorSet, as_priors
from .results import ParameterEstimate

__all__ = ["MCMCResult", "sample_posterior", "split_rhat", "autocorr_time"]


def split_rhat(chains: np.ndarray) -> np.ndarray:
    """Split R-hat. ``chains`` has shape ``(n_steps, n_chains, n_dim)``; each chain is cut in half."""
    n = chains.shape[0] // 2
    if n < 2:
        return np.full(chains.shape[2], np.nan)
    sp = np.concatenate([chains[:n], chains[n:2 * n]], axis=1)  # (n, 2m, d)
    m = sp.shape[1]
    within = sp.var(axis=0, ddof=1).mean(axis=0)
    between = n * sp.mean(axis=0).var(axis=0, ddof=1)
    var_plus = (n - 1) / n * within + between / n
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.sqrt(var_plus / within)


def _acf(x: np.ndarray) -> np.ndarray:
    n = x.size
    f = np.fft.rfft(x - x.mean(), n=2 * n)
    a = np.fft.irfft(f * np.conjugate(f))[:n]
    return a / a[0] if a[0] > 0 else np.zeros(n)


def autocorr_time(chains: np.ndarray, c: float = 5.0) -> np.ndarray:
    """Integrated autocorrelation time per parameter (Sokal window ``c``) from the walker-averaged ACF."""
    d = chains.shape[2]
    out = np.empty(d)
    for j in range(d):
        rho = np.mean([_acf(chains[:, w, j]) for w in range(chains.shape[1])], axis=0)
        taus = 2.0 * np.cumsum(rho) - 1.0
        win = np.arange(taus.size) < c * taus
        m = int(np.argmin(win)) if not win.all() else taus.size - 1
        out[j] = taus[m]
    return out


class MCMCResult(ParameterEstimate):
    """Posterior samples (``samples``, flattened after burn-in/thinning) plus the raw ``chain``
    ``(n_steps, n_walkers, n_dim)``, ``log_prob`` and the diagnostics in ``rhat``, ``tau``, ``ess``,
    ``acceptance``. ``values`` is the posterior mean, ``map`` the highest-posterior sample."""

    def __init__(self, names, chain, log_prob, burn, thin, acceptance, fixed=None, details=None):
        flat = chain[burn::thin].reshape(-1, chain.shape[2])
        lp = log_prob[burn::thin].ravel()
        super().__init__(names, flat.mean(axis=0), samples=flat, method="ensemble MCMC (stretch move)",
                         details=details, fixed=fixed)
        self.chain, self.log_prob_chain, self.burn, self.thin = chain, log_prob, burn, thin
        self.acceptance = float(acceptance)
        post = chain[burn:]
        self.rhat = split_rhat(post)
        self.tau = autocorr_time(post)
        self.ess = post.shape[0] * post.shape[1] / np.maximum(self.tau, 1.0)
        self.map = flat[int(np.argmax(lp))]

    def diagnostics(self) -> Dict[str, Any]:
        return {"rhat": dict(zip(self.names, self.rhat.tolist())), "tau": dict(zip(self.names, self.tau.tolist())),
                "ess": dict(zip(self.names, self.ess.tolist())), "acceptance": self.acceptance,
                "converged": self.converged()}

    def converged(self, rhat_max: float = 1.1, min_ess: float = 100.0) -> bool:
        n_steps = self.chain.shape[0] - self.burn
        return bool(np.all(self.rhat < rhat_max) and np.all(self.ess > min_ess) and np.all(n_steps > 20 * self.tau))

    def summary(self, level: float = 0.95) -> str:
        base = super().summary(level)
        lines = [base, f"  acceptance = {self.acceptance:.3f}"]
        for k, r, t, e in zip(self.names, self.rhat, self.tau, self.ess):
            lines.append(f"  {k}: R-hat={r:.3f}  tau={t:.1f}  ESS={e:.0f}")
        return "\n".join(lines)

    __str__ = summary


def sample_posterior(model: Any = None, x: Any = None, y: Any = None, sigma: Any = None, *, priors: Any = None,
                     n_steps: int = 2000, n_walkers: Optional[int] = None, burn: Optional[int] = None,
                     thin: int = 1, stretch: float = 2.0, rng: Any = None, init_scale: float = 1e-2,
                     progress: bool = False, **kw: Any) -> MCMCResult:
    """Sample the posterior of the free parameters.

    ``priors`` is anything :func:`physresearch.uq.priors.as_priors` accepts (dict by name, list, ``PriorSet``); the default
    is uniform on finite bounds and flat otherwise. ``n_walkers`` defaults to ``max(2*dim, 16)``; ``burn``
    defaults to a quarter of the steps. Other inputs are as for :func:`physresearch.uq.fisher_uncertainty`.
    """
    from physresearch._rng import resolve_rng
    g = resolve_rng(rng)
    prob = as_problem(model, x, y, sigma, **kw)
    q_hat, _ = prob.best()
    d = prob.n_params
    ps: PriorSet = as_priors(priors, prob.names, prob.lo, prob.hi)

    def logpost(q: np.ndarray) -> float:
        lp = ps.logpdf(q)
        if not np.isfinite(lp):
            return -np.inf
        ll = prob.loglike(q)
        return lp + ll if np.isfinite(ll) else -np.inf

    nw = int(n_walkers) if n_walkers else max(2 * d, 16)
    nw += nw % 2
    if nw < 2 * d:
        raise ValueError("need at least 2*dim walkers")
    J = prob.jacobian(q_hat)
    cov0, _ = covariance_from_information(J.T @ J)
    sd = np.sqrt(np.clip(np.diag(cov0), 0.0, None) * prob.noise_variance(prob.chi2(q_hat)))
    sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1e-3 * np.maximum(np.abs(q_hat), 1.0))
    # start at the best fit moved inside the prior support (a prior can exclude the unconstrained optimum)
    plo = np.array([pr.lo for pr in ps.priors])
    phi = np.array([pr.hi for pr in ps.priors])
    margin = 1e-3 * np.where(np.isfinite(phi - plo), phi - plo, 0.0)
    centre = np.minimum(np.maximum(q_hat, plo + margin), phi - margin)
    pos = np.empty((nw, d))
    for i in range(nw):
        for _try in range(400):
            cand = centre + init_scale * (1.0 + _try / 20.0) * sd * g.standard_normal(d)
            if np.isfinite(logpost(cand)):
                pos[i] = cand
                break
        else:
            raise RuntimeError("cannot place walkers where the posterior is finite; check priors and bounds")
    lp = np.array([logpost(p) for p in pos])
    chain = np.empty((n_steps, nw, d))
    lps = np.empty((n_steps, nw))
    accepted, half = 0, nw // 2
    halves = (np.arange(half), np.arange(half, nw))
    for t in range(n_steps):
        for a in (0, 1):
            S, C = halves[a], halves[1 - a]
            z = ((stretch - 1.0) * g.uniform(size=S.size) + 1.0) ** 2 / stretch
            partner = pos[g.choice(C, size=S.size)]
            prop = partner + z[:, None] * (pos[S] - partner)
            lq = np.array([logpost(p) for p in prop])
            with np.errstate(invalid="ignore"):
                logr = (d - 1) * np.log(z) + lq - lp[S]
            ok = np.log(g.uniform(size=S.size)) < np.where(np.isfinite(logr), logr, -np.inf)
            pos[S[ok]] = prop[ok]
            lp[S[ok]] = lq[ok]
            accepted += int(ok.sum())
        chain[t], lps[t] = pos, lp
    b = n_steps // 4 if burn is None else int(burn)
    res = MCMCResult(prob.names, chain, lps, b, max(int(thin), 1), accepted / (n_steps * nw), fixed=prob.fixed,
                     details={"n_walkers": nw, "n_steps": n_steps, "burn": b})
    if not res.converged():
        warnings.warn("MCMC diagnostics suggest the chain is not converged (R-hat >= 1.1, short chain relative "
                      "to the autocorrelation time, or ESS < 100): run longer", RuntimeWarning, stacklevel=2)
    return res