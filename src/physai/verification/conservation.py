"""Conservation-law and Noether-current diagnostics.

A solution of a conservative system should keep its invariants constant in
time. These tools measure how well a computed solution does that, for field
solutions on a grid (:func:`check_conservation`, :func:`check_continuity`) and
for particle or mechanical trajectories (:func:`check_conservation_trajectory`).

A *quantity* for a field solution is a callable ``q(solution) -> 1-D array``
over the time axis. :func:`integral_over_space` turns any local density into
one, and the ready-made builders (:func:`total`, :func:`norm_squared`,
:func:`wave_energy`, :func:`schrodinger_energy`, ...) cover the common cases.
"""
from __future__ import annotations

from dataclasses import dataclass, field as dc_field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Union

import numpy as np

from ._grid import GriddedSolution

__all__ = [
    "ConservationResult", "ConservationReport",
    "integral_over_space", "total", "norm_squared", "first_moment",
    "wave_energy", "wave_momentum", "schrodinger_energy",
    "check_conservation", "check_conservation_trajectory",
    "check_continuity", "ContinuityResult",
    "wave_energy_current", "schrodinger_charge_current",
    "angular_momentum", "runge_lenz",
]

Quantity = Callable[[GriddedSolution], np.ndarray]


# --------------------------------------------------------------------- results
@dataclass
class ConservationResult:
    """Drift of one invariant over time."""

    name: str
    times: np.ndarray
    values: np.ndarray
    reference: float
    max_abs_drift: float
    max_rel_drift: float
    tolerance: float
    relative: bool
    passed: bool

    def summary(self) -> str:
        measure = self.max_rel_drift if self.relative else self.max_abs_drift
        kind = "relative" if self.relative else "absolute"
        flag = "PASS" if self.passed else "FAIL"
        return (f"{flag}  {self.name:<24s} initial={self.reference:+.6e}  "
                f"max {kind} drift={measure:.3e}  (tol {self.tolerance:.1e})")


@dataclass
class ConservationReport:
    """Collection of :class:`ConservationResult`, keyed by quantity name."""

    results: Dict[str, ConservationResult] = dc_field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return all(r.passed for r in self.results.values())

    def __getitem__(self, name: str) -> ConservationResult:
        return self.results[name]

    def __iter__(self):
        return iter(self.results.values())

    def summary(self) -> str:
        lines = [r.summary() for r in self.results.values()]
        lines.append("overall: " + ("PASS" if self.passed else "FAIL"))
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()


def _assess(name: str, t: np.ndarray, q: np.ndarray, tol: float, relative: bool,
            scale: Optional[float]) -> ConservationResult:
    q = np.asarray(q)
    if np.iscomplexobj(q):
        q = q.real if np.allclose(q.imag, 0.0, atol=1e-12 * max(1.0, np.abs(q).max())) else np.abs(q)
    q = q.astype(float)
    ref = float(q[0])
    drift = np.abs(q - ref)
    denom = scale if scale is not None else max(abs(ref), float(np.max(np.abs(q))) * 1e-12, 1e-300)
    rel = drift / denom
    max_abs, max_rel = float(drift.max()), float(rel.max())
    measure = max_rel if relative else max_abs
    return ConservationResult(name, np.asarray(t, float), q, ref, max_abs, max_rel, tol, relative,
                              bool(np.isfinite(measure) and measure <= tol))


# ------------------------------------------------------------ field quantities
def integral_over_space(density: Callable[[GriddedSolution], np.ndarray],
                        time_axis: str = "t") -> Quantity:
    """Quantity ``Q(t) = integral of density over every axis except time``.

    ``density(solution)`` returns an array of the full grid shape (use
    ``solution.derivative`` for derivatives).
    """
    def q(sol: GriddedSolution) -> np.ndarray:
        space = [a for a in sol.axes if a != time_axis]
        if not space:
            return np.asarray(density(sol), float)
        return sol.integrate(density(sol), space)
    return q


def total(field: str, time_axis: str = "t") -> Quantity:
    """Total amount of a conserved density, e.g. mass or charge."""
    return integral_over_space(lambda s: s[field], time_axis)


def norm_squared(*fields: str, time_axis: str = "t") -> Quantity:
    """Integral of the sum of squares: the L2 norm squared (probability for a
    wave function stored as real and imaginary parts, ``norm_squared("u", "v")``)."""
    if not fields:
        raise ValueError("give at least one field name")
    return integral_over_space(lambda s: sum(np.abs(s[f]) ** 2 for f in fields), time_axis)


def first_moment(field: str, axis: str, time_axis: str = "t") -> Quantity:
    """Integral of ``axis * field``: centre-of-mass type moment."""
    return integral_over_space(lambda s: s.coordinate(axis) * s[field], time_axis)


def _space_axes(sol: GriddedSolution, time_axis: str) -> List[str]:
    return [a for a in sol.axes if a != time_axis]


def wave_energy(field: str, c: float = 1.0, time_axis: str = "t") -> Quantity:
    """Energy of the wave equation ``u_tt = c^2 laplacian(u)``:
    integral of ``(u_t^2 + c^2 |grad u|^2) / 2``."""
    def dens(s: GriddedSolution) -> np.ndarray:
        ut = s.derivative(field, time_axis)
        grad2 = sum(s.derivative(field, a) ** 2 for a in _space_axes(s, time_axis))
        return 0.5 * (ut ** 2 + c ** 2 * grad2)
    return integral_over_space(dens, time_axis)


def wave_momentum(field: str, axis: str, time_axis: str = "t") -> Quantity:
    """Field momentum along ``axis`` for the wave equation: integral of ``-u_t u_axis``."""
    return integral_over_space(
        lambda s: -s.derivative(field, time_axis) * s.derivative(field, axis), time_axis)


def schrodinger_energy(re: str, im: str, potential: Optional[Callable[[GriddedSolution], np.ndarray]] = None,
                       hbar: float = 1.0, mass: float = 1.0, time_axis: str = "t") -> Quantity:
    """Energy expectation of ``i hbar psi_t = -hbar^2/(2m) laplacian psi + V psi``
    for psi = re + i im. ``potential(solution)`` gives V on the grid (default 0)."""
    def dens(s: GriddedSolution) -> np.ndarray:
        kin = sum(s.derivative(re, a) ** 2 + s.derivative(im, a) ** 2 for a in _space_axes(s, time_axis))
        out = hbar ** 2 / (2.0 * mass) * kin
        if potential is not None:
            out = out + potential(s) * (s[re] ** 2 + s[im] ** 2)
        return out
    return integral_over_space(dens, time_axis)


# ---------------------------------------------------------------- main checks
def check_conservation(
    solution: GriddedSolution,
    quantities: Mapping[str, Quantity],
    *,
    time_axis: str = "t",
    tol: Union[float, Mapping[str, float]] = 1e-3,
    relative: bool = True,
    scale: Optional[Mapping[str, float]] = None,
) -> ConservationReport:
    """Measure the drift of each invariant over the time axis.

    ``tol`` is a float or a per-quantity mapping. With ``relative=True`` the
    drift is divided by the initial value (or by ``scale[name]`` when the
    initial value is zero or not representative, e.g. a momentum that starts
    at zero).
    """
    if time_axis not in solution.axes:
        raise KeyError(f"time axis '{time_axis}' not in {list(solution.axes)}")
    t = solution.axes[time_axis]
    report = ConservationReport()
    for name, q in quantities.items():
        series = np.asarray(q(solution))
        if series.shape != t.shape:
            raise ValueError(f"quantity '{name}' returned shape {series.shape}, expected {t.shape}")
        tl = tol[name] if isinstance(tol, Mapping) else float(tol)
        sc = None if scale is None else scale.get(name)
        report.results[name] = _assess(name, t, series, tl, relative, sc)
    return report


def check_conservation_trajectory(
    times: Sequence[float],
    state: np.ndarray,
    invariants: Mapping[str, Callable[[np.ndarray], np.ndarray]],
    *,
    tol: Union[float, Mapping[str, float]] = 1e-6,
    relative: bool = True,
    scale: Optional[Mapping[str, float]] = None,
) -> ConservationReport:
    """Invariants along a trajectory.

    ``state`` has shape (n_times, n_state). Each invariant is a callable taking
    that whole array and returning one value per time, e.g.
    ``lambda s: 0.5 * (s[:, 1]**2 + s[:, 0]**2)`` for a unit oscillator with
    state ``[q, p]``.
    """
    state = np.asarray(state, float)
    t = np.asarray(times, float)
    if state.ndim != 2 or state.shape[0] != len(t):
        raise ValueError("state must have shape (n_times, n_state)")
    report = ConservationReport()
    for name, f in invariants.items():
        series = np.asarray(f(state), float)
        if series.shape != t.shape:
            raise ValueError(f"invariant '{name}' returned shape {series.shape}, expected {t.shape}")
        tl = tol[name] if isinstance(tol, Mapping) else float(tol)
        sc = None if scale is None else scale.get(name)
        report.results[name] = _assess(name, t, series, tl, relative, sc)
    return report


def angular_momentum(position: slice, momentum: slice, mass: float = 1.0,
                     use_velocity: bool = False) -> Callable[[np.ndarray], np.ndarray]:
    """Angular-momentum magnitude (3-D) or z component (2-D) from a state array.

    ``position`` and ``momentum`` are column slices of the state. With
    ``use_velocity=True`` the momentum columns are velocities and are scaled by
    ``mass``.
    """
    def f(s: np.ndarray) -> np.ndarray:
        r = s[:, position]
        p = s[:, momentum] * (mass if use_velocity else 1.0)
        if r.shape[1] == 2:
            return r[:, 0] * p[:, 1] - r[:, 1] * p[:, 0]
        if r.shape[1] == 3:
            return np.linalg.norm(np.cross(r, p), axis=1)
        raise ValueError("position must have 2 or 3 columns")
    return f


def runge_lenz(position: slice, momentum: slice, k: float = 1.0, mass: float = 1.0
               ) -> Callable[[np.ndarray], np.ndarray]:
    """Magnitude of the Laplace-Runge-Lenz vector ``p x L - m k r/|r|`` for the
    Kepler problem (3-D state). Conserved only for a 1/r potential, so it is a
    sensitive test of both the integrator and the force law."""
    def f(s: np.ndarray) -> np.ndarray:
        r = s[:, position]
        p = s[:, momentum]
        L = np.cross(r, p)
        A = np.cross(p, L) - mass * k * r / np.linalg.norm(r, axis=1, keepdims=True)
        return np.linalg.norm(A, axis=1)
    return f


# ------------------------------------------------------- Noether / continuity
@dataclass
class ContinuityResult:
    """Local conservation ``d(rho)/dt + div(J) = 0`` checked pointwise."""

    residual: np.ndarray
    relative_l2: float
    max_abs: float
    tolerance: float
    passed: bool

    def summary(self) -> str:
        flag = "PASS" if self.passed else "FAIL"
        return (f"{flag}  continuity  relative L2 residual={self.relative_l2:.3e}  "
                f"max |residual|={self.max_abs:.3e}  (tol {self.tolerance:.1e})")

    def __str__(self) -> str:
        return self.summary()


def check_continuity(
    solution: GriddedSolution,
    density: np.ndarray,
    current: Sequence[np.ndarray],
    *,
    space_axes: Optional[Sequence[str]] = None,
    time_axis: str = "t",
    tol: float = 1e-2,
    trim: int = 2,
) -> ContinuityResult:
    """Check ``d(rho)/dt + sum_i d(J_i)/dx_i = 0`` on the grid.

    This is the local (differential) form of a Noether conservation law, and is
    stricter than a global invariant: a solution can conserve a total while
    still moving charge incorrectly. ``current`` lists one array per entry of
    ``space_axes`` (default: all axes except time, in order). The outermost
    ``trim`` grid points on non-periodic axes are dropped from the norm, where
    one-sided differences are least accurate.
    """
    axes = list(space_axes) if space_axes is not None else _space_axes(solution, time_axis)
    if len(current) != len(axes):
        raise ValueError(f"need {len(axes)} current components, got {len(current)}")
    rho = np.asarray(density)
    div = sum(solution.derivative(np.asarray(J), a) for J, a in zip(current, axes))
    res = solution.derivative(rho, time_axis) + div
    sl = [slice(None)] * res.ndim
    for name in solution.axes:
        if name not in solution.periodic and trim > 0:
            sl[solution.axis_index(name)] = slice(trim, -trim)
    core = res[tuple(sl)]
    if core.size == 0:
        raise ValueError(
            f"trim={trim} removes every grid point (grid shape {tuple(res.shape)}); "
            "use a smaller trim or a finer grid on the non-periodic axes")
    ref = solution.derivative(rho, time_axis)[tuple(sl)]
    t_span = float(solution.axes[time_axis][-1] - solution.axes[time_axis][0])
    # Floor so that a static state (every term zero up to round-off) is not
    # judged against a vanishing denominator.
    floor = 1e-6 * float(np.sqrt(np.mean(np.abs(rho[tuple(sl)]) ** 2))) / max(t_span, 1e-300)
    scale = max(float(np.sqrt(np.mean(np.abs(ref) ** 2))),
                float(np.sqrt(np.mean(np.abs(div[tuple(sl)]) ** 2))), floor, 1e-300)
    rel = float(np.sqrt(np.mean(np.abs(core) ** 2)) / scale)
    return ContinuityResult(res, rel, float(np.abs(core).max()), tol, bool(rel <= tol))


def wave_energy_current(solution: GriddedSolution, field: str, c: float = 1.0,
                        time_axis: str = "t"):
    """Energy density and flux of the wave equation (Noether current of time
    translation): ``rho = (u_t^2 + c^2 |grad u|^2)/2``, ``J_i = -c^2 u_t u_i``.
    Returns ``(rho, [J_i for each space axis])`` ready for :func:`check_continuity`."""
    ut = solution.derivative(field, time_axis)
    axes = _space_axes(solution, time_axis)
    grads = [solution.derivative(field, a) for a in axes]
    rho = 0.5 * (ut ** 2 + c ** 2 * sum(g ** 2 for g in grads))
    return rho, [-(c ** 2) * ut * g for g in grads]


def schrodinger_charge_current(solution: GriddedSolution, re: str, im: str,
                               hbar: float = 1.0, mass: float = 1.0, time_axis: str = "t"):
    """Probability density and current of the Schrodinger equation (Noether
    current of the global phase symmetry): ``rho = |psi|^2``,
    ``J = (hbar/m) Im(psi* grad psi)``."""
    u, v = solution[re], solution[im]
    axes = _space_axes(solution, time_axis)
    rho = u ** 2 + v ** 2
    J = [hbar / mass * (u * solution.derivative(im, a) - v * solution.derivative(re, a)) for a in axes]
    return rho, J