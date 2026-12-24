"""
physresearch/core/auto_optimizer.py

Automated configuration and heuristic brain for PhysResearch training.

AutoOptimizer analyses the PDE problem geometry, model architecture,
and backend capabilities to emit a fully-specified RuntimeConfig that
the Trainer can consume directly.

Heuristic pipeline
------------------
1.  ``ProblemSpec``  – user declares PDE name, domain, loss weights, etc.
2.  ``AutoOptimizer.analyse()``   – runs heuristic rules
3.  ``RuntimeConfig``             – emitted configuration (frozen dataclass)
4.  ``Trainer``                   – consumes RuntimeConfig

Heuristics implemented
----------------------
* Learning-rate selection  (problem stiffness proxy via κ estimate)
* Optimizer choice         (L-BFGS for smooth, Adam for high-dim / chaotic)
* Collocation density      (dimension-aware, PDE-order-aware)
* Loss weighting           (residual-to-BC ratio from literature priors)
* Adaptive loss balancing  (gradient-norm self-adaptive weights, Wang et al.)
* Adaptive curriculum      (RAR – Residual-Adaptive Refinement schedule)
* Warm-up schedule         (cosine vs linear based on batch size)
* FNO vs PINN selection    (spectral content heuristic from domain size)
* Precision recommendation (float64 for stiff, float32 otherwise)
* Architecture sizing      (hidden width / depth from PDE complexity)

Hardware awareness (opt-in: ``AutoOptimizer(backend, hardware=...)``)
---------------------------------------------------------------------
* Memory-fit sizing        (collocation points / FNO batch / width / depth are
                            reduced until the estimated training footprint fits
                            the device's free memory)
* Precision                (float64 recommendation is downgraded where the device
                            has no fp64; TF32 enabled only where it is safe)
* CPU threads              (container/cgroup-aware effective core count)
* Device advice            (notes when a faster device is present but unused)
"""
from __future__ import annotations

import math
import threading
import warnings
from dataclasses import dataclass, field, asdict, replace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from typing import TYPE_CHECKING

from physresearch.backends.base import AbstractBackend
from physresearch.geometry import Geometry
from physresearch.hardware import DeviceInfo, HardwareProfile, detect_hardware
from physresearch.utils import (
    ADAPTIVE_STRATEGIES, GRADIENT_COMBINATIONS, GRID_LOSSES, adaptive_collocation,
)

if TYPE_CHECKING:  # only for type annotations; the backends are optional at runtime
    import jax
    import tensorflow as tf
    import torch

# ---------------------------------------------------------------------------
# PDE metadata registry
# ---------------------------------------------------------------------------
Tensor = Union["torch.Tensor", "tf.Tensor", "jax.Array"]

@dataclass(frozen=True)
class PDEMeta:
    """Static metadata about a PDE class, used by heuristics."""
    name:           str
    order:          int     # highest derivative order
    nonlinear:      bool    # is the PDE nonlinear?
    n_components:   int     # number of coupled output fields
    stiff:          bool    # known to be stiff (small ε, large wave numbers)
    spectral_bias:  str     # "low" | "mixed" | "high"  – expected frequency content
    recommended_arch: str   # "pinn" | "fno" | "spectral_element" | "both"

_PDE_META: Dict[str, PDEMeta] = {
    # Data-driven canonical Hamiltonian ODE identification. This metadata is
    # for explicit ``model_arch='hnn'`` sizing only; it does not register a
    # PDE residual or make HNN an automatic choice for ordinary PDE tasks.
    "hamiltonian":          PDEMeta("hamiltonian",     1, True,  1, False, "mixed", "pinn"),
    # Supervised Euler-Lagrange acceleration learning from (q, q_dot) states.
    "lagrangian":           PDEMeta("lagrangian",      2, True,  1, False, "mixed", "pinn"),
    # =========================================================================
    # ORIGINAL METADATA ENTRIES
    # =========================================================================
    "poisson":              PDEMeta("poisson",        2, False, 1, False, "low",   "pinn"),
    "laplace":              PDEMeta("laplace",        2, False, 1, False, "low",   "pinn"),
    "heat":                 PDEMeta("heat",           2, False, 1, True,  "low",   "pinn"),
    "diffusion":            PDEMeta("diffusion",      2, False, 1, True,  "low",   "pinn"),
    "wave":                 PDEMeta("wave",           2, False, 1, False, "mixed", "fno"),
    "burgers":              PDEMeta("burgers",        2, True,  1, True,  "high",  "fno"),
    "navier_stokes":        PDEMeta("navier_stokes",  2, True,  3, True,  "high",  "fno"),
    "advection":            PDEMeta("advection",      1, False, 1, False, "high",  "fno"),
    "helmholtz":            PDEMeta("helmholtz",      2, False, 1, False, "mixed", "both"),
    "allen_cahn":           PDEMeta("allen_cahn",     2, True,  1, True,  "mixed", "pinn"),
    "cahn_hilliard":        PDEMeta("cahn_hilliard",  4, True,  2, True,  "mixed", "pinn"),
    "schrodinger":          PDEMeta("schrodinger",    2, False, 2, True,  "mixed", "fno"),
    "klein_gordon":         PDEMeta("klein_gordon",   2, False, 1, False, "mixed", "fno"),
    "reaction_diffusion":   PDEMeta("reaction_diffusion", 2, True, 1, True, "mixed", "pinn"),
    "eikonal":              PDEMeta("eikonal",        1, False, 1, False, "low",   "pinn"),
    "darcy":                PDEMeta("darcy",          2, False, 1, False, "low",   "fno"),
    "euler":                PDEMeta("euler",          1, True,  3, True,  "high",  "fno"),
    "maxwell": PDEMeta("maxwell", 1, False, 6, False, "mixed", "pinn"),
    "maxwell_te": PDEMeta("maxwell_te", 1, False, 3, False, "mixed", "pinn"),
    "maxwell_tm": PDEMeta("maxwell_tm", 1, False, 3, False, "mixed", "pinn"),
    "maxwell_1d": PDEMeta("maxwell_1d", 1, False, 2, False, "mixed", "pinn"),
    "maxwell_electrostatic": PDEMeta("maxwell_electrostatic", 1, False, 3, False, "mixed", "pinn"),
    "maxwell_magnetostatic": PDEMeta("maxwell_magnetostatic", 1, False, 3, False, "mixed", "pinn"),
    "biharmonic":           PDEMeta("biharmonic",     4, False, 1, True,  "low",   "pinn"),
    "stokes":               PDEMeta("stokes",         2, False, 3, False, "low",   "pinn"),
    "nls":                  PDEMeta("nls",            2, True,  2, True,  "mixed", "fno"),
    "kdv":                  PDEMeta("kdv",            3, True,  1, True,  "high",  "fno"),
    "fokker_planck":        PDEMeta("fokker_planck",  2, True,  1, False, "mixed", "pinn"),

    # =========================================================================
    # NEW SUITE: ADVANCED RESEARCH & INDUSTRIAL SYSTEMS METADATA
    # =========================================================================
    "nlse_2d":              PDEMeta("nlse_2d",              2, True,  2, True,  "mixed", "both"),
    "sine_gordon_2d":       PDEMeta("sine_gordon_2d",       2, True,  1, True,  "mixed", "fno"),
    "fisher_kpp":           PDEMeta("fisher_kpp",           2, True,  1, True,  "low",   "pinn"),
    "fitzhugh_nagumo":      PDEMeta("fitzhugh_nagumo",      2, True,  2, True,  "mixed", "pinn"),
    "kuramoto_sivashinsky": PDEMeta("kuramoto_sivashinsky", 4, True,  1, True,  "high",  "both"),
    "kadomtsev_petviashvili": PDEMeta("kadomtsev_petviashvili", 4, True, 1, True,  "high",  "fno"),
    "porous_medium":        PDEMeta("porous_medium",        2, True,  1, True,  "mixed", "pinn"),
    "biharmonic_steady":    PDEMeta("biharmonic_steady",    4, False, 1, False, "low",   "pinn"),
    "boussinesq_wave":      PDEMeta("boussinesq_wave",      4, True,  1, True,  "high",  "fno"),
    "euler_tricomi":        PDEMeta("euler_tricomi",        2, False, 1, False, "high",  "pinn"),
    "drift_diffusion_poisson": PDEMeta("drift_diffusion_poisson", 2, True, 2, True, "high", "pinn"),
    "shallow_water_2d":     PDEMeta("shallow_water_2d",     1, True,  3, True,  "high",  "fno"),
    "heston_volatility":    PDEMeta("heston_volatility",    2, True,  1, True,  "mixed", "both"),
    "phase_field_crystal":  PDEMeta("phase_field_crystal",  4, True,  1, True,  "high",  "pinn"),
    "brinkman_darcy":       PDEMeta("brinkman_darcy",       2, False, 3, False, "low",   "pinn"),
    "perona_malik":         PDEMeta("perona_malik",         2, True,  1, True,  "mixed", "fno"),
    "burgers_2d":           PDEMeta("burgers_2d",           2, True,  2, True,  "high",  "fno"),
    "boussinesq_convection": PDEMeta("boussinesq_convection", 2, True, 4, True, "high",  "both"),
    "dendritic_solidification": PDEMeta("dendritic_solidification", 2, True, 2, True, "mixed", "pinn"),
    "relativistic_fluid":   PDEMeta("relativistic_fluid",   1, True,  2, True,  "high",  "fno"),

    # =========================================================================
    # PATCH: 11 PDE_REGISTRY entries that had no PDEMeta and were silently
    # falling back to AutoOptimizer.analyse()'s generic defaults (order=2,
    # nonlinear=False, n_components=1, ...) — wrong for e.g. the 2-component
    # systems below, which would have broken output-slicing downstream.
    # Values below are read directly off each residual class's own
    # docstring/__call__ (order = highest derivative order in the strong
    # form; n_components = number of output fields model_fn must return);
    # stiff/spectral_bias/recommended_arch are set to match the closest
    # sibling PDE already present in this table.
    # =========================================================================
    "klein_gordon_nonlinear_2d": PDEMeta("klein_gordon_nonlinear_2d", 2, True, 1, True, "mixed", "fno"),
    "cahn_hilliard_2d":       PDEMeta("cahn_hilliard_2d",       4, True,  2, True,  "mixed", "pinn"),
    "fokker_planck_2d":       PDEMeta("fokker_planck_2d",       2, False, 1, False, "mixed", "pinn"),
    "swift_hohenberg":        PDEMeta("swift_hohenberg",        4, True,  1, True,  "high",  "both"),
    "black_scholes_2d":       PDEMeta("black_scholes_2d",       2, False, 1, False, "low",   "pinn"),
    "regularised_long_wave":  PDEMeta("regularised_long_wave",  3, True,  1, True,  "high",  "fno"),
    "gierer_meinhardt":       PDEMeta("gierer_meinhardt",       2, True,  2, True,  "mixed", "pinn"),
    "gray_scott":             PDEMeta("gray_scott",             2, True,  2, True,  "mixed", "pinn"),
    "viscous_wave":           PDEMeta("viscous_wave",           3, False, 1, True,  "mixed", "fno"),
    "radhakrishnan_kundu_lakshmanan": PDEMeta("radhakrishnan_kundu_lakshmanan", 3, True, 2, True, "high", "fno"),
    "complex_ginzburg_landau_2d": PDEMeta("complex_ginzburg_landau_2d", 2, True, 2, True, "mixed", "both"),

    # =========================================================================
    # Einstein Field Equations (see core/pde_residual.py::EinsteinFieldResidual)
    # order=2: Riemann/Ricci are built from second derivatives of g_munu.
    # n_components=10: independent components of the symmetric metric
    # g_munu that model_fn must output (and the residual returns).
    # nonlinear=True: Einstein tensor is quadratic-and-worse in Gamma, which
    # is itself built from g^-1 (already nonlinear) and dg.
    # stiff=True / spectral_bias="high": nested double-backward over a
    # 10 -> 64 -> 10 component pipeline is by far the most ill-conditioned,
    # highest-order-effective residual in this table; treat it like the
    # other 4th-order / tensor-coupled entries above, not like a scalar PDE.
    # recommended_arch="pinn": curvature fields over irregular/physically
    # meaningful domains (not periodic grids), same reasoning as stokes/
    # biharmonic/brinkman_darcy above — FNO's grid-spectral assumption
    # doesn't fit this any better than it fits those.
    # =========================================================================
    "einstein_field":        PDEMeta("einstein_field",        2, True, 10, True, "high", "pinn"),
    "efe":                   PDEMeta("efe",                   2, True, 10, True, "high", "pinn"),

    # =========================================================================
    # Sprint 2: Phonons, Dirac, Quantum Gases (Bose-Einstein / Fermi-Dirac),
    # Quantum Relativistic Fluid. See core/pde_residual.py for each class.
    # =========================================================================
    # Phonon: 4th-order dispersive correction on top of the base wave eq.,
    # same order as the other lattice/dispersive entries above (kdv,
    # boussinesq_wave); single scalar field, non-stiff at normal wavenumbers.
    "phonon":                PDEMeta("phonon",                4, True,  1, True,  "high",  "fno"),
    "phonons":               PDEMeta("phonons",                4, True,  1, True,  "high",  "fno"),
    # Dirac: first-order hyperbolic system. Registered default is the 1+1-D /
    # 2+1-D two-component spinor (4 real channels); the 3+1-D four-component
    # spinor (8 real channels) is selected from DomainSpec by
    # ``_resolve_n_components``.
    "dirac":                 PDEMeta("dirac",                 1, False, 4, True,  "mixed", "pinn"),
    "dirac_equation":        PDEMeta("dirac_equation",        1, False, 4, True,  "mixed", "pinn"),
    # Bose-Einstein / Gross-Pitaevskii: same order/stiffness/spectral
    # profile as the existing "nls" entry (GPE *is* NLS + a trap term),
    # 2 real components (real/imag of psi).
    "bose_einstein":         PDEMeta("bose_einstein",         2, True,  2, True,  "mixed", "fno"),
    "gross_pitaevskii":      PDEMeta("gross_pitaevskii",      2, True,  2, True,  "mixed", "fno"),
    # Fermi gas: Euler-type first-order system (n, u) with a stiff n^(5/3)
    # closure at low density (steep pressure gradient) — same structure as
    # "euler" above but with the degenerate-gas equation of state.
    "fermi_gas":              PDEMeta("fermi_gas",              1, True,  2, True,  "high",  "fno"),
    "fermi_dirac":            PDEMeta("fermi_dirac",            1, True,  2, True,  "high",  "fno"),
    # Quantum relativistic fluid: relativistic_fluid's energy/momentum
    # system plus a Bohm quantum-potential term that adds a genuine 2nd
    # spatial derivative -> bump order 1 -> 2 relative to that entry.
    "quantum_relativistic_fluid": PDEMeta("quantum_relativistic_fluid", 2, True, 2, True, "high", "fno"),
}


# ---------------------------------------------------------------------------
# Public metadata-registry API (used by ``register_pde`` in pde_residual.py)
# ---------------------------------------------------------------------------

_PDE_META_LOCK = threading.RLock()
_VALID_SPECTRAL_BIAS = ("low", "mixed", "high")
#: Accepted values for ``ProblemSpec.loss_strategy`` ("auto" = let the
#: heuristics choose); the rest map 1:1 to ``WeightedLossComposite``.
_VALID_LOSS_STRATEGIES = (
    "auto", "fixed", "softmax_temp", "relobralo", "grad_norm", "uncertainty",
)
_VALID_RECOMMENDED_ARCH = ("pinn", "fno", "spectral_element", "both")

#: Residual / data norms understood by ``physresearch.core.losses.data_loss``.
_VALID_DATA_NORMS = ("mse", "mae", "log_cosh", "huber", "charbonnier")
#: ``"rar"`` is the original top-k refinement; the others come from ``physresearch.utils``.
_VALID_ADAPTIVE_SAMPLING = ("rar",) + tuple(ADAPTIVE_STRATEGIES)


def _check_training_tools(owner: str, data_loss_norm: str, operator_loss: str,
                          gradient_combination: str, causal_chunks: int,
                          causal_tol: float, adaptive_sampling: str) -> None:
    """Validate the options that route into ``physresearch.utils`` / ``physresearch.core.losses``."""
    for label, value, allowed in (
        ("data_loss_norm", data_loss_norm, _VALID_DATA_NORMS),
        ("operator_loss", operator_loss, tuple(GRID_LOSSES)),
        ("gradient_combination", gradient_combination, tuple(GRADIENT_COMBINATIONS)),
        ("adaptive_sampling", adaptive_sampling, _VALID_ADAPTIVE_SAMPLING),
    ):
        if value not in allowed:
            raise ValueError(f"{owner}.{label} must be one of {allowed}, got {value!r}.")
    if isinstance(causal_chunks, bool) or not isinstance(causal_chunks, int) or causal_chunks < 0:
        raise ValueError(f"{owner}.causal_chunks must be an integer >= 0 (0 or 1 disables causal training).")
    if not causal_tol > 0:
        raise ValueError(f"{owner}.causal_tol must be positive.")

#: Field defaults used when a user-registered PDE supplies only part of its
#: metadata (same values as the generic fallback in ``AutoOptimizer``).
PDE_META_DEFAULTS: Dict[str, Any] = dict(
    order=2, nonlinear=False, n_components=1, stiff=False,
    spectral_bias="mixed", recommended_arch="pinn",
)


def _validate_pde_meta(meta: "PDEMeta") -> None:
    """Raise ``TypeError`` / ``ValueError`` if ``meta`` is not usable."""
    if not isinstance(meta, PDEMeta):
        raise TypeError(f"meta must be a PDEMeta, got {type(meta).__name__}.")
    if not isinstance(meta.name, str) or not meta.name.strip():
        raise ValueError("PDEMeta.name must be a non-empty string.")
    for fld in ("order", "n_components"):
        v = getattr(meta, fld)
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise ValueError(f"PDEMeta.{fld} must be an int >= 1, got {v!r}.")
    for fld in ("nonlinear", "stiff"):
        v = getattr(meta, fld)
        if not isinstance(v, bool):
            raise TypeError(f"PDEMeta.{fld} must be a bool, got {v!r}.")
    if meta.spectral_bias not in _VALID_SPECTRAL_BIAS:
        raise ValueError(
            f"PDEMeta.spectral_bias must be one of {_VALID_SPECTRAL_BIAS}, "
            f"got {meta.spectral_bias!r}."
        )
    if meta.recommended_arch not in _VALID_RECOMMENDED_ARCH:
        raise ValueError(
            f"PDEMeta.recommended_arch must be one of "
            f"{_VALID_RECOMMENDED_ARCH}, got {meta.recommended_arch!r}."
        )


def get_pde_meta(name: str) -> Optional["PDEMeta"]:
    """Return the registered ``PDEMeta`` for ``name`` (case-insensitive), or None."""
    return _PDE_META.get(str(name).strip().lower())


def register_pde_meta(meta: "PDEMeta", *, overwrite: bool = False) -> "PDEMeta":
    """Validate ``meta`` and store it under ``meta.name`` (lower-cased).

    Raises ``ValueError`` if the name already has metadata and
    ``overwrite`` is False. Returns the stored (normalised) ``PDEMeta``.
    """
    _validate_pde_meta(meta)
    key = meta.name.strip().lower()
    if key != meta.name:
        meta = replace(meta, name=key)
    with _PDE_META_LOCK:
        if key in _PDE_META and not overwrite:
            raise ValueError(
                f"PDE metadata for '{key}' already exists; pass overwrite=True."
            )
        _PDE_META[key] = meta
    return meta


def unregister_pde_meta(name: str, *, missing_ok: bool = True) -> None:
    """Remove the metadata for ``name``. Does not touch ``PDE_REGISTRY``."""
    key = str(name).strip().lower()
    with _PDE_META_LOCK:
        if key not in _PDE_META:
            if missing_ok:
                return
            raise KeyError(f"No PDE metadata registered for '{key}'.")
        del _PDE_META[key]


# ---------------------------------------------------------------------------
# Problem specification (user-facing)
# ---------------------------------------------------------------------------

@dataclass
class DomainSpec:
    """
    Spatial-temporal domain description.

    ``bounds`` is always required — it is the axis-aligned bounding box
    used by every heuristic in this file (stiffness proxy, collocation
    density, spectral-content check, etc.) regardless of the true shape
    of the domain, and by ``_uniform_sample``'s fallback path.

    ``geometry`` is optional. When given, it must be a ``physresearch.geometry.
    Geometry`` instance (box, CSG combination, custom SDF, or a mesh
    loaded via ``geometry_from_file``) whose actual shape can be
    *contained inside* ``bounds`` but need not fill it — e.g. a torus,
    an L-shaped domain, or an uploaded STL part. When set, sampling
    (``_uniform_sample``, RAR candidate pools, and ``Trainer``'s
    boundary-condition sampling) draws from the true geometry via
    rejection sampling instead of treating the domain as a solid box.
    If omitted, the domain is exactly the hyper-rectangle in ``bounds``,
    matching the library's original behaviour.
    """
    spatial_dims:  int                          # number of spatial dimensions
    bounds:        List[Tuple[float, float]]    # [(x_min, x_max), ...] — bounding box
    time_domain:   Optional[Tuple[float, float]] = None  # (t0, T) or None (steady)
    periodic_axes: List[int] = field(default_factory=list)
    geometry:      Optional[Geometry] = None     # arbitrary shape inside `bounds`

    def __post_init__(self) -> None:
        if self.geometry is not None:
            if self.geometry.dim != self.spatial_dims:
                raise ValueError(
                    f"DomainSpec.geometry has dim={self.geometry.dim} but "
                    f"spatial_dims={self.spatial_dims} — they must match."
                )
            # Bounds must contain the geometry's own bounding box; a
            # mismatch here silently truncates the shape during rejection
            # sampling, so it's worth catching immediately rather than
            # producing a training set with a bite taken out of it.
            for i, (lo, hi) in enumerate(self.geometry.bounds):
                blo, bhi = self.bounds[i]
                if lo < blo - 1e-9 or hi > bhi + 1e-9:
                    raise ValueError(
                        f"DomainSpec.geometry's bounding box on axis {i} is "
                        f"[{lo}, {hi}], which is not contained in "
                        f"DomainSpec.bounds[{i}] = ({blo}, {bhi}). Widen "
                        f"`bounds` (or tighten the geometry) so it fully "
                        f"encloses the shape."
                    )


@dataclass
class ProblemSpec:
    """
    Complete problem specification provided by the user.

    Parameters
    ----------
    pde_name       : one of the keys in PDE_REGISTRY, or ``"hamiltonian"`` /
                     ``"lagrangian"`` for supervised mechanics learning
    domain         : DomainSpec
    n_collocation  : override for number of collocation points (None → auto)
    n_bc_points    : override for number of boundary points   (None → auto)
    model_arch     : "pinn" | "fno" | "spectral_element" | "hnn" | "lnn" |
                     "field_lnn" | "deep_ritz" | "auto"
    backend_name   : "torch" | "jax" | "tensorflow"
    target_loss    : training convergence threshold
    max_epochs     : hard stop
    use_lbfgs_phase: whether to run L-BFGS fine-tuning after Adam warm-up
    extra_params   : any PDE-specific parameters forwarded to residual
    field_shape    : optional semantic output shape for vectors, tensors,
                     spinors, or other structured fields. Deep Ritz and
                     field-LNN keep the shape; pinn / fno / deeponet /
                     spectral_element use ``prod(field_shape)`` flat output
                     channels. Not applicable to the scalar-output hnn / lnn.
    loss_strategy  : "auto" | "fixed" | "grad_norm" | "softmax_temp" |
                     "relobralo" | "uncertainty" — how PDE/BC/IC/data loss
                     terms are balanced. "auto" picks gradient-norm
                     self-adaptive weights for residual-based PINN training
                     and static weights elsewhere.
    data_loss_norm : "mse" | "mae" | "log_cosh" | "huber" | "charbonnier" — norm applied to
                     the IC / BC / observation mismatch (``core.losses.data_loss``).
    operator_loss  : "mse" | "rel_l2" | "rel_h1" — loss for grid-supervised FNO / DeepONet
                     training (``utils.grid_loss``).
    gradient_combination : "sum" | "config" | "pcgrad" — how per-term gradients are merged
                     into one update (``utils.combine_gradients``; torch, eager).
    causal_chunks  : >= 2 enables causal training of the PDE loss (time-ordered chunks,
                     ``core.losses.causal_weighted_loss``); 0 disables. ``causal_tol`` is
                     its exponent. Needs a time column in the collocation points.
    adaptive_sampling : "rar" (default) | "rad" | "rar_d" — collocation refinement rule used
                     when RAR is enabled (``utils.adaptive_collocation``).
    """
    pde_name:         str
    domain:           DomainSpec
    n_collocation:    Optional[int]  = None
    n_bc_points:      Optional[int]  = None
    model_arch:       str            = "auto"
    backend_name:     str            = "torch"
    target_loss:      float          = 1e-5
    max_epochs:       int            = 20_000
    use_lbfgs_phase:  bool           = True
    extra_params:     Dict[str, Any] = field(default_factory=dict)
    field_shape:      Optional[Tuple[int, ...]] = None
    loss_strategy:    str            = "auto"
    data_loss_norm:   str            = "mse"
    operator_loss:    str            = "mse"
    gradient_combination: str        = "sum"
    causal_chunks:    int            = 0
    causal_tol:       float          = 1.0
    adaptive_sampling: str           = "rar"

    def __post_init__(self) -> None:
        for _name in ("data_loss_norm", "operator_loss", "gradient_combination", "adaptive_sampling"):
            setattr(self, _name, str(getattr(self, _name)).strip().lower())
        _check_training_tools(
            "ProblemSpec", self.data_loss_norm, self.operator_loss, self.gradient_combination,
            self.causal_chunks, self.causal_tol, self.adaptive_sampling,
        )
        self.loss_strategy = str(self.loss_strategy).strip().lower()
        if self.loss_strategy not in _VALID_LOSS_STRATEGIES:
            raise ValueError(
                f"ProblemSpec.loss_strategy must be one of "
                f"{_VALID_LOSS_STRATEGIES}, got {self.loss_strategy!r}."
            )
        if self.field_shape is not None:
            shape = (
                (self.field_shape,)
                if isinstance(self.field_shape, int) and not isinstance(self.field_shape, bool)
                else tuple(self.field_shape)
            )
            if not shape or any(
                not isinstance(size, int) or isinstance(size, bool) or size <= 0
                for size in shape
            ):
                raise ValueError("ProblemSpec.field_shape must contain positive integer dimensions.")
            if self.model_arch.lower() in {"hnn", "lnn"}:
                raise ValueError(
                    "ProblemSpec.field_shape does not apply to the scalar-output 'hnn' and 'lnn' models."
                )
            self.field_shape = shape


# ---------------------------------------------------------------------------
# Runtime configuration (emitted by AutoOptimizer)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SchedulerConfig:
    name:       str             # "cosine" | "step" | "exponential" | "none"
    warmup_steps: int = 0
    decay_steps:  int = 10_000
    min_lr:       float = 1e-6
    gamma:        float = 0.95  # for step/exponential
    step_size:    int   = 1_000


@dataclass(frozen=True)
class ModelConfig:
    arch:             str             # "pinn" | "fno" | "spectral_element" | "hnn" | "lnn" | "field_lnn" | "deep_ritz"
    layer_sizes:      Tuple[int, ...]
    activation:       str
    use_residual:     bool
    field_shape:      Optional[Tuple[int, ...]] = None
    # FNO-specific
    fno_modes:        Optional[Tuple[int, ...]] = None
    fno_width:        int                       = 64
    fno_n_layers:     int                       = 4
    fno_projection_channels: int                = 128
    # spectral_element-specific (USENOCPModule / build_spectral_element_trainer)
    n_elements:       Optional[int]             = None
    n_modes:          Optional[int]             = None
    rank:             Optional[int]             = None


@dataclass(frozen=True)
class TrainingConfig:
    optimizer_name:     str
    learning_rate:      float
    weight_decay:       float
    batch_size:         int
    n_collocation:      int
    n_bc_points:        int
    loss_weights:       Dict[str, float]
    scheduler:          SchedulerConfig
    use_lbfgs_phase:    bool
    lbfgs_max_iter:     int
    rar_enabled:        bool
    rar_interval:       int
    rar_fraction:       float        # fraction of collocation pts to re-sample
    dtype:              str          # "float32" | "float64"
    grad_clip_norm:     Optional[float]
    use_jit:            bool
    # Adaptive loss balancing (consumed by Trainer -> WeightedLossComposite).
    # Defaults keep hand-built TrainingConfig objects on static weights.
    loss_strategy:      str            = "fixed"
    loss_reweight_every: int           = 100
    grad_norm_target:   Optional[str]  = "pde"
    grad_norm_ema:      float          = 0.0
    # Hardware-aware fields. All default to "unmanaged" so hand-built configs
    # and ``AutoOptimizer(backend)`` without a profile behave exactly as before.
    device:                 Optional[str]  = None   # device the plan was made for
    allow_tf32:             Optional[bool] = None   # None = leave backend default
    num_threads:            Optional[int]  = None   # None = leave framework default
    estimated_memory_bytes: Optional[int]  = None   # planner's training-footprint estimate
    memory_budget_bytes:    Optional[int]  = None   # budget it was fitted to
    hardware_notes:         Tuple[str, ...] = ()    # human-readable decisions / warnings
    # True: Trainer evaluates the PDE loss on rotating ``batch_size`` windows of
    # the collocation set instead of all points (eager backends only). Set by the
    # hardware planner when full-batch training would not fit in memory.
    minibatch_collocation:  bool           = False
    # Training tools (``physresearch.utils`` / ``physresearch.core.losses``). Defaults reproduce the
    # behaviour from before these options existed.
    data_loss_norm:         str            = "mse"   # IC / BC / observation mismatch
    operator_loss:          str            = "mse"   # grid-supervised FNO / DeepONet
    gradient_combination:   str            = "sum"   # "sum" | "config" | "pcgrad"
    causal_chunks:          int            = 0       # >= 2: causal PDE loss
    causal_tol:             float          = 1.0
    causal_time_axis:       int            = -1      # column of the time coordinate
    adaptive_sampling:      str            = "rar"   # "rar" | "rad" | "rar_d"
    rad_k:                  float          = 2.0
    rad_c:                  float          = 0.0

    def __post_init__(self) -> None:
        _check_training_tools(
            "TrainingConfig", self.data_loss_norm, self.operator_loss, self.gradient_combination,
            self.causal_chunks, self.causal_tol, self.adaptive_sampling,
        )


@dataclass(frozen=True)
class RuntimeConfig:
    """Complete, frozen configuration emitted by AutoOptimizer."""
    problem:  ProblemSpec
    model:    ModelConfig
    training: TrainingConfig
    meta:     PDEMeta

    def as_dict(self) -> Dict[str, Any]:
        return {
            "problem":  asdict(self.problem),
            "model":    asdict(self.model),
            "training": asdict(self.training),
            "meta":     asdict(self.meta),
        }


# ---------------------------------------------------------------------------
# Core heuristic functions
# ---------------------------------------------------------------------------

def _estimate_stiffness_proxy(meta: PDEMeta, domain: DomainSpec) -> float:
    """
    Rough stiffness proxy κ ∈ [0, 1] based on PDE order, nonlinearity,
    and domain aspect ratio.
    Higher κ → stiffer problem → prefer smaller LR, float64, L-BFGS.
    """
    kappa = 0.0
    kappa += 0.25 * min(meta.order / 4.0, 1.0)
    kappa += 0.20 if meta.nonlinear else 0.0
    kappa += 0.20 if meta.stiff     else 0.0

    # Domain size penalty: large domains need more modes
    sizes = [abs(b - a) for a, b in domain.bounds]
    aspect = max(sizes) / (min(sizes) + 1e-8)
    kappa += 0.10 * min(aspect / 10.0, 1.0)

    # Time horizon penalty
    if domain.time_domain is not None:
        T = domain.time_domain[1] - domain.time_domain[0]
        kappa += 0.10 * min(T / 10.0, 1.0)

    return min(kappa, 1.0)


def _select_optimizer(
    kappa: float,
    meta: PDEMeta,
    n_dims: int,
    use_lbfgs_phase: bool,
) -> Tuple[str, float, float]:
    """
    Returns (optimizer_name, lr, weight_decay) matching the problem profile.
    Guarantees parameter safety for backward execution engines.
    """
    # 1. Core Heuristic Selection Flow
    # The initial optimizer choice varies with the problem profile; L-BFGS
    # handoff is orchestrated separately via use_lbfgs_phase in analyse().
    # AdamW is used whenever weight decay is warranted.
    if n_dims >= 4 or meta.nonlinear:
        # High-dimensional or chaotic: Adam is a safe default baseline
        lr = max(1e-4, 5e-4 * (1.0 - 0.5 * kappa))
        opt_name = "adam"
        weight_decay = 0.0
    elif kappa > 0.6 and use_lbfgs_phase:
        # Stiff but smooth: start with AdamW (decay helps generalisation
        # during warm-up), hand off to L-BFGS in the trainer for fine-tuning
        lr = max(5e-5, 1e-3 * (1.0 - kappa))
        opt_name = "adamw"
        weight_decay = 1e-6
    else:
        # Low stiffness, smooth, low-dimensional: hand the whole run to
        # the dedicated L-BFGS fine-tuning phase (Trainer._lbfgs_phase)
        # rather than building torch.optim.LBFGS as the *main*-loop
        # optimizer. torch.optim.LBFGS.step() requires a `closure` that
        # recomputes loss/backward; Trainer's main loop
        # (backend.optimizer_step -> optimizer.step()) never supplies
        # one, so opt_name must stay "adam" for the main loop, with the
        # L-BFGS *phase* forced on instead — this is also what
        # "kappa > 0.6 and use_lbfgs_phase" already does one branch up,
        # so this just extends the same handoff pattern to the
        # low-kappa case instead of trying to run LBFGS standalone.
        lr = max(1e-4, 1e-3 * (1.0 - 0.4 * kappa))
        opt_name = "adam"
        weight_decay = 0.0

    # 2. Dynamic Compatibility Guard Matrix
    # Only optimizers that genuinely error/no-op on weight_decay go here.
    # "adam" and "lbfgs" have no native decoupled decay; "adamw" does.
    DECAY_UNSUPPORTED = {"adam", "sgd", "rmsprop", "adagrad", "lbfgs"}

    if opt_name in DECAY_UNSUPPORTED and weight_decay > 0.0:
        # Automatically degrade weight decay to zero to safeguard backends (like Optax)
        weight_decay = 0.0

    return opt_name, lr, weight_decay

#: Minimum collocation count by total input dimension (space + time).
_COLLOCATION_FLOOR: Dict[int, int] = {1: 1024, 2: 4096, 3: 8192}

#: Residuals whose evaluation is so expensive that the floor is skipped.
_HEAVY_RESIDUAL_PDES = frozenset({"einstein_field", "efe"})

#: PDEs on which L-BFGS is reported to diverge / return NaN (PINNacle:
#: Wave1d-C, Wave2d-MS, Gray-Scott, KS, NS-CG) or that are hyperbolic /
#: chaotic and share that failure mode. The L-BFGS hand-off is disabled for
#: these by default.
_LBFGS_UNSAFE_PDES = frozenset({
    "wave", "klein_gordon", "klein_gordon_nonlinear_2d", "sine_gordon_2d",
    "viscous_wave", "phonon", "phonons", "euler_tricomi",
    "gray_scott", "kuramoto_sivashinsky",
    "navier_stokes", "boussinesq_convection", "brinkman_darcy",
})


def _select_collocation(
    meta: PDEMeta,
    domain: DomainSpec,
    n_override: Optional[int],
) -> int:
    if n_override is not None:
        return n_override

    d     = domain.spatial_dims + (1 if domain.time_domain else 0)
    base  = 500 * (2 ** min(d - 1, 4))   # exponential growth with dimension
    order_mult = 1.5 ** (meta.order - 1)  # higher-order PDEs need more pts
    nl_mult    = 1.5 if meta.nonlinear else 1.0
    n = int(base * order_mult * nl_mult)

    # Literature floor (PINNacle: 8,192 interior pts in 2-D / 32,768 in 3-D;
    # Wang et al.: 4,096-8,192 per step). Larger batches helped in every
    # ablation, so the heuristic count above is never allowed to fall below
    # a dimension-dependent floor. Tensor-calculus residuals (Einstein)
    # are exempt: each evaluation costs hundreds of grad calls.
    if meta.name not in _HEAVY_RESIDUAL_PDES:
        n = max(n, _COLLOCATION_FLOOR.get(min(d, 3), 8192))
    return n


def _select_bc_points(
    domain: DomainSpec,
    n_override: Optional[int],
    n_collocation: int,
) -> int:
    if n_override is not None:
        return n_override
    # PINNacle pairs 8,192 interior with 2,048 boundary points (25%).
    return max(100, n_collocation // 4)


def _select_model_arch(
    spec: ProblemSpec,
    meta: PDEMeta,
    backend: AbstractBackend,
) -> str:
    pde_key = spec.pde_name.lower()
    if pde_key == "hamiltonian":
        if spec.model_arch.lower() != "hnn":
            raise ValueError(
                "pde_name='hamiltonian' describes supervised Hamiltonian "
                "ODE data; set model_arch='hnn' explicitly."
            )
        if spec.domain.time_domain is not None:
            raise ValueError(
                "HNN phase-space states use [q, p] coordinates and must not "
                "include a time coordinate in DomainSpec."
            )
        if spec.domain.spatial_dims % 2:
            raise ValueError(
                "HNN phase-space input dimension must be even: one q and one "
                "p coordinate per degree of freedom."
            )
        return "hnn"

    if pde_key == "lagrangian":
        if spec.model_arch.lower() != "lnn":
            raise ValueError(
                "pde_name='lagrangian' describes supervised Euler-Lagrange "
                "acceleration learning; set model_arch='lnn' explicitly."
            )
        if spec.domain.spatial_dims % 2:
            raise ValueError(
                "LNN spatial state dimension must be even: one q and one "
                "q_dot coordinate per generalized coordinate; time is appended separately."
            )
        return "lnn"

    if spec.model_arch != "auto":
        requested = spec.model_arch.lower()
        supported = {"pinn", "fno", "spectral_element", "deep_ritz", "field_lnn"}
        if requested == "hnn":
            raise ValueError("model_arch='hnn' requires pde_name='hamiltonian'.")
        if requested == "lnn":
            raise ValueError("model_arch='lnn' requires pde_name='lagrangian'.")
        if requested == "deep_ritz":
            if spec.domain.time_domain is not None:
                raise ValueError(
                    "Deep Ritz currently models static spatial variational "
                    "problems; time-dependent action models need a spacetime formulation."
                )
            return "deep_ritz"
        if requested == "field_lnn":
            return "field_lnn"
        if requested not in supported:
            raise ValueError(
                f"model_arch must be 'auto' or one of {sorted(supported | {'hnn', 'lnn'})}, "
                f"got {spec.model_arch!r}."
            )
        if requested == "spectral_element" and spec.domain.time_domain is None:
            raise ValueError("model_arch='spectral_element' requires a time-dependent domain.")
        return requested

    # Prefer FNO for high-frequency, nonlinear, or time-dependent problems
    if meta.recommended_arch == "fno":
        return "fno"
    if meta.recommended_arch == "pinn":
        return "pinn"
    if meta.recommended_arch == "spectral_element":
        # USENOCPModule's backbone takes a scalar time input (spatial
        # structure lives in the CP-factored Chebyshev coefficients, not
        # the network's input) — see build_spectral_element_trainer's
        # docstring. It only makes sense for time-dependent problems, so
        # fall back to the "both" dimension-based heuristic otherwise
        # rather than emitting an arch that build_spectral_element_trainer
        # will immediately reject.
        if spec.domain.time_domain is not None:
            return "spectral_element"
        return "fno" if spec.domain.spatial_dims >= 2 else "pinn"
    # "both" → decide by dimension
    return "fno" if spec.domain.spatial_dims >= 2 else "pinn"


def _select_activation(meta: PDEMeta) -> str:
    """
    Pick an activation, preferring the PINN-specific ones (added to all
    three backends specifically for this) over generic ML activations
    wherever they're the better-motivated choice for the residual class:

    - "llaaf"  Layer-wise Locally Adaptive tanh (Jagtap & Karniadakis
               2020): a*tanh(n*a*x), `a` learnable per layer. Lets the
               network locally sharpen/flatten its own nonlinearity where
               the residual's gradient is steep -- documented PINN
               convergence-speed gains over static activations, and
               unlike gelu/silu it doesn't flatten (with vanishing higher
               derivatives) in saturated regions, so it's safe even for
               high-order residuals.
    - "snake"  x + sin(x)^2 (Ziyin et al. 2020): periodic-plus-linear,
               good for convection-dominated / shock-forming residuals
               without SIREN's brittle initialization requirements.
    - "pade"   Learnable rational P(x)/Q(x) (Molina et al. 2019, safe
               variant): smooth, spectral-bias-resistant, most expressive
               of the three but 6 extra learnable scalars per layer.
    - "tanh"   Classic PINN baseline where none of the above have a
               specific edge (plain linear, low-order; also stiff second-order
               PDEs, whose residual needs a C2 activation).
    """
    # 1. High-order operators (Cahn-Hilliard, biharmonic,
    #    Kuramoto-Sivashinsky, KdV family, Swift-Hohenberg,
    #    phase-field-crystal, ...): derivative fidelity across many
    #    autodiff passes dominates. L-LAAF's per-layer adaptive slope is
    #    built for exactly this; plain tanh is the safe fallback these
    #    used before L-LAAF existed here, so use the strictly better
    #    option now that it's available.
    if meta.order >= 3:
        return "llaaf"

    # 2. Convection-dominated / shock-forming, order <= 2 (Burgers,
    #    Navier-Stokes, Euler, advection, relativistic fluid, ...):
    #    Snake's periodic-plus-linear shape captures the sharp,
    #    near-discontinuous gradients in these residuals better than a
    #    monotonic squashing activation, without needing SIREN-style
    #    initialization changes elsewhere in the model builder.
    if meta.spectral_bias == "high":
        return "snake"

    # 3. Moderately nonlinear reaction/diffusion-type systems (Allen-Cahn,
    #    Gray-Scott, FitzHugh-Nagumo, Fisher-KPP, ...): the safe Pade unit
    #    gives more expressive per-layer curvature than a fixed gelu/silu
    #    shape, at modest extra parameter cost, and has no poles by
    #    construction so it's safe to turn on by default here.
    if meta.nonlinear:
        return "pade"

    # 4. Linear but stiff (heat/diffusion-like): elu's saturating negative
    #    branch handles stiffness-driven activation saturation a bit more
    #    gracefully than plain tanh -- but only for first-order residuals. ELU is C1 with a
    #    jump in its second derivative at 0, and a second-order residual (u_xx, the heat /
    #    diffusion operator) differentiates the network twice, so those use smooth tanh.
    if meta.stiff and meta.order <= 1:
        return "elu"

    # 5. Linear, non-stiff, low/mixed spectral content (Poisson, Helmholtz,
    #    Stokes, Darcy, Eikonal, ...): tanh, the classic elliptic baseline.
    return "tanh"


_DIRAC_NAMES = frozenset({"dirac", "dirac_equation"})


def _resolve_n_components(pde_name: str, meta: PDEMeta, domain: DomainSpec) -> int:
    """Real output channels, accounting for domain-dependent systems.

    Dirac uses interleaved (re, im) pairs: 2 spinor components (4 channels)
    in 1+1-D / 2+1-D, 4 spinor components (8 channels) in 3+1-D.
    """
    if pde_name.lower() in _DIRAC_NAMES:
        return 8 if domain.spatial_dims == 3 else 4
    return meta.n_components


def _build_model_config(
    arch: str,
    meta: PDEMeta,
    domain: DomainSpec,
    kappa: float,
    field_shape: Optional[Tuple[int, ...]] = None,
    pde_name: str = "",
) -> ModelConfig:
    d          = domain.spatial_dims + (1 if domain.time_domain else 0)
    n_in       = d
    n_components = _resolve_n_components(pde_name, meta, domain)
    # Preserve a registered system equation's output count by default; users
    # can provide a structured shape (for example, (2, 2) for a tensor).
    structured_arch = arch in {"deep_ritz", "field_lnn"}
    resolved_field_shape = (
        (n_components,)
        if structured_arch and field_shape is None
        else field_shape
    )
    # A requested field_shape fixes the channel count for every architecture;
    # only deep_ritz / field_lnn additionally keep the shape in ModelConfig.
    n_out = (
        1 if arch in {"hnn", "lnn"}
        else math.prod(resolved_field_shape) if resolved_field_shape is not None
        else n_components
    )

    # Network width scales with stiffness and dimensionality
    base_width = 64
    width      = int(base_width * (1 + kappa) * math.sqrt(d))
    # Wang et al. (Expert's Guide): width 128-512 is the effective range for
    # MLP-PINNs. FNO is excluded: the original FNO settings are already
    # narrower (width 20-64), so flooring it would only encourage overfitting.
    min_width  = 32 if arch == "fno" else 128
    width      = min(max(width, min_width), 512)

    # Depth: higher-order PDEs benefit from deeper networks
    depth = 3 + meta.order
    depth = min(depth, 8)

    layer_sizes = (n_in,) + (width,) * depth + (n_out,)

    activation   = _select_activation(meta)
    use_residual = depth >= 5

    if arch == "fno":
        # Fourier mode count: domain-size dependent
        sizes = [abs(b - a) for a, b in domain.bounds]
        modes = tuple(
            int(min(16 * s / (max(sizes) + 1e-8) + 4, 32))
            for s in sizes
        )
        if domain.time_domain:
            modes = modes + (12,)  # time modes
        fno_width = width
        return ModelConfig(
            arch=arch,
            layer_sizes=layer_sizes,
            activation=activation,
            use_residual=use_residual,
            fno_modes=modes,
            fno_width=fno_width,
            fno_n_layers=max(3, depth - 1),
            fno_projection_channels=fno_width * 2,
        )

    if arch == "spectral_element":
        # USENOCPModule sizing: n_elements partitions the time axis (one
        # spectral element per training-time subdomain), n_modes is the
        # per-element Chebyshev truncation, rank is the CP-decomposition
        # rank used to keep the per-element tensor from scaling
        # exponentially with `dims`. Same stiffness/dimension-aware spirit
        # as the PINN width/depth heuristics above, just for this arch's
        # own parameters — build_spectral_element_trainer still requires
        # the caller's own dim_coeffs (the PDE's linear operator), since
        # that's genuinely problem-specific and can't be inferred here.
        n_elements = max(2, int(2 + 4 * kappa))
        n_modes    = min(max(8, int(8 * (1 + kappa))), 32)
        rank       = min(max(4, n_out * 2), 16)
        return ModelConfig(
            arch=arch,
            layer_sizes=layer_sizes,
            activation=activation,
            use_residual=use_residual,
            n_elements=n_elements,
            n_modes=n_modes,
            rank=rank,
        )

    return ModelConfig(
        arch=arch,
        layer_sizes=layer_sizes,
        activation=activation,
        use_residual=use_residual,
        field_shape=resolved_field_shape if structured_arch else None,
    )


def _build_loss_weights(meta: PDEMeta, kappa: float) -> Dict[str, float]:
    """
    Prior-informed loss weights from literature.

    PDE residual weight is 1.0 (reference). BC and IC weights are
    elevated for stiff, nonlinear, or high-order problems.
    """
    # PINNacle: raising the BC weight to 100 cut Poisson2d-C error from
    # 0.69 to 0.035. 100 is therefore the floor; stiffness scales it up.
    bc_factor = 100.0 * (1.0 + kappa)
    ic_factor = 5.0  * (1.0 + kappa) if meta.stiff else 1.0
    return {
        "pde":  1.0,
        "bc":   bc_factor,
        "ic":   ic_factor,
        "data": 1.0,
    }


def _build_scheduler(
    optimizer_name: str,
    max_epochs: int,
    n_collocation: int,
    kappa: float,
) -> SchedulerConfig:
    warmup = max(200, max_epochs // 50)
    if optimizer_name == "adam":
        return SchedulerConfig(
            name        = "cosine",
            warmup_steps = warmup,
            decay_steps  = max_epochs,
            min_lr       = 1e-7,
        )
    return SchedulerConfig(name="none")


#: Backends on which Trainer can run the gradient-norm strategy.
_GRAD_NORM_BACKENDS = frozenset({"torch", "paddle", "tensorflow", "jax"})
#: Strategies that read concrete loss values every step and therefore
#: cannot run inside JAX's traced loss function.
_JAX_TRACE_SAFE_STRATEGIES = frozenset({"fixed", "grad_norm"})
#: Architectures trained on residual + BC/IC point clouds, where balancing
#: several loss terms is meaningful.
_RESIDUAL_ARCHS = frozenset({"pinn"})


def _select_loss_strategy(
    spec: ProblemSpec,
    arch: str,
    backend_name: str,
) -> str:
    """
    Choose how the loss terms are balanced.

    PINNacle and Wang et al. (An Expert's Guide to Training PINNs) both
    report that static weights are the dominant failure mode, and that
    gradient-norm self-adaptive weighting is the cheap first fix (BC weight
    100 alone took Poisson2d-C from 0.69 to 0.035). ``"auto"`` therefore
    selects ``"grad_norm"`` for residual-based PINN training on any backend
    that supports it, and ``"fixed"`` for everything else (supervised
    HNN/LNN/FNO/Deep-Ritz/spectral-element models have no PDE/BC trade-off
    to balance).

    An explicit user choice is honoured, except that strategies which
    cannot run on the chosen backend are downgraded to ``"fixed"`` with a
    warning rather than failing mid-training.
    """
    requested = spec.loss_strategy
    backend_name = backend_name.lower()

    if requested == "auto":
        if arch in _RESIDUAL_ARCHS and backend_name in _GRAD_NORM_BACKENDS:
            return "grad_norm"
        return "fixed"

    if requested == "grad_norm" and backend_name not in _GRAD_NORM_BACKENDS:
        warnings.warn(
            f"loss_strategy='grad_norm' is not supported on backend "
            f"'{backend_name}'; using 'fixed'.",
            UserWarning,
        )
        return "fixed"
    if backend_name == "jax" and requested not in _JAX_TRACE_SAFE_STRATEGIES:
        warnings.warn(
            f"loss_strategy='{requested}' needs concrete loss values every "
            f"step and cannot run inside JAX's traced loss; using 'fixed'. "
            f"Use 'grad_norm' for adaptive weighting on JAX.",
            UserWarning,
        )
        return "fixed"
    return requested


def _select_reweight_every(max_epochs: int) -> int:
    """Reweight cadence: Wang et al. update every ~1,000 steps; scale down
    for short runs so adaptation still happens ~20 times."""
    return max(10, min(1000, max_epochs // 20))


def _select_dtype(meta: PDEMeta, kappa: float, backend_name: str) -> str:
    # JAX defaults to float32 unless x64 enabled; TF float32 is usually fine
    if backend_name == "jax":
        return "float64" if (meta.stiff and kappa > 0.7) else "float32"
    return "float64" if (meta.stiff and kappa > 0.8) else "float32"


# ---------------------------------------------------------------------------
# Hardware-aware planning
# ---------------------------------------------------------------------------
#
# Everything below only runs when AutoOptimizer was given a hardware profile.
# The memory model is a *planning* estimate, deliberately conservative; it is
# validated against measured peak memory in tests/test_hardware_aware.py and is
# further guarded by ``memory_fraction`` (default 0.6 of free memory).

#: Effective derivative depth that autodiff must differentiate *through* for
#: the non-PDE architectures (HNN: grad of H; LNN: Hessian solve; Deep Ritz:
#: grad of energy; field-LNN: Euler-Lagrange of a density).
_ARCH_GRAPH_ORDER: Dict[str, int] = {
    "hnn": 2, "lnn": 3, "deep_ritz": 2, "field_lnn": 3, "spectral_element": 1,
}

#: Smallest collocation count / width / depth the memory fitter will go to.
_FIT_MIN_POINTS = 512
_FIT_MIN_WIDTH = 32
_FIT_MIN_DEPTH = 3

_DTYPE_BYTES = {"float32": 4, "float64": 8}


def _mlp_param_count(layer_sizes: Sequence[int]) -> int:
    return sum(i * o + o for i, o in zip(layer_sizes[:-1], layer_sizes[1:]))


def _estimate_training_bytes(
    model: ModelConfig,
    meta: PDEMeta,
    n_input: int,
    n_points: int,
    dtype: str,
    lbfgs: bool,
    batch_size: int,
) -> int:
    """
    Planning estimate of peak training memory (bytes).

    MLP-style archs: ``fixed + per_point * n_points``, where activations for
    every hidden layer are kept for backward, and each PDE derivative order
    multiplies the autodiff graph (reverse-over-reverse, ~3x per order).  FNO: the same with
    the *batch* as the multiplier (the FNO path is minibatched; MLP paths are
    full-batch).  The L-BFGS history (50 vectors x 2) is counted when used.
    """
    bpe = _DTYPE_BYTES.get(dtype, 4)
    if model.arch == "fno":
        modes = model.fno_modes or (16,)
        grid = math.prod(2 * m for m in modes)          # resolution >= 2 x modes
        per_sample = bpe * model.fno_width * model.fno_n_layers * 8 * grid
        spectral = (model.fno_n_layers * model.fno_width ** 2 * math.prod(modes)
                    * 2 * 2 ** max(len(modes) - 1, 0))
        params = spectral + model.fno_n_layers * model.fno_width ** 2 \
            + 2 * model.fno_width * model.fno_projection_channels
        fixed = params * bpe * (4 + (100 if lbfgs else 0))
        return int(fixed + per_sample * max(1, batch_size))

    hidden = sum(model.layer_sizes[1:-1])
    order = _ARCH_GRAPH_ORDER.get(model.arch, meta.order)
    # Empirical fit to measured torch peak memory (Poisson/heat/biharmonic,
    # widths 128-256): the autodiff graph grows ~3x per derivative order, and
    # mildly with input dimension.  See tests/test_hardware_aware.py.
    graph = (3.0 ** order) * (1.0 + 0.15 * (max(n_input, 1) - 1))
    per_point = bpe * (hidden * 2 * graph + 4 * n_input)
    params = _mlp_param_count(model.layer_sizes)
    fixed = params * bpe * (4 + (100 if lbfgs else 0))
    return int(fixed + per_point * n_points)


def _resized_model(model: ModelConfig, width: int, depth: int) -> ModelConfig:
    """Return ``model`` with a new hidden width/depth (same arch rules as the builder)."""
    ls = (model.layer_sizes[0],) + (width,) * depth + (model.layer_sizes[-1],)
    if model.arch == "fno":
        return replace(
            model, layer_sizes=ls, fno_width=width,
            fno_n_layers=max(3, depth - 1), fno_projection_channels=width * 2,
            use_residual=depth >= 5,
        )
    return replace(model, layer_sizes=ls, use_residual=depth >= 5)


def _fit_memory(
    model: ModelConfig,
    meta: PDEMeta,
    n_input: int,
    n_coll: int,
    batch_size: int,
    dtype: str,
    lbfgs: bool,
    budget: int,
    n_is_user_set: bool,
    minibatch_ok: bool = False,
) -> Tuple[ModelConfig, int, int, int, bool, List[str]]:
    """
    Shrink the plan until its estimated footprint fits ``budget``.

    Order of concessions (cheapest to accuracy first):
      1. batch/points: with ``minibatch_ok`` (eager backends) the per-step
         *batch* shrinks and every collocation point is kept; otherwise
         (JAX, which compiles full-batch steps) the collocation count shrinks
         unless the user fixed it.  FNO always shrinks its batch;
      2. narrower hidden width (halving, floor 32),
      3. shallower network (floor 3 hidden layers).
    Returns ``(model, n_coll, batch_size, estimated_bytes, minibatch, notes)``.
    ``minibatch`` is True only when full-batch training does not fit and the
    plan relies on batch windows; the caller then sets
    ``TrainingConfig.minibatch_collocation``.
    """
    notes: List[str] = []
    is_fno = model.arch == "fno"
    mini = False

    def est(m: ModelConfig, n: int, b: int) -> int:
        # MLP archs: memory scales with the points in one step (the batch when
        # minibatched, else all points).  FNO: with the batch.
        return _estimate_training_bytes(m, meta, n_input, b if mini else n, dtype, lbfgs, b)

    cur = est(model, n_coll, batch_size)
    if cur <= budget:       # full batch fits: change nothing
        return model, n_coll, batch_size, cur, False, notes
    mini = minibatch_ok and not is_fno and batch_size < n_coll

    m, n, b = model, n_coll, batch_size
    # 1. points / batch ------------------------------------------------------
    if is_fno or mini:
        floor = 1 if is_fno else _FIT_MIN_POINTS
        while b > floor and est(m, n, b) > budget:
            b = max(floor, b // 2)
        if is_fno and b != batch_size:
            notes.append(f"FNO batch_size {batch_size} -> {b} to fit memory")
        elif mini:
            notes.append(
                f"full-batch training (~{cur / 1024 ** 3:.2f} GiB) does not fit; collocation "
                f"points are minibatched in windows of {b} (all {n} points are kept)")
    elif not n_is_user_set:
        per = max(est(m, n + 1000, b) - est(m, n, b), 1) / 1000.0
        fixed = est(m, n, b) - per * n
        n_fit = int((budget - fixed) / per) if per > 0 else n
        n_new = max(_FIT_MIN_POINTS, min(n, (n_fit // 64) * 64))
        if n_new < n:
            notes.append(f"n_collocation {n} -> {n_new} to fit memory")
            n = n_new
    # 2./3. network size -----------------------------------------------------
    width = m.fno_width if is_fno else (m.layer_sizes[1] if len(m.layer_sizes) > 2 else 0)
    depth = len(m.layer_sizes) - 2
    w0, d0 = width, depth
    while est(m, n, b) > budget and width > _FIT_MIN_WIDTH:
        width = max(_FIT_MIN_WIDTH, width // 2)
        m = _resized_model(m, width, depth)
    while est(m, n, b) > budget and depth > _FIT_MIN_DEPTH:
        depth -= 1
        m = _resized_model(m, width, depth)
    if (width, depth) != (w0, d0):
        notes.append(f"network width x depth {w0}x{d0} -> {width}x{depth} to fit memory")

    final = est(m, n, b)
    if final > budget:
        notes.append(
            f"WARNING: even the smallest plan (~{final / 1024 ** 3:.2f} GiB) exceeds the "
            f"memory budget ({budget / 1024 ** 3:.2f} GiB); training may run out of memory."
        )
    return m, n, b, final, mini, notes


def _plan_precision(
    dtype: str, dev: DeviceInfo, kappa: float, target_loss: float,
) -> Tuple[str, Optional[bool], List[str]]:
    """Adjust the float32/float64 choice and TF32 use to what ``dev`` can do."""
    notes: List[str] = []
    allow_tf32: Optional[bool] = None
    if dtype == "float64":
        if not dev.supports_fp64:
            notes.append(
                f"float64 is recommended for this problem but {dev.id} ({dev.name or dev.kind}) "
                "has no usable float64; using float32. Expect reduced accuracy on stiff "
                "regimes, or run on a CPU backend."
            )
            dtype = "float32"
        elif dev.fp64_ratio is not None and dev.fp64_ratio < 1 / 16 and dev.is_accelerator:
            notes.append(
                f"float64 kept (problem is stiff) but {dev.id} runs fp64 at about "
                f"1/{round(1 / dev.fp64_ratio)} of fp32 rate; expect slow steps. "
                "Compare against the CPU, or relax the precision yourself if the "
                "residual does not need it."
            )
    if dtype == "float32" and dev.supports_tf32:
        # TF32 matmuls carry a ~1e-3 relative error: fine for smooth/loose targets,
        # not for stiff problems or tight residual targets.
        allow_tf32 = kappa <= 0.5 and target_loss >= 1e-6
        notes.append(
            "TF32 tensor-core matmuls " + ("enabled" if allow_tf32 else
            "disabled (stiff problem or tight target_loss)")
        )
    return dtype, allow_tf32, notes


# ---------------------------------------------------------------------------
# AutoOptimizer
# ---------------------------------------------------------------------------

class AutoOptimizer:
    """
    Analyses a ProblemSpec and emits a RuntimeConfig.

    Parameters
    ----------
    backend : AbstractBackend instance (used to query capabilities)
    verbose : if True, print heuristic reasoning to stdout
    hardware : optional hardware awareness.

        * ``None`` (default): hardware is ignored; behaviour is identical to
          earlier versions.
        * ``"auto"``: detect the machine for ``backend`` (see
          :func:`physresearch.hardware.detect_hardware`).
        * a :class:`physresearch.hardware.HardwareProfile`: use it as given (e.g.
          from :func:`physresearch.hardware.calibrate_hardware`, or hand-built to
          plan for a target machine).

        With hardware, the plan is made for the device the *backend actually
        runs on* (``backend.default_device()``): training size is fitted to
        its free memory, precision is checked against what it supports, and
        notes are recorded in ``RuntimeConfig.training.hardware_notes``.
    memory_fraction : share of free device memory the plan may use (default
        0.6; the rest covers framework context, fragmentation and estimator
        error).
    """

    def __init__(
        self,
        backend: AbstractBackend,
        verbose: bool = True,
        hardware: Union[None, str, HardwareProfile] = None,
        memory_fraction: float = 0.6,
    ) -> None:
        if not 0.05 <= memory_fraction <= 1.0:
            raise ValueError("memory_fraction must be in [0.05, 1.0].")
        if isinstance(hardware, str):
            if hardware.lower() != "auto":
                raise ValueError("hardware must be None, 'auto' or a HardwareProfile.")
            hardware = detect_hardware(backend.name)
        elif hardware is not None and not isinstance(hardware, HardwareProfile):
            raise TypeError("hardware must be None, 'auto' or a HardwareProfile.")
        self.backend = backend
        self.verbose = verbose
        self.hardware: Optional[HardwareProfile] = hardware
        self.memory_fraction = memory_fraction

    def analyse(self, spec: ProblemSpec) -> RuntimeConfig:
        """
        Run the full heuristic pipeline and return a RuntimeConfig.

        Parameters
        ----------
        spec : ProblemSpec

        Returns
        -------
        RuntimeConfig (frozen)
        """
        pde_key = spec.pde_name.lower()
        if pde_key not in _PDE_META:
            warnings.warn(
                f"PDE '{spec.pde_name}' not in metadata registry. "
                "Using generic defaults. Use physresearch.register_pde(name, cls, "
                "meta=...) to register a custom PDE with its own metadata.",
                UserWarning,
            )
            meta = PDEMeta(
                name=pde_key, order=2, nonlinear=False,
                n_components=1, stiff=False,
                spectral_bias="mixed", recommended_arch="pinn",
            )
        else:
            meta = _PDE_META[pde_key]

        # _select_optimizer and _select_collocation (below) both use the
        # same full dimensionality convention: spatial dims plus the time
        # dimension when the problem is time-dependent.
        d  = spec.domain.spatial_dims + (1 if spec.domain.time_domain else 0)
        kappa = _estimate_stiffness_proxy(meta, spec.domain)

        opt_name, lr, wd = _select_optimizer(
            kappa, meta, d, spec.use_lbfgs_phase
        )
        n_coll  = _select_collocation(meta, spec.domain, spec.n_collocation)
        n_bc    = _select_bc_points(spec.domain, spec.n_bc_points, n_coll)
        arch    = _select_model_arch(spec, meta, self.backend)
        m_cfg   = _build_model_config(
            arch, meta, spec.domain, kappa, spec.field_shape, spec.pde_name,
        )
        weights = _build_loss_weights(meta, kappa)
        sched   = _build_scheduler(opt_name, spec.max_epochs, n_coll, kappa)
        dtype   = _select_dtype(meta, kappa, spec.backend_name)

        # RAR: activate for nonlinear or high-stiffness problems
        rar_enabled  = meta.nonlinear or kappa > 0.5
        # Literature default is a resample every ~2,000 iterations
        # (RAD / PINNacle RAR); keep shorter cadence only for short runs.
        rar_interval = max(100, min(2000, spec.max_epochs // 10))
        rar_fraction = 0.1 + 0.1 * kappa

        # Gradient clipping: use for high-stiffness
        grad_clip = 1.0 if kappa > 0.6 else None

        # JIT: use when backend supports it
        use_jit = self.backend.capabilities.supports_jit

        # The low-kappa branch of _select_optimizer now always routes
        # through Adam-main-loop + L-BFGS-fine-tune (see its comment) —
        # so use_lbfgs_phase must trigger there regardless of kappa, not
        # only above the 0.4 threshold, or that problem class never gets
        # any L-BFGS refinement at all.
        force_lbfgs_phase = opt_name == "adam" and kappa <= 0.6
        use_lbfgs_phase   = spec.use_lbfgs_phase and (kappa > 0.4 or force_lbfgs_phase)
        # L-BFGS returns NaN on wave, Gray-Scott, KS and NS in PINNacle;
        # skip the hand-off for those.
        if pde_key in _LBFGS_UNSAFE_PDES:
            use_lbfgs_phase = False

        loss_strategy = _select_loss_strategy(spec, arch, spec.backend_name)

        batch_size = min(n_coll, 4096)
        hw_fields: Dict[str, Any] = {}
        if self.hardware is not None:
            (dtype, m_cfg, n_coll, n_bc, batch_size, hw_fields) = self._plan_for_hardware(
                spec, meta, kappa, d, dtype, m_cfg, n_coll, n_bc, batch_size,
                use_lbfgs_phase,
            )

        t_cfg = TrainingConfig(
            optimizer_name   = opt_name,
            learning_rate    = lr,
            weight_decay     = wd,
            batch_size       = batch_size,
            n_collocation    = n_coll,
            n_bc_points      = n_bc,
            loss_weights     = weights,
            scheduler        = sched,
            use_lbfgs_phase  = use_lbfgs_phase,
            lbfgs_max_iter   = 500,
            rar_enabled      = rar_enabled,
            rar_interval     = rar_interval,
            rar_fraction     = rar_fraction,
            dtype            = dtype,
            grad_clip_norm   = grad_clip,
            use_jit          = use_jit,
            loss_strategy    = loss_strategy,
            loss_reweight_every = _select_reweight_every(spec.max_epochs),
            # Anchor on the PDE residual; Wang et al. smooth with EMA 0.9.
            grad_norm_target = "pde",
            grad_norm_ema    = 0.9 if loss_strategy == "grad_norm" else 0.0,
            data_loss_norm   = spec.data_loss_norm,
            operator_loss    = spec.operator_loss,
            gradient_combination = spec.gradient_combination,
            causal_chunks    = spec.causal_chunks,
            causal_tol       = spec.causal_tol,
            adaptive_sampling = spec.adaptive_sampling,
            **hw_fields,
        )

        cfg = RuntimeConfig(
            problem  = spec,
            model    = m_cfg,
            training = t_cfg,
            meta     = meta,
        )

        if self.verbose:
            self._print_summary(cfg, kappa)

        return cfg

    # ------------------------------------------------------------------
    # Adaptive refinement helpers (callable from Trainer)
    # ------------------------------------------------------------------

    def rar_resample(
        self,
        config: RuntimeConfig,
        model_fn: Callable,
        current_points: "Tensor",
        backend: AbstractBackend,
        residual: Optional[Callable] = None,
    ) -> "Tensor":
        """
        Residual-Adaptive Refinement (RAR):
        Evaluates the PDE residual over a candidate pool, ranks by magnitude,
        and replaces the bottom fraction of collocation points with the
        highest-residual candidates.

        Parameters
        ----------
        config         : current RuntimeConfig
        model_fn       : callable u(x) → u
        current_points : existing collocation point set
        backend        : active backend
        residual       : optional residual callable ``(model_fn, pts) -> r``
                         (typically the Trainer's own residual instance).
                         Used only when ``config.problem.pde_name`` is not
                         in ``PDE_REGISTRY``; registered names keep being
                         built via ``build_residual`` exactly as before.

        Returns
        -------
        Updated collocation points tensor
        """
        from physresearch.core.pde_residual import PDE_REGISTRY, build_residual

        domain   = config.problem.domain
        n        = config.training.n_collocation
        frac     = config.training.rar_fraction
        n_new    = int(n * frac)
        n_pool   = n_new * 10
        n_keep   = max(n - n_new, 1)
        strategy = getattr(config.training, "adaptive_sampling", "rar")
        if strategy == "rad":
            # RAD redraws the whole set, so the pool must be larger than the set.
            n_pool = max(n_pool, 2 * n)

        # Sample candidate pool uniformly, respecting the configured precision
        candidates = _uniform_sample(backend, domain, n_pool, dtype=config.training.dtype)

        if (
            residual is not None
            and config.problem.pde_name.strip().lower() not in PDE_REGISTRY
        ):
            res_fn = residual
        else:
            res_fn = build_residual(
                config.problem.pde_name,
                backend,
                **config.problem.extra_params,
            )

        def _residual_mag(pts: "Tensor") -> "Tensor":
            r = res_fn(model_fn, pts)
            return backend.mean(backend.square(r), axis=-1) \
                if len(r.shape) > 1 else backend.square(r)

        def _scored(pts: "Tensor") -> "Tensor":
            # Memory-planned (minibatched) runs must not evaluate every point
            # in one pass; residuals are per-point, so chunking is exact.
            bs = config.training.batch_size
            if not config.training.minibatch_collocation or pts.shape[0] <= bs:
                return _residual_mag(pts)
            return backend.concatenate(
                [_residual_mag(pts[i:i + bs]) for i in range(0, pts.shape[0], bs)], axis=0)

        with _no_grad_context(backend):
            cand_mag = _scored(candidates)
            # Score the existing collocation points too, so the lowest-
            # residual points are genuinely dropped, as documented.
            curr_mag = _scored(current_points)

        cand_np  = backend.to_numpy(candidates)
        curr_np  = backend.to_numpy(current_points)
        cand_mag_np = backend.to_numpy(cand_mag)
        curr_mag_np = backend.to_numpy(curr_mag)

        if strategy in ADAPTIVE_STRATEGIES:
            # RAD / RAR-D (Wu et al., 2023): residual-weighted *sampling* from the pool
            # instead of the deterministic top-k replacement below.
            new_np = adaptive_collocation(
                strategy, curr_np, curr_mag_np, cand_np, cand_mag_np,
                n_new=n_new,
                k=float(getattr(config.training, "rad_k", 2.0)),
                c=float(getattr(config.training, "rad_c", 0.0)),
                budget=n,
            )
            return backend.tensor(new_np)

        top_cand_idx = cand_mag_np.argsort()[::-1][:n_new]
        top_curr_idx = curr_mag_np.argsort()[::-1][:n_keep]

        new_pts  = backend.tensor(cand_np[top_cand_idx])
        kept_pts = backend.tensor(curr_np[top_curr_idx])
        return backend.concatenate([kept_pts, new_pts], axis=0)

    # ------------------------------------------------------------------
    # Learning-rate schedule evaluation
    # ------------------------------------------------------------------

    def lr_at_step(self, config: RuntimeConfig, step: int) -> float:
        """Compute the scheduled learning rate at ``step``."""
        s    = config.training.scheduler
        base = config.training.learning_rate

        if s.name == "none":
            return base

        # Linear warm-up
        if step < s.warmup_steps:
            return base * (step + 1) / (s.warmup_steps + 1)

        step_after = step - s.warmup_steps
        total      = s.decay_steps - s.warmup_steps

        if s.name == "cosine":
            t   = min(step_after / max(total, 1), 1.0)
            lr  = s.min_lr + 0.5 * (base - s.min_lr) * (1.0 + math.cos(math.pi * t))
            return float(lr)

        if s.name == "step":
            n_decays = step_after // s.step_size
            return max(base * (s.gamma ** n_decays), s.min_lr)

        if s.name == "exponential":
            return max(base * math.exp(-s.gamma * step_after), s.min_lr)

        return base

    # ------------------------------------------------------------------
    # Hardware planning
    # ------------------------------------------------------------------

    def _plan_for_hardware(
        self,
        spec: ProblemSpec,
        meta: PDEMeta,
        kappa: float,
        n_input: int,
        dtype: str,
        m_cfg: ModelConfig,
        n_coll: int,
        n_bc: int,
        batch_size: int,
        use_lbfgs: bool,
    ) -> Tuple[str, ModelConfig, int, int, int, Dict[str, Any]]:
        """Apply device-specific constraints to a hardware-blind plan."""
        hw = self.hardware
        assert hw is not None
        notes: List[str] = []
        dev = hw.device_for(self.backend.default_device())

        # Device advice: the backend is already bound to a device, so the
        # optimizer can only plan for it, but it can say when a better one exists.
        best = hw.best_device()
        if dev.kind == "cpu" and best.is_accelerator:
            notes.append(
                f"backend runs on CPU but {best.id} ({best.name}) is available; create the "
                f"backend with get_backend('{hw.backend}', device='auto') to use it."
            )

        # Precision first: it changes bytes per element.
        dtype, allow_tf32, p_notes = _plan_precision(dtype, dev, kappa, spec.target_loss)
        notes += p_notes

        # Memory fit.
        budget = hw.memory_budget(dev, self.memory_fraction)
        estimate: Optional[int] = None
        minibatch = False
        if budget is None:
            notes.append(f"memory of {dev.id} is unknown; training size was not fitted to it.")
            estimate = _estimate_training_bytes(
                m_cfg, meta, n_input, n_coll, dtype, use_lbfgs, batch_size)
        else:
            n_user = spec.n_collocation is not None
            # Eager backends can minibatch collocation points (Trainer honours
            # TrainingConfig.minibatch_collocation); JAX compiles a fixed
            # full-batch step, so there the point count itself must shrink.
            minibatch_ok = self.backend.name in ("torch", "tensorflow", "paddle")
            m_cfg, n_new, batch_size, estimate, minibatch, fit_notes = _fit_memory(
                m_cfg, meta, n_input, n_coll, batch_size, dtype, use_lbfgs,
                budget, n_user, minibatch_ok,
            )
            notes += fit_notes
            if n_new != n_coll:
                n_coll = n_new
                if spec.n_bc_points is None:
                    n_bc = _select_bc_points(spec.domain, None, n_coll)
            if m_cfg.arch != "fno" and not minibatch:
                batch_size = min(n_coll, 4096)

        if dtype == "float64":
            notes.append(
                "float64 plan: call physresearch.apply_precision(backend, 'float64') before building "
                "the model and points (JAX also needs x64), or tensors stay float32.")
        threads = hw.cpu_cores if dev.kind == "cpu" else None
        return dtype, m_cfg, n_coll, n_bc, batch_size, dict(
            device=dev.id,
            allow_tf32=allow_tf32,
            num_threads=threads,
            estimated_memory_bytes=estimate,
            memory_budget_bytes=budget,
            hardware_notes=tuple(notes),
            minibatch_collocation=minibatch,
        )

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _print_summary(self, cfg: RuntimeConfig, kappa: float) -> None:
        t = cfg.training
        m = cfg.model
        print(
            f"\n{'='*60}\n"
            f"  PhysResearch AutoOptimizer — {cfg.meta.name.upper()}\n"
            f"{'='*60}\n"
            f"  Stiffness proxy κ        : {kappa:.3f}\n"
            f"  Architecture             : {m.arch.upper()}\n"
            f"  Layer sizes              : {m.layer_sizes}\n"
            f"  Activation               : {m.activation}\n"
            f"  Residual connections     : {m.use_residual}\n"
            f"  Optimizer                : {t.optimizer_name}  lr={t.learning_rate:.2e}\n"
            f"  Scheduler                : {t.scheduler.name}\n"
            f"  Collocation pts          : {t.n_collocation}\n"
            f"  Boundary pts             : {t.n_bc_points}\n"
            f"  Loss weights             : {t.loss_weights}\n"
            f"  Loss strategy            : {t.loss_strategy}"
            f"  (every {t.loss_reweight_every} steps)\n"
            f"  RAR enabled              : {t.rar_enabled}  (interval={t.rar_interval})\n"
            f"  L-BFGS phase             : {t.use_lbfgs_phase}\n"
            f"  Precision                : {t.dtype}\n"
            f"  JIT                      : {t.use_jit}\n"
            f"{self._hardware_summary(t)}"
            f"{'='*60}\n"
        )

    @staticmethod
    def _hardware_summary(t: "TrainingConfig") -> str:
        if t.device is None:
            return ""
        gib = 1024 ** 3
        est = ("?" if t.estimated_memory_bytes is None
               else f"{t.estimated_memory_bytes / gib:.2f} GiB")
        bud = ("unknown" if t.memory_budget_bytes is None
               else f"{t.memory_budget_bytes / gib:.2f} GiB")
        out = (
            f"  Hardware                 : device={t.device}  threads={t.num_threads}"
            f"  tf32={t.allow_tf32}\n"
            f"  Memory (est. / budget)   : {est} / {bud}\n"
            f"  Collocation minibatching : {t.minibatch_collocation}"
            f"{f'  (batch={t.batch_size})' if t.minibatch_collocation else ''}\n"
        )
        for n in t.hardware_notes:
            out += f"    - {n}\n"
        return out


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _uniform_sample(
    backend: AbstractBackend,
    domain: "DomainSpec",
    n: int,
    dtype: str = "float32",
) -> "Tensor":
    """Sample n points uniformly from the spatial-temporal domain.

    ``dtype`` should match ``TrainingConfig.dtype``; previously this always
    cast to float32 regardless of the caller's precision, silently
    discarding the float64 recommendation AutoOptimizer makes for stiff
    problems and reintroducing precision loss exactly where it was meant
    to be avoided.

    If ``domain.geometry`` is set, spatial points are drawn from the true
    shape via rejection sampling (``Geometry.sample_interior``) instead of
    the bounding box, so arbitrary (CSG / custom / mesh) domains are
    respected everywhere this helper is used — collocation sampling and
    RAR candidate pools alike.
    """
    import numpy as np
    np_dtype = np.float64 if dtype == "float64" else np.float32

    if domain.geometry is not None:
        spatial = domain.geometry.sample_interior(n).astype(np_dtype)
        cols = [spatial]
    else:
        cols = []
        for lo, hi in domain.bounds:
            cols.append(np.random.uniform(lo, hi, (n, 1)).astype(np_dtype))
        cols = [np.concatenate(cols, axis=1)] if len(cols) > 1 else cols

    if domain.time_domain is not None:
        t0, T = domain.time_domain
        n_have = cols[0].shape[0]
        t_col = np.random.uniform(t0, T, (n_have, 1)).astype(np_dtype)
        pts = np.concatenate([cols[0], t_col], axis=1)
    else:
        pts = cols[0]
    return backend.tensor(pts)


def _no_grad_context(backend: AbstractBackend):
    """Context manager that disables gradient tracking where supported."""
    if backend.name == "torch":
        import torch
        return torch.no_grad()
    if backend.name in ("paddle", "paddlepaddle"):
        import paddle
        return paddle.no_grad()

    class _NullCtx:
        def __enter__(self): return self
        def __exit__(self, *_): pass

    return _NullCtx()


__all__ = [
    "PDEMeta",
    "DomainSpec",
    "ProblemSpec",
    "RuntimeConfig",
    "ModelConfig",
    "TrainingConfig",
    "SchedulerConfig",
    "AutoOptimizer",
    "PDE_META_DEFAULTS",
    "get_pde_meta",
    "register_pde_meta",
    "unregister_pde_meta",
]