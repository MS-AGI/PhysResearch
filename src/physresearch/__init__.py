"""PhysResearch: neural and classical solvers, equation discovery, simulation and verification.

The flat ``physresearch.*`` namespace holds only the essentials: the model builders, the solver
entry points, the training stack (``AutoOptimizer`` / ``Trainer``), the PDE-residual registry
and LaTeX/tensor front-ends, inverse problems, geometry, plotting, utilities and the
simulator.

Everything else lives in a sub-package namespace and is *not* star-exported, because those
modules define many short, generic names that would collide with each other and with the core
API (``simulate``, ``slash``, ``total``, ``curl``, ``natural`` ...)::

    physresearch.core        # every PDE residual class, all loss kernels, discovery internals
    physresearch.domains     # quantum, statsmech, qft, optics, ...   (lazy)
    physresearch.units       # Quantity, constants, dimensional analysis
    physresearch.verification  # conservation, constraints, symmetry checks
    physresearch.experiment  # experimental data: readers, preprocessing, signals, fitting, design
    physresearch.uq          # uncertainty quantification: Fisher, profile likelihood, bootstrap, MCMC, propagation
    physresearch.numerics    # stiff steppers, FEM, shock capturing, continuation, asymptotics, adjoint design
    physresearch.integro     # integro-differential equations
    physresearch.models / physresearch.solvers / physresearch.backends / physresearch.dashboard
"""
from importlib.metadata import PackageNotFoundError as _PackageNotFoundError, version as _version

try:
    __version__ = _version("physresearch")
except _PackageNotFoundError:  # running from a source tree that was never installed
    __version__ = "unknown"
del _PackageNotFoundError, _version

# -- models: builders and trainers only (layers/helpers stay in physresearch.models) -------------
from .models import (
    PINN, build_pinn,
    FNO, build_fno,
    DeepONet, build_deeponet,
    USENOPINNTrainer, build_spectral_element_trainer,
    HNN, build_hnn,
    LNN, build_lnn, LagrangianFieldNetwork, LagrangianFieldResidual, build_field_lnn,
    SympNet, SympNetTrainer, build_sympnet,
    GNN, GNNTrainer, build_gnn, knn_graph, edge_features_from_coords, graph_laplacian,
    DeepRitz, DeepRitzTrainer, build_deep_ritz,
)

# -- classical / auto solvers --------------------------------------------------------------
from .solvers import (
    Solver, autosolve, AutoSolver, AutoSolverConfig, AutoSolverOptimizer,
    register_solver, register_equation_solver,
)

# -- core: configuration, residual registry, LaTeX/tensor input, inverse, discovery --------
# Individual residual classes (PoissonResidual, HeatResidual, ...) and the loss kernels are
# reached through ``physresearch.core`` / ``physresearch.core.losses``.
from .core import (
    AutoOptimizer, ProblemSpec, DomainSpec, RuntimeConfig, ModelConfig, TrainingConfig,
    SchedulerConfig, PDEMeta,
    PDEResidual, MixedResidual, PDE_REGISTRY, build_residual, register_pde, unregister_pde,
    register_pde_meta,
    LatexPDEResidual, build_latex_residual, register_latex_pde,
    CadabraTensorContext, build_tensor_latex_residual, register_tensor_latex_pde,
    TrainableCoefficient, TrainableField, CoefficientSet, InverseResidual,
    WeightedLossComposite,
    discover_ode, discover_pde,
)

# -- top-level modules (each defines a curated __all__) ------------------------------------
from .trainer import *
from .visualization import *
from .visualization_nd import *
from .geometry import *
from .utils import *
from .simulator import *

from .chat_setup import set_chat_enabled, reset_chat_consent, ensure_chat_consent
from .solver_setup import (
    install_solver_dependencies,
    missing_solver_dependencies,
    is_dedalus_installed,
    set_solver_notice_enabled,
    reset_solver_notice,
    install_dedalus,
    set_dedalus_notice_enabled,
    reset_dedalus_notice,
)
from .hardware import (
    DeviceInfo,
    HardwareProfile,
    detect_hardware,
    calibrate_hardware,
    recommended_device,
    apply_runtime_settings,
    apply_precision,
)

# -- sub-package namespaces (never star-exported) ------------------------------------------
from . import domains, experiment, integro, numerics, units, uq, verification

# Non-blocking check for optional classical solver dependencies.
# Never raises, never prompts/installs anything in CI/headless/cloud contexts —
# see physresearch/solver_setup.py for the full policy.
from .solver_setup import notify_solver_status as _notify_solver_status

from .setup_notice import notify_setup_status as _notify_setup_status

# An empty install gets the "choose at least one" notice; otherwise the usual
# solver notice. Both stay silent outside interactive/verbose sessions.
if not _notify_setup_status():
    _notify_solver_status()
del _notify_solver_status, _notify_setup_status