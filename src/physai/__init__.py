from .models.pinn import *
from .models.fno import *
from .models.deeponet import *
from .models.spectral_element import *
from .models.spectralpinn import *
from .models.hnn import *
from .models.lnn import *
from .models.sympnet import *
from .models.gnn import *
from .models.deep_ritz import *
from .solvers import *
from .integro import *
from .core.losses import *
from .core.auto_optimizer import *
from .core.pde_residual import *
from .core.inverse import *
from .core.latex_pde import *
from .core.tensor_calculus import *
from .trainer import *
from .visualization import *
from .visualization_nd import *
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
from .geometry import *
from .utils import *
from .hardware import (
    DeviceInfo,
    HardwareProfile,
    detect_hardware,
    calibrate_hardware,
    recommended_device,
    apply_runtime_settings,
    apply_precision,
)
from .simulator import *

# Non-blocking check for optional classical solver dependencies.
# Never raises, never prompts/installs anything in CI/headless/cloud contexts —
# see physai/solver_setup.py for the full policy.
from .solver_setup import notify_solver_status as _notify_solver_status

from .setup_notice import notify_setup_status as _notify_setup_status

# An empty install gets the "choose at least one" notice; otherwise the usual
# solver notice. Both stay silent outside interactive/verbose sessions.
if not _notify_setup_status():
    _notify_solver_status()
del _notify_solver_status, _notify_setup_status