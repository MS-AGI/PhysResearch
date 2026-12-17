"""
physai/models/__init__.py
"""
from .pinn import PINN, build_pinn, FourierEmbedding, DirichletConstraint, OutputScaler
from .fno  import FNO,  build_fno,  FNOLayer, SpectralConv, ComplexWeight
from .deeponet import DeepONet, build_deeponet
from .deeponet import DeepONet, build_deeponet
from .spectral_element import (
    TensorCPMath, DynamicLossBalancer, USENOCPModule, build_separable_linear_operator,
)
from .spectralpinn import USENOPINNTrainer, build_spectral_element_trainer
from .hnn import HNN, build_hnn, pack_field_phase_space, unpack_field_phase_space
from .lnn import (
    LNN, build_lnn, LagrangianFieldNetwork, LagrangianFieldResidual, build_field_lnn,
)
from .sympnet import SympNet, SympNetTrainer, build_sympnet
from .gnn import (
    GNN, GNNTrainer, build_gnn, knn_graph, edge_features_from_coords, graph_laplacian,
)
from .deep_ritz import (
    DeepRitz, DeepRitzTrainer, build_deep_ritz, field_jacobian, poisson_energy_density,
)

__all__ = [
    "PINN", "build_pinn", "FourierEmbedding", "DirichletConstraint", "OutputScaler",
    "FNO",  "build_fno",  "FNOLayer", "SpectralConv", "ComplexWeight", "DeepONet", "build_deeponet",
    "DeepONet", "build_deeponet",
    "TensorCPMath", "DynamicLossBalancer", "USENOCPModule", "build_separable_linear_operator",
    "USENOPINNTrainer", "build_spectral_element_trainer",
    "HNN", "build_hnn", "pack_field_phase_space", "unpack_field_phase_space",
    "LNN", "build_lnn",
    "LagrangianFieldNetwork", "LagrangianFieldResidual", "build_field_lnn",
    "SympNet", "SympNetTrainer", "build_sympnet",
    "GNN", "GNNTrainer", "build_gnn", "knn_graph",
    "edge_features_from_coords", "graph_laplacian",
    "DeepRitz", "DeepRitzTrainer", "build_deep_ritz", "field_jacobian",
    "poisson_energy_density",
]