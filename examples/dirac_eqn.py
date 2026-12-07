from physai.backends import get_backend
from physai.core.auto_optimizer import AutoOptimizer, DomainSpec, ProblemSpec
from physai.models import build_pinn
from physai.core.pde_residual import build_residual
from physai.trainer import Trainer

backend = get_backend("torch")
domain = DomainSpec(spatial_dims=3, time_domain=(0.0, 1.0), bounds=[(-1.0, 1.0)] * 3)
spec = ProblemSpec(
    pde_name="dirac",
    domain=domain,
    model_arch="auto",
    backend_name="torch",
    max_epochs=1000,
    target_loss=1e-4,
    )
config = AutoOptimizer(backend).analyse(spec)
model = build_pinn(backend, n_input=4, n_output=4)
residual = build_residual("dirac", backend, diff_mode="forward")
trainer = Trainer(backend, config, model, residual, live_dashboard=True)
history = trainer.train()
