r"""Linearized gravitational waves in tensor notation, trained as a PINN.

Vacuum linearized gravity in the transverse-traceless (Lorenz) gauge is written with abstract
indices on a symmetric ``h_{mu nu}``: the wave equation, the gauge condition and tracelessness.
PhysAI packs the symmetric tensor into its 10 independent channels and prunes duplicate components.
A plane wave along z (plus and cross polarisations) is the reference solution.

Needs Cadabra (``pip install "physai[field-theory]"``).
Run:  python examples/gravitational_waves_tensor.py [--backend torch|jax|tensorflow|paddle]
"""
import argparse

import numpy as np

from _common import MAX_EPOCHS, TARGET_LOSS, auto_setup, pinn_from_config, rel_l2, report_result, uniform_points
from physai import CadabraTensorContext, register_tensor_latex_pde
from physai.core.auto_optimizer import DomainSpec, ProblemSpec
from physai.core.pde_residual import build_residual
from physai.trainer import Trainer

OMEGA, PLUS, CROSS, T_END = np.pi, 1.0, 0.5, 1.0
BOX = [(-1.0, 1.0)] * 3
# packed channels of the symmetric h_{mu nu}: tt tx ty tz xx xy xz yy yz zz
XX, XY, YY = 4, 5, 7


def exact(points):
    """h_+ = h_xx = -h_yy and h_x = h_xy, travelling along +z; points are (x, y, z, t)."""
    phase = OMEGA * (points[:, 3] - points[:, 2])
    h = np.zeros((len(points), 10), dtype=points.dtype)
    h[:, XX], h[:, YY], h[:, XY] = PLUS * np.cos(phase), -PLUS * np.cos(phase), CROSS * np.sin(phase)
    return h


def spatial_boundary_points(rng, per_face, dtype):
    """Sample points on all 6 spatial faces of BOX over t in [0, T_END]."""
    faces = []
    for axis, (lo, hi) in enumerate(BOX):
        for bound in (lo, hi):
            bounds = list(BOX) + [(0.0, T_END)]
            bounds[axis] = (bound, bound)
            faces.append(uniform_points(rng, bounds, per_face, dtype))
    return np.concatenate(faces, axis=0)


def register():
    ctx = CadabraTensorContext()
    ctx.add_index_space("st", 4, metric_name="g", coordinates=("t", "x", "y", "z"),
                        signature=(-1, 1, 1, 1), metric_components=np.diag([-1.0, 1.0, 1.0, 1.0]))
    ctx.add_tensor("h", (("st", "down"), ("st", "down")), symmetry="symmetric")
    for label in ("mu", "nu", "alpha", "beta"):  # lets \partial_{\alpha}, \partial_{\beta} resolve to "st"
        ctx.index(label, "st")
    register_tensor_latex_pde(
        "gw_tt",
        [r"g^{\alpha \beta} \partial_{\alpha}\partial_{\beta} h_{\mu \nu} = 0",  # wave equation
         r"g^{\alpha \mu} \partial_{\alpha} h_{\mu \nu} = 0",                   # Lorenz gauge
         r"g^{\mu \nu} h_{\mu \nu} = 0"],                                       # traceless
        context=ctx, time_coordinate="t",  # solver points are (x, y, z, t)
        overwrite=True,
    )


def run(steps=MAX_EPOCHS, backend_name="torch", target=TARGET_LOSS):
    register()
    domain = DomainSpec(spatial_dims=3, bounds=BOX, time_domain=(0.0, T_END))
    spec = ProblemSpec(pde_name="gw_tt", model_arch="pinn", domain=domain, backend_name=backend_name,
                       n_collocation=4096, n_bc_points=768, max_epochs=steps, target_loss=target)
    backend, config, dtype = auto_setup(spec, backend_name)
    backend.seed(0)
    model = pinn_from_config(backend, config)
    rng = np.random.default_rng(0)
    coll = uniform_points(rng, BOX + [(0.0, T_END)], config.training.n_collocation, dtype)
    # Time slices at t = 0 and t = T_END plus spatial boundary faces x, y, z = +/-1.
    slices = {t: uniform_points(rng, BOX + [(t, t)], 512, dtype) for t in (0.0, T_END)}
    bc_pts = spatial_boundary_points(rng, per_face=128, dtype=dtype)
    trainer = Trainer(
        backend, config, model, build_residual("gw_tt", backend), collocation_points=backend.tensor(coll),
        bc_points=backend.tensor(bc_pts), bc_values=backend.tensor(exact(bc_pts)),
        ic_points=backend.tensor(slices[0.0]), ic_values=backend.tensor(exact(slices[0.0])),
        data_points=backend.tensor(slices[T_END]), data_values=backend.tensor(exact(slices[T_END])),
        log_every=500,
    )
    history = trainer.train()
    held_out = uniform_points(np.random.default_rng(1), BOX + [(0.0, T_END)], 2000, dtype)
    prediction = np.asarray(backend.to_numpy(model.model_fn(backend.tensor(held_out))))
    return float(history.total_loss[-1]), rel_l2(prediction, exact(held_out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--backend", default="torch", choices=("torch", "jax", "tensorflow", "paddle"))
    final_loss, err = run(backend_name=parser.parse_args().backend)
    print(f"final loss {final_loss:.3e}; held-out relative L2 error of h_mu_nu: {err:.3e}")
    report_result(final_loss, err)