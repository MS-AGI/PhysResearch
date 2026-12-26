"""Learn diffusion on a point cloud with a graph neural network.

Run:  python examples/gnn_graph_diffusion.py [--backend torch|jax|tensorflow|paddle]

Plots are saved to example_outputs/gnn_graph_diffusion/.
"""
import json
from pathlib import Path
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
import argparse

import numpy as np

from physresearch.visualization import plot_loss_history
from physresearch.visualization_nd import animate_nd_field
from physresearch import GNNTrainer, build_gnn, knn_graph
from physresearch.backends import get_backend

OUT_DIR = Path("example_outputs") / "gnn_graph_diffusion"  # where the plots are written


def rel_l2(prediction, exact):
    prediction, exact = np.asarray(prediction, float), np.asarray(exact, float)
    return float(np.linalg.norm(prediction - exact) / (np.linalg.norm(exact) + 1e-300))


def report_result(loss, rel_err=None, **extra):
    """Print the one machine-readable line that the CI summary parses."""
    record = {"loss": float(loss), "rel_err": None if rel_err is None else float(rel_err)}
    record.update({key: float(value) for key, value in extra.items()})
    print("PHYSRESEARCH_RESULT " + json.dumps(record), flush=True)


def save_figure(fig, name):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / name, dpi=150, bbox_inches="tight")
    plt.close(fig)

DT, N_NODES, N_TIMES = 0.05, 64, 11


def make_data(n_traj=33, seed=0):
    """Explicit-Euler trajectories of du/dt = L u, shape [n_traj, T, N, 1]."""
    rng = np.random.default_rng(seed)
    coords = rng.uniform(0, 1, (N_NODES, 2))
    edges = knn_graph(coords, k=6)
    send, recv = edges
    u = np.sin(2 * np.pi * (coords @ rng.normal(size=(2, n_traj)))).T  # [n_traj, N]
    frames = [u]
    for _ in range(N_TIMES - 1):
        lap = np.zeros_like(u)
        np.add.at(lap, (slice(None), recv), u[:, send] - u[:, recv])
        u = u + DT * lap
        frames.append(u)
    return edges, np.stack(frames, axis=1)[..., None].astype(np.float32)


def run(epochs=200, backend_name="torch"):
    backend = get_backend(backend_name)
    backend.seed(0)
    edges, traj = make_data()
    model = build_gnn(backend, 1, 1, edge_index=edges, predict_delta=True, seed=0)
    trainer = GNNTrainer(model, trajectories=traj[:-1], rollout_steps=3, batch_size=32)
    trainer.train(epochs=epochs)
    pred = trainer.rollout(traj[-1, 0], N_TIMES - 1)
    mse = np.mean((pred - traj[-1]) ** 2)
    save_figure(plot_loss_history(trainer.history)[0], "loss.png")
    # Interpolate node values onto a grid so the diffusion can be animated.
    coords = np.random.default_rng(0).uniform(0, 1, (N_NODES, 2))  # same points as make_data()
    axis = np.linspace(0.0, 1.0, 60)
    gx, gy = np.meshgrid(axis, axis)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for label, values in (("prediction", pred), ("exact", traj[-1])):
        frames = []
        for frame in values[..., 0]:
            linear = griddata(coords, frame, (gx, gy), method="linear")
            nearest = griddata(coords, frame, (gx, gy), method="nearest")
            frames.append(np.where(np.isnan(linear), nearest, linear))
        animate_nd_field(np.stack(frames), keep_axes=(1, 2), sweep_axis=0,
                         axis_names=("t", "y", "x"), coords=(DT * np.arange(N_TIMES), axis, axis),
                         title=f"Graph diffusion, {label}", fps=5,
                         save_path=str(OUT_DIR / f"diffusion_{label}.gif"))
    plt.close("all")
    return float(mse), rel_l2(pred, traj[-1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="torch", choices=("torch", "jax", "tensorflow", "paddle"))
    mse, err = run(backend_name=parser.parse_args().backend)
    print(f"held-out rollout MSE: {mse:.3e}, relative L2 error: {err:.3e}")
    report_result(mse, err)
