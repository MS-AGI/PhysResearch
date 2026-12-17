"""Learn diffusion on a point cloud with a graph neural network.

Run:  python examples/gnn_graph_diffusion.py [--backend torch|jax|tensorflow|paddle]
"""
import argparse

import numpy as np

from _common import rel_l2, report_result
from physai import GNNTrainer, build_gnn, knn_graph
from physai.backends import get_backend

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
    return float(mse), rel_l2(pred, traj[-1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="torch", choices=("torch", "jax", "tensorflow", "paddle"))
    mse, err = run(backend_name=parser.parse_args().backend)
    print(f"held-out rollout MSE: {mse:.3e}, relative L2 error: {err:.3e}")
    report_result(mse, err)