"""Time GNN graph construction (NumPy). ``--steps`` sets the number of builds."""
import numpy as np

from _bench import main
from physresearch import edge_features_from_coords, knn_graph

N_NODES, K = 2000, 8


def run(builds):
    coords = np.random.default_rng(0).uniform(size=(N_NODES, 3))
    for _ in range(builds):
        edges = knn_graph(coords, k=K)
        edge_features_from_coords(coords, edges)
    return {"nodes": N_NODES, "edges": edges.shape[1]}


if __name__ == "__main__":
    main("kNN-graph-build", "numpy", 20, run)