"""Time GNN training on graph diffusion."""
from _bench import example, main

if __name__ == "__main__":
    # one "step" here is one epoch
    main("GNN-graph-diffusion", "torch", 200,
         lambda n, backend: dict(zip(("mse", "rel_l2"), example("gnn_graph_diffusion").run(n, backend))))