"""Time DeepONet operator learning."""
from _bench import example, main

if __name__ == "__main__":
    main("DeepONet-antiderivative", "torch", 3500,
         lambda n, backend: dict(zip(("loss", "rel_l2"), example("deeponet_antiderivative").run(n, backend))))