"""Time PINN training on the 2-D Poisson problem."""
from _bench import example, main

if __name__ == "__main__":
    main("Poisson-2D-PINN", "torch", 3500,
         lambda n, backend: dict(zip(("loss", "rel_l2"), example("poisson_2d").run(n, backend))))