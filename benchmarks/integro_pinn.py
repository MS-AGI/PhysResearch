"""Time PINN training on a Volterra integro-differential equation."""
from _bench import example, main

if __name__ == "__main__":
    main("Volterra-IDE-PINN", "torch", 3500,
         lambda n, backend: dict(zip(("loss", "rel_l2"), example("volterra_integro_differential").run(n, backend))))