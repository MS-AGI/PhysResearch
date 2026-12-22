"""Time PINN training of the electrostatic Maxwell system."""
from _bench import example, main

if __name__ == "__main__":
    main("Maxwell-electrostatic-PINN", "torch", 3500,
         lambda n, backend: dict(zip(("loss", "rel_l2"), example("maxwell_electrostatic").run(n, backend))))