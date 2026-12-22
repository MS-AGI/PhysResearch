"""Time PINN training of the built-in TM Maxwell system."""
from _bench import example, main

if __name__ == "__main__":
    main("Maxwell-TM-cavity-PINN", "torch", 3500,
         lambda n, backend: dict(zip(("loss", "rel_l2"), example("maxwell_cavity_tm").run(n, backend))))