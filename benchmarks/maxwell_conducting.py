"""Time PINN training of 1-D Maxwell with conductivity."""
from _bench import example, main

if __name__ == "__main__":
    main("Maxwell-conducting-1D-PINN", "torch", 8000,
         lambda n, backend: dict(zip(("loss", "rel_l2"), example("maxwell_conducting_1d").run(n, backend))))