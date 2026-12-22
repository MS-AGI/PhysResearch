"""Time: units and dimensionless numbers."""
from _bench import example, main

if __name__ == "__main__":
    main("units-pipe", "numpy", 200, lambda n: example("units_pipe_flow").run(n))