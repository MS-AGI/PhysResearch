"""Time: bootstrap line fit."""
from _bench import example, main

if __name__ == "__main__":
    main("uq-bootstrap", "numpy", 2000, lambda n: example("uq_bootstrap_line").run(n))