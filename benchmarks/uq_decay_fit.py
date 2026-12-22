"""Time: uncertainty of a decay fit."""
from _bench import example, main

if __name__ == "__main__":
    main("uq-decay", "numpy", 4000, lambda n: example("uq_decay_fit").run(n))