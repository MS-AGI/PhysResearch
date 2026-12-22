"""Time: experiment peak fitting."""
from _bench import example, main

if __name__ == "__main__":
    main("experiment-peaks", "numpy", 5, lambda n: example("experiment_peak_fit").run(n))