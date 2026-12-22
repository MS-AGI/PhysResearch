"""Time: periodogram of uneven samples."""
from _bench import example, main

if __name__ == "__main__":
    main("experiment-periodogram", "numpy", 20, lambda n: example("experiment_periodogram").run(n))