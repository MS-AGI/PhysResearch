"""Time: 2-d ising monte carlo."""
from _bench import example, main

if __name__ == "__main__":
    main("domains-ising", "numpy", 5000, lambda n: example("domains_ising").run(n))