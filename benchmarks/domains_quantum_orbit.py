"""Time: quantum spins and kepler orbit."""
from _bench import example, main

if __name__ == "__main__":
    main("domains-quantum-orbit", "numpy", 20000, lambda n: example("domains_quantum_orbit").run(n))