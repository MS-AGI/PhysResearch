"""Time: polytrope and thin film."""
from _bench import example, main

if __name__ == "__main__":
    main("domains-star-optics", "numpy", 3, lambda n: example("domains_star_optics").run(n))