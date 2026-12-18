"""Time PINN training of linearized gravitational waves written in tensor notation (needs Cadabra)."""
from _bench import example, main

if __name__ == "__main__":
    main("gravitational-waves", "torch", 3500,
         lambda n, backend: dict(zip(("loss", "rel_l2"),
                                     example("gravitational_waves_tensor").run(n, backend, target=-1.0))))
