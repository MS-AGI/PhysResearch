# Domain toolkits

Besides the equation registry and the neural solvers, PhysResearch ships a set of
self-contained domain toolkits in `physresearch.domains`. They cover problems that
are not a single PDE residual: spin chains and circuits, Feynman-diagram
building blocks, lattice Monte Carlo, band topology, relativistic fluids,
stellar structure and more.

All of them use **NumPy and SciPy only**. No tensor backend (PyTorch, JAX,
TensorFlow, Paddle) is needed, and nothing is imported until you ask for it:

```python
from physresearch.domains import quantum, condensed, statsmech   # one import per area
```

`import physresearch` does not load them. Each module documents its own unit
convention at the top (natural units, `k_B = 1`, `G = c = 1`, and so on); read
that line before comparing a number with a reference.

These toolkits are classical, validated reference implementations. They are the
independent answer you compare a trained network with, a source of training
data, or a way to answer a question with no network at all. See
[Validating a solution](guide_val.md) for how they fit into a check.

## What is in each module

| Module | Covers |
| --- | --- |
| `angular_momentum` | Clebsch-Gordan, Wigner 3j/6j/9j and Racah W coefficients (exact arithmetic, Condon-Shortley phases), Wigner D matrices, spherical and spin-weighted harmonics, tensor operators, multipole expansions, spinors and spin-coherent states |
| `eigenvalues` | Schrodinger, Helmholtz and waveguide modes on any geometry, band structures, linear stability, dispersion relations, scattering, quasi-normal modes |
| `spectral` | Chebyshev, Fourier and DVR discretisations, Sturm-Liouville problems, densities of states, level statistics |
| `eqs_from_tfposa` | Euler-Lagrange equations from an action, Noether currents, stress-energy, variational integrators |
| `quantum` | Spin and many-body operators, exact diagonalisation, density matrices, partial trace, entropies, Lindblad master equation, a state-vector circuit simulator, Hamiltonian simulation, matrix product states with two-site DMRG, variational Monte Carlo with an RBM wave function |
| `qft` | Dirac algebra in several representations, spinors and polarisations, spinor-helicity, tree amplitudes (explicit spinors and closed forms), one-loop functions and running couplings in MS-bar, gauge-group generators, SU(2) lattice gauge theory |
| `particle` | Relativistic kinematics, phase space (including `rambo`), cross sections, Dirac traces for spin-summed amplitudes, lattice phi^4 and 2-D compact U(1) |
| `statsmech` | Ising, Potts, XY and Heisenberg lattices (Metropolis, Wolff, parallel tempering), autocorrelation and error analysis, Binder cumulant and finite-size scaling, free-energy estimators, exact 2-D Ising (Onsager) results |
| `stochastic` | Euler-Maruyama and Milstein SDE integrators, Langevin dynamics, a conservative Fokker-Planck solver, Kramers rate, first-passage times, multilevel splitting |
| `condensed` | Tight-binding Bloch Hamiltonians, ready-made chain, SSH, graphene, Haldane and QWZ models, Berry curvature, Chern number, Zak phase, Kronig-Penney, plane-wave and photonic-crystal bands |
| `optics` | ABCD matrices, Gaussian beams, angular-spectrum and Fresnel/Fraunhofer propagation, thin-film transfer matrices, Jones and Mueller calculus |
| `fluids_plasma` | 1-D compressible Euler with HLLC and the exact Riemann solution, 1-D ideal MHD, 1D-1V Vlasov-Poisson, periodic 2-D Navier-Stokes with turbulence diagnostics, special-relativistic hydrodynamics |
| `nbody` | Symplectic integrators (Verlet, Yoshida, Forest-Ruth), gravity, exact Kepler orbits, the restricted three-body problem, Lennard-Jones molecular dynamics, 1-D particle-in-cell |
| `cosmology` | FRW background and growth factor, collisionless Boltzmann hierarchy, Lane-Emden and TOV stellar structure, geodesics of any metric, Schwarzschild and Kerr helpers |

Relativistic MHD is not implemented. Each module lists its public functions in
`__all__`; the docstrings are the reference.

## Examples

A topological phase, found from the band structure. The Haldane model has
Chern number plus or minus one while the sublattice mass is small:

```python
import numpy as np
from physresearch.domains import condensed

tb = condensed.haldane_model(t1=1.0, t2=0.1, phi=np.pi / 2, M=0.0)
print(condensed.chern_number(tb, nk=40))     # +1 or -1 in the topological phase
```

The ground state of a Heisenberg chain by exact diagonalisation:

```python
from physresearch.domains import quantum

H = quantum.heisenberg_chain(10, J=1.0)
energies, states = quantum.exact_diagonalization(H, k=2)
print(energies)
```

A lattice Monte Carlo run set against the exact square-lattice result:

```python
from physresearch.domains import statsmech

model = statsmech.IsingModel(L=16, dim=2, seed=0)
samples = statsmech.simulate(model, T=2.0, n_therm=500, n_meas=2000,
                             algorithm="wolff")
print(abs(samples["m"]).mean(), statsmech.onsager_magnetization(2.0))
```

## Using them with PhysResearch solvers

* **Reference data.** Generate a trajectory or a field with a toolkit, then use
  it as `data_values` in an [inverse problem](guide_inv.md) or as training data
  for an [HNN, LNN or SympNet](guide_h_and_l.md).
* **Independent checks.** Compare a trained network with `exact_riemann`,
  `kepler_orbit`, `ornstein_uhlenbeck_exact` or the Onsager results, which are
  closed forms, instead of with another numerical solver.
* **Conserved quantities.** Feed a trajectory from any integrator to
  `physresearch.verification.check_conservation_trajectory`; see
  [Validating a solution](guide_val.md#check-the-physics-with-physresearchverification).

## Limits

* Accuracy is that of the stated scheme (for example, the reconstruction and
  flux in `Euler1D`). Check convergence under refinement before using a result
  as ground truth.
* The loop functions in `qft` return MS-bar finite parts with poles stripped.
* The toolkits do not convert units for you. Use the convention at the top of each module.