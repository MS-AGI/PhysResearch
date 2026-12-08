# Runnable examples

These scripts are runnable demonstrations of PhysAI features. Run commands
from the repository root after installing PhysAI and its required dependencies.
The manually triggered [Examples workflow](../.github/workflows/example.yml)
runs the 11 training examples below, excludes the simulated live-dashboard
demo, and caps the inverse-heat example at 3000 epochs. The example's normal
command-line default remains 5000 epochs.

| Example | What it demonstrates | Default training budget | Run |
| --- | --- | --- | --- |
| [Heat equation tutorial](../examples/tutorial_heat_equation.py) | Forward heat PINN, exact-solution comparison, and plots | 3000 epochs | `python examples/tutorial_heat_equation.py` |
| [Custom PDE tutorial](../examples/tutorial_custom_pde.py) | Register and train an advection-diffusion residual | 3000 epochs | `python examples/tutorial_custom_pde.py` |
| [Inverse heat diffusivity](../examples/inverse_heat_diffusivity.py) | Recover a diffusivity from synthetic observations | 5000 epochs | `python examples/inverse_heat_diffusivity.py` |
| [Deep Ritz Poisson](../examples/deep_ritz_poisson.py) | Variational solution of a manufactured Poisson problem | 1500 epochs | `python examples/deep_ritz_poisson.py` |
| [Hamiltonian dynamics](../examples/hamiltonian_dynamics.py) | Train an HNN and SympNet on a harmonic oscillator | 300 HNN + 300 SympNet epochs | `python examples/hamiltonian_dynamics.py` |
| [Lagrangian dynamics](../examples/lagrangian_dynamics.py) | Fit a Lagrangian neural network to oscillator data | 1500 epochs | `python examples/lagrangian_dynamics.py` |
| [Maxwell animation](../examples/maxwell_animation.py) | Register a 1-D Maxwell system, train it, and animate a field | 3000 epochs | `python examples/maxwell_animation.py` |
| [Maxwell from LaTeX](../examples/maxwell_latex_register.py) | Register Maxwell component equations from LaTeX and train a 3-D model | 3000 epochs | `python examples/maxwell_latex_register.py` |
| [Schwarzschild Einstein residual](../examples/schwarzschild_einstein_residual.py) | Fit the vacuum Einstein residual to a Schwarzschild exterior metric | 25 epochs | `python examples/schwarzschild_einstein_residual.py` |
| [Wave cross-validation](../examples/wave_cross_validation.py) | Compare a first-order wave PINN with AutoSolve; `--reference solve-box` selects Dedalus | 2500 epochs | `python examples/wave_cross_validation.py` |
| [Dirac equation](../examples/dirac_eqn.py) | Train a 3+1-D Dirac-equation PINN | 1000 epochs | `python examples/dirac_eqn.py` |
| [Live dashboard demo](../examples/live_dashboard_demo.py) | Simulated training metrics and chat in the dashboard | 2 steps in this command | `pip install "physai[dashboard]"` then `python examples/live_dashboard_demo.py --steps 2 --delay 0` |

The wave example uses AutoSolve by default. Its `solve-box` option requires the
optional Dedalus solver environment. The dashboard demo uses simulated data
and writes `physai_dashboard_demo.pdf` in the current directory.
