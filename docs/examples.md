# Runnable examples

These scripts are runnable demonstrations of PhysAI features. Run commands
from the repository root after installing PhysAI and its required dependencies.
The manually triggered [Examples workflow](https://github.com/MS-AGI/PhysAI/blob/main/.github/workflows/example.yml)
runs the 12 training examples in the first table and the three in the second, excludes the simulated live-dashboard
demo, and caps the inverse-heat example at 3000 epochs. The example's normal
command-line default remains 5000 epochs.

| Example | What it demonstrates | Default training budget | Run |
| --- | --- | --- | --- |
| [Heat equation tutorial](https://github.com/MS-AGI/PhysAI/blob/main/examples/tutorial_heat_equation.py) | Forward heat PINN, exact-solution comparison, and plots | 3000 epochs | `python examples/tutorial_heat_equation.py` |
| [Custom PDE tutorial](https://github.com/MS-AGI/PhysAI/blob/main/examples/tutorial_custom_pde.py) | Register and train an advection-diffusion residual | 3000 epochs | `python examples/tutorial_custom_pde.py` |
| [Inverse heat diffusivity](https://github.com/MS-AGI/PhysAI/blob/main/examples/inverse_heat_diffusivity.py) | Recover a diffusivity from synthetic observations | 5000 epochs | `python examples/inverse_heat_diffusivity.py` |
| [Deep Ritz Poisson](https://github.com/MS-AGI/PhysAI/blob/main/examples/deep_ritz_poisson.py) | Variational solution of a manufactured Poisson problem | 1500 epochs | `python examples/deep_ritz_poisson.py` |
| [Hamiltonian dynamics](https://github.com/MS-AGI/PhysAI/blob/main/examples/hamiltonian_dynamics.py) | Train an HNN and SympNet on a harmonic oscillator | 300 HNN + 300 SympNet epochs | `python examples/hamiltonian_dynamics.py` |
| [Lagrangian dynamics](https://github.com/MS-AGI/PhysAI/blob/main/examples/lagrangian_dynamics.py) | Fit a Lagrangian neural network to oscillator data | 1500 epochs | `python examples/lagrangian_dynamics.py` |
| [Maxwell animation](https://github.com/MS-AGI/PhysAI/blob/main/examples/maxwell_animation.py) | Register a 1-D Maxwell system, train it, and animate a field | 3000 epochs | `python examples/maxwell_animation.py` |
| [Maxwell from LaTeX](https://github.com/MS-AGI/PhysAI/blob/main/examples/maxwell_latex_register.py) | Register Maxwell component equations from LaTeX and train a 3-D model | 3000 epochs | `python examples/maxwell_latex_register.py` |
| [Schwarzschild Einstein residual](https://github.com/MS-AGI/PhysAI/blob/main/examples/schwarzschild_einstein_residual.py) | Fit the vacuum Einstein residual to a Schwarzschild exterior metric | 25 epochs | `python examples/schwarzschild_einstein_residual.py` |
| [Wave cross-validation](https://github.com/MS-AGI/PhysAI/blob/main/examples/wave_cross_validation.py) | Compare a first-order wave PINN with AutoSolve; `--reference solve-box` selects Dedalus | 2500 epochs | `python examples/wave_cross_validation.py` |
| [Gravitational waves](https://github.com/MS-AGI/PhysAI/blob/main/examples/gravitational_waves_tensor.py) | Linearized gravity in tensor notation: symmetric `h_{mu nu}` packed to 10 channels, trained against an exact plane wave | 2000 epochs | `python examples/gravitational_waves_tensor.py` |
| [Dirac equation](https://github.com/MS-AGI/PhysAI/blob/main/examples/dirac_eqn.py) | Train a 3+1-D Dirac-equation PINN | 1000 epochs | `python examples/dirac_eqn.py` |
| [Live dashboard demo](https://github.com/MS-AGI/PhysAI/blob/main/examples/live_dashboard_demo.py) | Simulated training metrics and chat in the dashboard | 2 steps in this command | `pip install "physai[dashboard]"` then `python examples/live_dashboard_demo.py --steps 2 --delay 0` |

The gravitational-wave example needs Cadabra (`pip install "physai[field-theory]"`). The wave example uses AutoSolve by default. Its `solve-box` option requires the
optional Dedalus solver environment. The dashboard demo uses simulated data
and writes `physai_dashboard_demo.pdf` in the current directory.

## Graph, operator and integral-equation examples

All three use the Torch backend by default; pass `--backend jax`, `tensorflow` or `paddle` to switch.

| Example | What it demonstrates | Default training budget | Run |
| --- | --- | --- | --- |
| [Graph diffusion](https://github.com/MS-AGI/PhysAI/blob/main/examples/gnn_graph_diffusion.py) | GNN rollout on an unseen diffusion trajectory | 200 epochs | `python examples/gnn_graph_diffusion.py` |
| [DeepONet antiderivative](https://github.com/MS-AGI/PhysAI/blob/main/examples/deeponet_antiderivative.py) | Operator learning, tested on unseen input functions | 2000 steps | `python examples/deeponet_antiderivative.py` |
| [Volterra integro-differential](https://github.com/MS-AGI/PhysAI/blob/main/examples/volterra_integro_differential.py) | PINN against the exact solution and a classical solver | 3000 steps | `python examples/volterra_integro_differential.py` |