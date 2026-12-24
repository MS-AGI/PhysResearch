# Glossary: numerical and machine-learning terms in physics language

| Term | Meaning in PhysResearch |
| --- | --- |
| **Ansatz / model / network** | The trial function u_θ(x, t) whose parameters are adjusted. A PINN is an MLP with optional Fourier-feature inputs. |
| **Autodiff (automatic differentiation)** | Exact derivatives of the ansatz by the chain rule, used to form ∂ₜu, ∇u, Δu. Not finite differences. |
| **Backend** | The numerical library doing the tensor maths: PyTorch, JAX, TensorFlow or Paddle. |
| **Batch** | A set of sample points processed together. |
| **Collocation points** | The points where the PDE is enforced. The residual is averaged over them, like Monte-Carlo quadrature. |
| **Cross-validation** (in PhysResearch) | Comparing the network with an *independent classical solver*, not the ML sense of train/test splits. |
| **Deep Ritz** | Minimising an energy functional directly, the neural version of the Rayleigh–Ritz method. |
| **Adjoint method** | One extra linear solve that gives the gradient of an objective with respect to many design parameters. |
| **Continuation** | Following a solution as a parameter changes, including around folds. |
| **Finite element / finite volume** | Classical mesh methods: local basis functions, or conserved cell averages. |
| **Fisher information** | How sharply data constrain parameters; its inverse approximates their covariance. |
| **GNN** | Graph neural network: nodes exchange learned messages along edges; see [that guide](guide_i_g_d.md#graph-neural-networks). |
| **Dirichlet / Neumann / Robin / periodic** | Boundary-condition types, as usual. |
| **Epoch / step** | One optimiser iteration. PhysResearch's `max_epochs` counts these. |
| **FNO** | Fourier Neural Operator: learns a map between functions, for example from an initial condition to the solution. |
| **Fourier features** | Sines and cosines of the input fed to the network, which helps it represent oscillatory solutions. |
| **HNN / LNN / SympNet** | Networks that learn a Hamiltonian, a Lagrangian, or a symplectic flow map; see [that guide](guide_h_and_l.md). |
| **Hard constraint** | A boundary condition built into the ansatz so it holds exactly. The alternative, a penalty term, is a *soft* constraint. |
| **Inverse problem** | Finding PDE coefficients from data. |
| **L-BFGS** | A quasi-Newton minimiser used to polish a solution after Adam. |
| **Adam** | The default first-order optimiser, a robust gradient-descent variant. |
| **Learning rate** | Minimiser step size. `AutoOptimizer` chooses it. |
| **Loss** | The objective: a weighted sum of mean-square constraint violations. |
| **Loss weights** | Relative importance of the PDE, boundary, initial and data terms. Imbalance is the commonest reason a run fails. |
| **PINN** | Physics-informed neural network: a network trained to satisfy a PDE. |
| **Residual** | Left side minus right side of the equation, evaluated on the ansatz. Zero for an exact solution. |
| **RAR** | Residual-adaptive refinement: adding sample points where the residual is largest. |
| **Seed** | Initialises the random number generator. Different seeds give different results; fix one for reproducibility. |
| **Spectral bias** | The tendency of networks to learn smooth, low-frequency structure first and high-frequency structure slowly. |
| **USENO / spectral element** | A Chebyshev-basis neural operator, in the spirit of spectral-element methods. |
| **Weights, parameters (θ)** | The variational parameters being optimised. |