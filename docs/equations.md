# Built-in equations: forms, fields, coordinates, and units

The registry has 73 names: 59 equations, five Maxwell reductions and nine aliases.
This table lists each equation once and includes its aliases in the
name column. The equations below describe the residuals implemented in
`src/physresearch/core/pde_residual.py`; a displayed equation is understood to have
zero residual unless a source term is shown.

## Units are not imposed by residuals

Residuals do not attach units to coordinates, fields, coefficients, or source
terms, and building one does not check dimensions. To check them, use
[`physresearch.units`](tools.md#units-and-dimensions). In the
table, **caller-defined** means that you must choose and use one consistent
unit system yourself. A default numerical coefficient is not a unit
declaration. Some equations are commonly used after nondimensionalisation,
but the library does not apply that for you.

The exception explicitly documented by the implementation is the Einstein
field residual, which uses geometric units with `c = G = 1` by default. Its
coordinates and metric must be rescaled if SI units are required. The
Boussinesq-convection residual uses the dimensionless groups `Pr` and `Ra`,
but does not store the scales used to nondimensionalise the underlying
variables. Some other equations are written in scaled form with unit
coefficients; their physical scales must be restored by the caller.

## Notation

`∇` and `Δ` act on spatial coordinates only. `t` is time and appears last in
the point-coordinate lists below. A vector-valued output is written in the
same order as the network output. Complex fields are represented by separate
real and imaginary output components. `f` denotes a source where present;
parameters such as diffusivities, rates, masses, and coupling constants are
the values passed to the residual.

## The 59 equations

| # | Registry name(s) | Equation implemented | Network outputs; point coordinates | Units |
| ---: | --- | --- | --- | --- |
| 1 | `poisson` / `laplace` | `−Δu = f(x)`; Laplace is the `f = 0` case. | `u`; spatial coordinates `[x₁,…,x_d]` | Caller-defined |
| 2 | `helmholtz` | `Δu + k²u = f(x)` | `u`; spatial coordinates | Caller-defined |
| 3 | `darcy` | `−∇·(K(x)∇u) = f(x)` | `u`; spatial coordinates | Caller-defined |
| 4 | `biharmonic` | `Δ²u = f(x)` | `u`; spatial coordinates | Caller-defined |
| 5 | `biharmonic_steady` | `uₓₓₓₓ + 2uₓₓᵧᵧ + uᵧᵧᵧᵧ = f(x,y)` | `u`; `[x,y]` | Caller-defined |
| 6 | `eikonal` | `norm(∇u) = f(x)` | `u`; spatial coordinates | Caller-defined |
| 7 | `euler_tricomi` | `uᵧᵧ − x uₓₓ = 0` | `u`; `[x,y]` | Caller-defined |
| 8 | `stokes` | `−μΔ𝐮 + ∇p = 𝐟`, `∇·𝐮 = 0` | `[u,v,p]`; `[x,y]` | Caller-defined |
| 9 | `brinkman_darcy` | `−μ_eff Δ𝐮 + (μ/K)𝐮 + ∇p = 𝐟` | `[u,v,p]`; `[x,y]` | Caller-defined |
| 10 | `heat` / `diffusion` | `uₜ − αΔu = f(x,t)` | `u`; `[x₁,…,x_d,t]` | Caller-defined |
| 11 | `reaction_diffusion` | `uₜ = DΔu + R(u)`; default `R(u)=u(1−u)`. | `u`; `[x₁,…,x_d,t]` | Caller-defined |
| 12 | `fisher_kpp` | `uₜ − DΔu − r u(1−u) = 0` | `u`; `[x,y,t]` | Caller-defined |
| 13 | `allen_cahn` | `uₜ = ε²Δu + u(1−u²)` | `u`; `[x,t]` | Caller-defined |
| 14 | `cahn_hilliard` | `uₜ = Δw`, `w = −ε²Δu + u³ − u` | `[u,w]`; `[x₁,…,x_d,t]` | Caller-defined |
| 15 | `cahn_hilliard_2d` | `cₜ − Δμ = 0`, `μ = c³ − c − γΔc` | `[c,μ]`; `[x,y,t]` | Caller-defined |
| 16 | `porous_medium` | `uₜ − Δ(uᵐ) = 0`, `m > 1` | `u`; `[x,y,t]` | Caller-defined |
| 17 | `phase_field_crystal` | `φₜ − Δ(φ³ + (1-ε)φ + 2Δφ + Δ²φ) = 0` | `φ`; `[x,y,t]` | Caller-defined |
| 18 | `swift_hohenberg` | `uₜ − ru + (1+Δ)²u + u³ = 0` | `u`; `[x,y,t]` | Caller-defined |
| 19 | `gray_scott` | `uₜ = DᵤΔu − uv² + F(1−u)`; `vₜ = DᵥΔv + uv² − (F+k)v` | `[u,v]`; `[x,y,t]` | Caller-defined |
| 20 | `gierer_meinhardt` | `aₜ = DₐΔa + a²/i − μₐa + ρₐ`; `iₜ = DᵢΔi + a² − μᵢi` | `[a,i]`; `[x,y,t]` | Caller-defined |
| 21 | `fitzhugh_nagumo` | `vₜ = DᵥΔv + v − v³ − w + I`; `wₜ = D_wΔw + av − bw` | `[v,w]`; `[x,y,t]` | Caller-defined |
| 22 | `perona_malik` | `uₜ − ∇·(exp(−norm(∇u)²/K²)∇u) = 0` | `u`; `[x,y,t]` | Caller-defined |
| 23 | `dendritic_solidification` | `φₜ − ε²Δφ − φ(1−φ)(φ−1/2+atan(KT)) = 0`; `Tₜ − ΔT − Kφₜ = 0` | `[φ,T]`; `[x,y,z,t]` | Caller-defined |
| 24 | `wave` | `uₜₜ − c²Δu = f(x,t)` | `u`; `[x₁,…,x_d,t]` | Caller-defined |
| 25 | `viscous_wave` | `uₜₜ − c²Δu − νΔuₜ = 0` | `u`; `[x,y,t]` | Caller-defined |
| 26 | `klein_gordon` | `uₜₜ − c²Δu + m²u = f(x,t)` | `u`; `[x₁,…,x_d,t]` | Caller-defined |
| 27 | `klein_gordon_nonlinear_2d` | `uₜₜ − Δu + m²u + γu³ = 0` | `u`; `[x,y,t]` | Caller-defined |
| 28 | `sine_gordon_2d` | `uₜₜ − Δu + sin(u) = 0` | `u`; `[x,y,t]` | Caller-defined |
| 29 | `advection` | `uₜ + 𝐜·∇u = 0` | `u`; `[x₁,…,x_d,t]` | Caller-defined |
| 30 | `burgers` | `uₜ + u uₓ − νuₓₓ = 0` | `u`; `[x,t]` | Caller-defined |
| 31 | `burgers_2d` | `uₜ + u uₓ + v uᵧ − νΔu = 0`; `vₜ + u vₓ + v vᵧ − νΔv = 0` | `[u,v]`; `[x,y,t]` | Caller-defined |
| 32 | `kdv` | `uₜ + 6u uₓ + uₓₓₓ = 0` | `u`; `[x,t]` | Caller-defined |
| 33 | `kuramoto_sivashinsky` | `uₜ + u uₓ + αuₓₓ + βuₓₓₓₓ = 0` | `u`; `[x,t]` | Caller-defined |
| 34 | `kadomtsev_petviashvili` | `∂ₓ(uₜ + 6u uₓ + uₓₓₓ) + λuᵧᵧ = 0` | `u`; `[x,y,t]` | Caller-defined |
| 35 | `boussinesq_wave` | `uₜₜ − uₓₓ − 3∂ₓₓ(u²) − uₓₓₓₓ = 0` | `u`; `[x,t]` | Caller-defined |
| 36 | `regularised_long_wave` | `uₜ + uₓ + u uₓ − μuₓₓₜ = 0` | `u`; `[x,t]` | Caller-defined |
| 37 | `navier_stokes` | `ρ(uₜ + 𝐮·∇𝐮) = −∇p + μΔ𝐮`, `∇·𝐮 = 0` | `[u,v,p]`; `[x,y,t]` | Caller-defined |
| 38 | `euler` | `ρₜ + (ρu)ₓ = 0`; `(ρu)ₜ + (ρu²+p)ₓ = 0`; `Eₜ + [u(E+p)]ₓ = 0`; `p=(γ−1)(E−ρu²/2)` | `[ρ,u,E]`; `[x,t]` | Caller-defined |
| 39 | `shallow_water_2d` | `hₜ + u hₓ + v hᵧ + h(uₓ+vᵧ)=0`; `uₜ+u uₓ+v uᵧ+g hₓ=0`; `vₜ+u vₓ+v vᵧ+g hᵧ=0` | `[h,u,v]`; `[x,y,t]` | Caller-defined |
| 40 | `boussinesq_convection` | `uₜ+u uₓ+v uᵧ+pₓ−PrΔu=0`; `vₜ+u vₓ+v vᵧ+pᵧ−PrΔv−Ra Pr T=0`; `uₓ+vᵧ=0`; `Tₜ+uTₓ+vTᵧ−ΔT=0` | `[u,v,p,T]`; `[x,y,t]` | `Pr, Ra` dimensionless; scales not stored |
| 41 | `relativistic_fluid` | `∇_μT^μν=0`, `T^μν=hU^μU^ν/c²+pg^μν`; `p=wh/(1+w)` (default `w=1/3`) | `[h,u_1..u_d]`; `[x..,t]`, d=1..3 | Caller-defined; `c=1`, Minkowski unless `metric_fn` is given |
| 42 | `quantum_relativistic_fluid` | Fierz–Pauli in Madelung variables `ψ_a=R_a e^{iS_a/ℏ}`: bosons `(□+(mc/ℏ)²)φ=0`, `∂^μφ_μ…=0`, `φ^μ_μ…=0`; fermions `(iℏγ^μ∂_μ−mc)ψ=0`, `γ^μψ_μ…=0` | `[R_1,S_1,…]`; `[x..,t]`, d=1..3 | Caller-defined; `spin=0`, `c`, `m`, `ℏ` default to 1 |
| 43 | `schrodinger` | `iℏψₜ = −(ℏ²/2m)Δψ + V(x)ψ` | `[Re ψ, Im ψ]`; `[x…,t]` | Caller-defined |
| 44 | `nls` | `iℏψₜ = −(ℏ²/2m)Δψ + g abs(ψ)² ψ` | `[Re ψ, Im ψ]`; `[x…,t]` | Caller-defined |
| 45 | `nlse_2d` | `iψₜ + Δψ + β abs(ψ)² ψ = 0` | `[Re ψ, Im ψ]`; `[x,y,t]` | Caller-defined; commonly nondimensionalised |
| 46 | `complex_ginzburg_landau_2d` | `ψₜ = ψ + (1+ic₁)Δψ − (1+ic₃)abs(ψ)² ψ` | `[Re ψ, Im ψ]`; `[x,y,t]` | Caller-defined; commonly nondimensionalised |
| 47 | `radhakrishnan_kundu_lakshmanan` | `iψₜ + αψₓₓ + β abs(ψ)² ψ + iγψₓₓₓ = 0` | `[Re ψ, Im ψ]`; `[x,t]` | Caller-defined |
| 48 | `dirac` / `dirac_equation` | `iℏψₜ = (−iℏc 𝛂·∇ + β_D mc²)ψ` | Interleaved real/imaginary spinor components; `[x…,t]` | Caller-defined; constants are numerical inputs |
| 49 | `bose_einstein` / `gross_pitaevskii` | `iℏψₜ = −(ℏ²/2m)Δψ + V_trap(x)ψ + g abs(ψ)² ψ`; default `V_trap=mω² norm(x)²/2` | `[Re ψ, Im ψ]`; `[x…,t]` | Caller-defined; constants are numerical inputs |
| 50 | `phonon` / `phonons` | `uₜₜ − c²uₓₓ − βa²uₓₓₓₓ = 0`; `c²=Ka²/m`, `β=c²/12` | `u`; `[x,t]` | Caller-defined |
| 51 | `fokker_planck` | `pₜ = −∇·(A(x)p) + ½∇²(D(x)p)` | `p`; `[x₁,…,x_d,t]` | Caller-defined |
| 52 | `fokker_planck_2d` | `pₜ + ∇·(μp) − DΔp = 0`; `μ` is the constant drift vector | `p`; `[x,y,t]` | Caller-defined |
| 53 | `drift_diffusion_poisson` | `nₜ = ∇·(Dₙ∇n − μₙn∇ψ)`; `−Δψ = (q/ε)(n−p+C_d)` | `[n,ψ]`; `[x…,t]` | Caller-defined; semiconductor scales not stored |
| 54 | `black_scholes_2d` | `Vₜ + rS₁V_{S₁}+rS₂V_{S₂} + ½σ₁²S₁²V_{S₁S₁}+½σ₂²S₂²V_{S₂S₂}+ρσ₁σ₂S₁S₂V_{S₁S₂}−rV=0` | `V`; `[S₁,S₂,t]` | Caller-defined finance units |
| 55 | `heston_volatility` | `Uₜ+rS U_S+κ(θ−v)U_v + ½vS²U_{SS}+½σ²vU_{vv}+ρσvS U_{Sv}−rU=0` | `U`; `[S,v,t]` | Caller-defined finance units |
| 56 | `fermi_gas` / `fermi_dirac` | `nₜ+(nu)ₓ=0`; `(nu)ₜ+(nu²+p(n))ₓ=0`; `p(n)=K_F n^{5/3}`, `K_F=(ℏ²/5m)(6π²/g_s)^{2/3}` | `[n,u]`; `[x,t]` | Caller-defined; constants are numerical inputs |
| 57 | `einstein_field` / `efe` | `G_{μν}+Λg_{μν}−8πT_{μν}=0` (default vacuum `T_{μν}=0`) | Ten independent symmetric-metric components; `[t,x,y,z]` | Geometric units by default: `c=G=1` |
| 58 | `maxwell` (and `maxwell_te`, `maxwell_tm`, `maxwell_1d`, `maxwell_electrostatic`, `maxwell_magnetostatic`) | `∇·E = ρ/ε`; `∂ₜE − v²∇×B = −(J+σE)/ε`; `∇·B = 0`; `∂ₜB + ∇×E = 0` | `[Ex,Ey,Ez,Bx,By,Bz]`; `[x…,t]` (see [options](#maxwell-options)) | Defaults `c = ε₀ = 1`; SI values can be passed |
| 59 | `integro_differential` / `ide` / `pide` | `uₜ − νΔu + mass·u − r(u) − λ∫K(z,s,u)ds = f(z)`; Volterra or Fredholm; `kernel` is required. | `u`; `[x₁,…,x_d,t]`, or spatial only with `time_derivative=False` | Caller-defined |

## Maxwell options

`build_residual("maxwell", backend)` solves the full first-order system. To reduce it,
pick another registry name (or pass `mode=`).

| Name | Use it for | Outputs | Coordinates |
| --- | --- | --- | --- |
| `maxwell` | Full system, 1-D to 3-D | `Ex Ey Ez Bx By Bz` | `[x…,t]` |
| `maxwell_te` | Fields independent of `z`, electric field in the plane | `Ex Ey Bz` | `[x,t]` or `[x,y,t]` |
| `maxwell_tm` | Fields independent of `z`, magnetic field in the plane | `Ez Bx By` | `[x,t]` or `[x,y,t]` |
| `maxwell_1d` | Linearly polarised wave along `x` | `Ey Bz` | `[x,t]` |
| `maxwell_electrostatic` | Static charges: `∇·E = ρ/ε`, `∇×E = 0` | `Ex Ey Ez` | `[x…]` |
| `maxwell_magnetostatic` | Steady currents: `∇·B = 0`, `∇×B = μJ` | `Bx By Bz` | `[x…]` |

Here `ε = eps0·eps_r`, `v² = c²/(eps_r·mu_r)` and `μ = mu_r/(eps0·c²)`.
Optional arguments are `c`, `eps0`, `eps_r`, `mu_r`, `sigma` (conductivity),
`rho_fn(points)`, `J_fn(points)` (returns `Jx, Jy, Jz`) and
`include_divergence=False`, which drops the two divergence equations of a
time-dependent mode. An option that a mode cannot use raises `ValueError`.

### Reading the table

For exact constructor arguments, defaults, source callbacks, and field packing,
inspect the residual class named in the implementation. For example:

```python
import inspect
from physresearch.core.pde_residual import PDE_REGISTRY

print(inspect.getdoc(PDE_REGISTRY["heston_volatility"]))
print(inspect.signature(PDE_REGISTRY["heston_volatility"]))
```

The residual receives the network's field values and differentiates them
with respect to the point coordinates. Boundary and initial conditions are
not part of these equations; supply them separately when defining the
problem.

## Dimensional checks for common physical interpretations

These are consistency relations; residuals do not enforce them. For example,
if `x` has length `L`, `t` has time `T`, and `u` has units `U`:

| Equation | Dimensional relation |
| --- | --- |
| Poisson | `[f] = U L⁻²` |
| Heat | `[α] = L² T⁻¹`; `[f] = U T⁻¹` |
| Wave | `[c] = L T⁻¹`; `[f] = U T⁻²` |
| Advection | `[c] = L T⁻¹` |
| Reaction–diffusion | `[D] = L² T⁻¹`; `[R(u)] = U T⁻¹` |
| Burgers, with `u` a velocity | `[u] = L T⁻¹`; `[ν] = L² T⁻¹` |
| Navier–Stokes, with `u` a velocity | `[ρ] = M L⁻³`; `[p] = M L⁻¹ T⁻²`; dynamic viscosity `[μ] = M L⁻¹ T⁻¹` |
| Compressible Euler | `[p] = [E] = [ρ][u]²`; the ratio of specific heats `γ` is dimensionless |
| Black–Scholes | `[r] = T⁻¹`; `[σ] = T⁻¹ᐟ²`; correlation `ρ` is dimensionless |
| Heston | `[v] = [θ] = T⁻¹`; `[r] = [κ] = T⁻¹`; `[σ] = T⁻¹ᐟ²`; correlation `ρ` is dimensionless |
| Schrödinger / Dirac | In SI, `[ℏ] = M L² T⁻¹`, `[m] = M`, and `[c] = L T⁻¹`; the units of `ψ` and nonlinear coupling constants depend on the field normalization |
| Einstein field equation | The implementation defaults to `c = G = 1`; this is not SI |

For every other term, require each side of an equation—and every term in a
sum—to have the same dimensions. Equations written with fixed unit
coefficients (for example several pattern-forming and nonlinear-wave
models) are scaled forms unless the caller supplies the corresponding
physical scales.