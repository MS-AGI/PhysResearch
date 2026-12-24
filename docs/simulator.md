# Equation simulator and graphing dashboard

PhysResearch's simulator evaluates and plots equations: curves, surfaces, 3-D
isosurfaces, roots, complex functions, vector fields, ODE systems, recurrence
maps and 1-D or 2-D time-dependent PDEs. It accepts plain text or LaTeX-style
input and uses NumPy and SciPy; it does not require a neural-network backend.

```python
from physresearch import simulate

result = simulate(r"y = \operatorname{Ai}(x)", domain=(-8, 5), n=1200)
figure, axes = result.plot()
```

For an expression such as `hyp2f1(a, b, c, x)`, provide values for all
parameters that are not independent variables:

```python
result = simulate(
    "y = hyp2f1(1, 1, 2, x)",
    domain=(0, 0.9),
    n=1000,
)
```

Use `^` or `**` for powers (`x^{2}` or `x**2`), and write powers of functions
as `\sin^{2}(x)` or `sin(x)^2`. Inverse trig and hyperbolic functions accept
both short and `arc...` names: `asin`/`arcsin`, `acos`/`arccos`,
`atan`/`arctan`, `asinh`/`arcsinh`, `acosh`/`arccosh`, and
`atanh`/`arctanh`. The reciprocal trig and hyperbolic functions include
`cot`, `sec`, `csc`, `coth`, `sech`, and `csch`; inverse forms such as
`acot`, `asec`, `acsc`, `acoth`, `asech`, and `acsch` are also available.

## Equation types

The kind is detected from the equation and reported as `result.kind`.

| Kind | Example input |
| --- | --- |
| `function` | `y = \sin(x)` |
| `surface` | `z = x^2 - y^2` |
| `parametric` | `(\cos t, \sin 2t)` |
| `parametric_surface` | `(\cos u \sin v, \sin u \sin v, \cos v)` |
| `polar` | `r = 1 + \cos\theta` |
| `implicit` | `x^2 + y^2 = 4` |
| `implicit3d` | `x^2 + y^2 + z^2 = 1` |
| `roots` | `x^3 - x - 1 = 0` |
| `complex` | `w = z^2 + 1` |
| `vector_field` | `(-y, x)` |
| `ode` | `y'' + 0.2 y' + y = 0` |
| `map` | `x_{n+1} = r x_n (1 - x_n)` |
| `pde` | `u_t = 0.1 u_{xx}` |

ODEs and maps need `initial=`, and symbols such as `r` need `params=`:

```python
simulate("y'' + 0.2 y' + y = 0", initial={"y": [1, 0]}).plot()
simulate(r"x_{n+1} = r x_n (1 - x_n)", params={"r": 3.7}, initial={"x": 0.2}).plot()
```

## Time-dependent PDEs

Write the time derivative as `u_t` or `u_{tt}` and give the initial profile
`u0`. For second-order equations, `ut0` is the initial velocity (zero if
omitted). `bc` is `"periodic"` (default), `"neumann"` or `"dirichlet"`
(boundary values are held at their initial values).

```python
heat = simulate("u_t = 0.1 u_{xx}", u0="exp(-x^2)")
wave = simulate("u_{tt} = u_{xx}", u0="exp(-x^2)", bc="neumann")
heat_2d = simulate("u_t = 0.1 (u_{xx} + u_{yy})", u0="exp(-x^2 - y^2)", n=31)
heat.plot()
anim = heat.animate("path_to_gif.gif")  # keep a reference while it is displayed
```

Limits: one equation with one unknown field, one or two space dimensions, and
no mixed space-time derivatives such as `u_{xt}`. This is a finite-difference
method-of-lines solve for exploration; check accuracy by refining `n`.

Inequalities such as `y < x^2` are not supported.

## Special-function families

These are vectorized SciPy functions and can be nested inside ordinary
expressions. Function names and argument order are shown as accepted by
`simulate`.

| Family | Available functions |
| --- | --- |
| Hypergeometric | `hyp0f1(b, z)`, `hyp1f1(a, b, z)`, `hyp2f1(a, b, c, z)`, `hyperu(a, b, z)`; `confluent_hypergeometric` aliases `hyp1f1`, and `confluent_hypergeometric_u` aliases `hyperu`. |
| Jacobi and related polynomials | `jacobi(n, alpha, beta, x)`, `gegenbauer(n, alpha, x)`, `chebyt(n, x)`, `chebyu(n, x)`. The equivalent SciPy names `eval_jacobi`, `eval_gegenbauer`, `eval_chebyt`, and `eval_chebyu` are accepted. |
| Laguerre | `laguerre(n, x)`, `genlaguerre(n, alpha, x)`, or `eval_laguerre` / `eval_genlaguerre`. |
| Legendre | `legendre(n, x)`, `shifted_legendre(n, x)`, and `assoc_legendre(m, n, x)`; SciPy aliases `eval_legendre`, `eval_sh_legendre`, and `lpmv` are accepted. |
| Hermite | `hermite(n, x)` and `hermitenorm(n, x)`, or `eval_hermite` and `eval_hermitenorm`. |
| Airy | `airyai(x)`, `airybi(x)`, `airyaiprime(x)`, `airybiprime(x)`; `Ai`, `Bi`, `AiPrime`, and `BiPrime` are aliases. |
| Cylindrical Bessel | `besselj(nu, x)`, `bessely(nu, x)`, `besseli(nu, x)`, `besselk(nu, x)`; `jv`, `yv`, `iv`, and `kv` are aliases. Also `j0`, `j1`, `y0`, `y1`, `i0`, `i1`, `k0`, and `k1`. |
| Spherical Bessel and Hankel | `spherical_jn(n, x)`, `spherical_yn(n, x)`, `spherical_in(n, x)`, `spherical_kn(n, x)`, `hankel1(nu, x)`, and `hankel2(nu, x)`. |
| Elliptic | `ellipk(m)`, `ellipe(m)`, `ellipkm1(m)`, `ellipkinc(phi, m)`, `ellipeinc(phi, m)`, and the Jacobi elliptic functions `jacobi_sn(u, m)`, `jacobi_cn(u, m)`, `jacobi_dn(u, m)`. |
| Other commonly used functions | `gamma`, `gammaln`, `digamma`, `polygamma(n, x)`, `beta(a, b)`, `poch(a, m)`, `zeta(x[, q])`, `erf`, `erfc`, `erfi`, `erfcx`, `erfinv`, `erfcinv`, `ndtr`, `ndtri`, `expit`, `logit`, and `lambertw`. |

Functions follow SciPy's real domains and numerical conventions. Values outside
a function's real domain may produce `nan`. Some functions, including Hankel
functions and some `lambertw` values, are complex. To plot a real quantity,
choose it explicitly, for example `real(hankel1(0, x))`,
`imag(hankel1(0, x))`, or `abs(hankel1(0, x))`; a complex result is never
silently reduced to its real part.

## Workbench dashboard

In the signed-in [PhysResearch Workbench](https://physai-workbench.vercel.app), click
the fixed **Simulator** side button to open the full-screen dashboard. Choose
an example or enter an equation, parameters, interval, sample count, and
surface view, then select **Simulate and graph**. The simulator runs in the
connected local Python/Jupyter runtime and displays its Matplotlib output in
the dashboard; connect a runtime in the Workbench first.

The dashboard also includes a scalar expression calculator powered by
[Math.js](https://mathjs.org/). It evaluates common arithmetic and elementary
functions in the browser. The SciPy special functions above are evaluated by
the Python simulator, not by this lightweight scalar calculator.