"""Equations from the Fundamental Principle of Stationary Action (TFPoSA).

SymPy-based (NumPy/SciPy for the numerical checks). Give a Lagrangian (density) and get the field equations
that make the action ``S = integral L dx`` stationary, check them against the action itself, and hand them to
the rest of PhysResearch.

1. **Euler-Lagrange equations** for any number of fields and independent variables and for Lagrangians
   with derivatives of any order: :class:`ActionPrinciple` and :func:`euler_lagrange`. The result,
   :class:`FieldEquations`, prints as LaTeX, as strings that :func:`physresearch.core.latex_pde.register_latex_pde`
   compiles (:meth:`FieldEquations.register`, :meth:`FieldEquations.residual`), and feeds
   :func:`physresearch.domains.eigenvalues.dispersion_relation` (:meth:`FieldEquations.dispersion`).
2. **Noether's theorem**: :meth:`ActionPrinciple.noether` for any first-order Lagrangian and any infinitesimal
   symmetry (the divergence identity ``D_mu J^mu = -E_f Q_f`` is verified symbolically), the canonical
   stress-energy tensor (:meth:`ActionPrinciple.stress_energy`) and the U(1) current of a complex field.
3. **Independent check of the equations**: :meth:`ActionPrinciple.check_stationary` evaluates the first variation
   of the action about a candidate solution by quadrature, so it tests the *principle* (``delta S = 0`` for every
   variation vanishing on the boundary) rather than the derivation.
4. **Mechanics**: :meth:`ActionPrinciple.hamiltonian` (Legendre transform, Hamilton's equations, Poisson
   brackets) and :func:`variational_integrator`, a symplectic scheme obtained by making the *discrete* action
   stationary.
5. :func:`named_action` holds ready-made Lagrangians: wave, Klein-Gordon, phi^4, sine-Gordon, Euler-Bernoulli
   beam, KdV (potential form), nonlinear Schrodinger, Poisson, minimal surface, oscillator, pendulum, Kepler.

Convention: the Euler-Lagrange expression is ``E_f = dL/df - D_mu dL/d(f_mu) + D_mu D_nu dL/d(f_mu nu) - ...``
(the functional derivative ``delta S / delta f``). Equations are returned as ``E_f = 0``.
Complex fields are treated as independent pairs ``(psi, psibar)``; :func:`to_real_fields` converts to real ones.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

try:  # SymPy is an optional dependency of PhysResearch
    import sympy as sp
except ImportError:  # pragma: no cover
    sp = None

__all__ = [
    "ActionPrinciple", "FieldEquations", "euler_lagrange", "to_real_fields",
    "NoetherCurrent", "StationarityResult",
    "HamiltonianSystem", "VariationalTrajectory", "variational_integrator",
    "named_action", "available_actions",
]

_KNOWN = {"sin", "cos", "tan", "sinh", "cosh", "tanh", "sech", "exp", "log", "sqrt", "diff", "pi", "I", "atan",
          "asin", "acos", "asinh", "acosh", "atanh", "Abs", "Rational", "Integer", "Float"}


def _need() -> None:
    if sp is None:
        raise ImportError("physresearch.domains.eqs_from_tfposa needs SymPy: pip install sympy")


def _shorthand(text: str, fields: Sequence[str], coords: Sequence[str]) -> str:
    """``u_xxt`` -> ``diff(u,x,x,t)`` (single-letter coordinates only)."""
    if not all(len(c) == 1 for c in coords):
        return text
    cs = "".join(re.escape(c) for c in coords)
    for f in sorted(fields, key=len, reverse=True):
        text = re.sub(rf"(?<![A-Za-z0-9_]){re.escape(f)}_([{cs}]+)(?![A-Za-z0-9_])",
                      lambda m, f=f: f"diff({f}," + ",".join(m.group(1)) + ")", text)
    return text


def _total_order(expr) -> int:
    best = 0
    for d in expr.atoms(sp.Derivative):
        best = max(best, int(sum(n for _, n in d.variable_count)))
    return best


# ============================================================================ field equations
@dataclass
class FieldEquations:
    """Euler-Lagrange equations ``E_f = 0``: one residual per field, in the order of ``fields``."""

    residuals: List[Any]
    fields: Tuple[str, ...]
    coords: Tuple[str, ...]
    principle: "ActionPrinciple"

    @property
    def equations(self) -> List[Any]:
        return [sp.Eq(r, 0) for r in self.residuals]

    @property
    def order(self) -> int:
        """Highest derivative order appearing in the equations."""
        return max((_total_order(r) for r in self.residuals), default=0)

    @property
    def parameters(self) -> List[str]:
        names = set()
        for r in self.residuals:
            names |= {s.name for s in r.free_symbols}
        return sorted(names - set(self.coords))

    def latex(self) -> str:
        return "\n".join(sp.latex(e) for e in self.equations)

    def _string(self, expr) -> str:
        reps = {}
        for d in expr.atoms(sp.Derivative):
            letters = []
            for v, n in d.variable_count:
                letters += [v.name] * int(n)
            letters.sort(key=self.coords.index)
            if not all(len(c) == 1 for c in letters):
                raise NotImplementedError("shorthand strings need single-letter coordinate names")
            reps[d] = sp.Symbol(f"{d.expr.func.__name__}_{''.join(letters)}")
        expr = expr.xreplace(reps)
        from sympy.core.function import AppliedUndef
        expr = expr.replace(lambda e: isinstance(e, AppliedUndef), lambda e: sp.Symbol(e.func.__name__))
        return sp.sstr(expr)

    def strings(self) -> List[str]:
        """Equations as ``'residual = 0'`` strings in the shorthand (``u_tt``, ``u_xx``) that
        :func:`physresearch.core.latex_pde.build_latex_residual` and :func:`~physresearch.domains.eigenvalues.dispersion_relation`
        accept."""
        return [self._string(r) + " = 0" for r in self.residuals]

    # ---- bridges into PhysResearch
    def _param_values(self, params: Optional[Mapping[str, float]]) -> Dict[str, float]:
        vals = {**self.principle.parameters, **(params or {})}
        missing = [p for p in self.parameters if p not in vals]
        if missing:
            raise KeyError(f"give numeric values for the parameters {missing}")
        return {p: float(vals[p]) for p in self.parameters}

    def register(self, name: str, *, params: Optional[Mapping[str, float]] = None, **kw: Any):
        """Register as a PhysResearch PDE (``build_residual(name, backend)``) via ``register_latex_pde``."""
        from ..core.latex_pde import register_latex_pde
        return register_latex_pde(name, self.strings(), fields=self.fields, coordinates=self.coords,
                                  parameters=self._param_values(params), **kw)

    def residual(self, backend, *, params: Optional[Mapping[str, float]] = None, **kw: Any):
        """A backend-differentiable residual (``build_latex_residual``) for training a network."""
        from ..core.latex_pde import build_latex_residual
        return build_latex_residual(self.strings(), backend, fields=self.fields, coordinates=self.coords,
                                    parameters=self._param_values(params), **kw)

    def dispersion(self, *, base: Optional[Dict[str, Any]] = None, time: Optional[str] = None):
        """Symbolic ``omega(k)`` of the linearised equations about a uniform ``base`` state."""
        from .eigenvalues import dispersion_relation
        t = time or self.principle.time
        if t is None:
            raise ValueError("no time coordinate: pass time=")
        return dispersion_relation(self.strings(), self.fields, coords=self.coords, time=t, base=base)

    # ---- checks
    def substitute(self, solution: Mapping[str, Any], params: Optional[Mapping[str, float]] = None,
                   simplify: bool = True) -> List[Any]:
        """Residuals after inserting a candidate ``solution`` (expressions in the coordinates)."""
        P = self.principle
        sub = {P._ffun[n]: P._adopt(e) for n, e in solution.items()}
        out = []
        for r in self.residuals:
            v = r.subs(sub).doit()
            v = P._subs_params(v, {**P.parameters, **(params or {})})
            out.append(sp.simplify(v) if simplify else v)
        return out

    def residual_norm(self, solution: Mapping[str, Any], params: Optional[Mapping[str, float]] = None,
                      bounds: Optional[Sequence[Tuple[float, float]]] = None, n: int = 400, seed: int = 0) -> float:
        """Largest ``|E_f|`` of a candidate solution at ``n`` random points (numerical, no simplification)."""
        P = self.principle
        b = bounds or [(-1.0, 1.0)] * len(self.coords)
        rng = np.random.default_rng(seed)
        pts = [rng.uniform(lo, hi, n) for lo, hi in b]
        worst = 0.0
        for v in self.substitute(solution, params, simplify=False):
            fn = sp.lambdify([P._csym[c] for c in self.coords], v, "numpy")
            worst = max(worst, float(np.max(np.abs(np.broadcast_to(np.asarray(fn(*pts), dtype=complex), (n,))))))
        return worst

    def is_solution(self, solution: Mapping[str, Any], params: Optional[Mapping[str, float]] = None, *,
                    bounds: Optional[Sequence[Tuple[float, float]]] = None, tol: float = 1e-9) -> bool:
        return self.residual_norm(solution, params, bounds) <= tol

    def __str__(self) -> str:
        return "\n".join(self.strings())


# ============================================================================ Noether currents
@dataclass
class NoetherCurrent:
    """Conserved current ``J^mu = sum_f dL/d(f_mu) Q_f - K^mu`` of the symmetry ``f -> f + eps Q_f``
    (``delta L = D_mu K^mu``). On every solution ``D_mu J^mu = 0``."""

    J: List[Any]
    coords: Tuple[str, ...]
    Q: Dict[str, Any]
    K: List[Any]
    principle: "ActionPrinciple"

    def divergence(self):
        P = self.principle
        return sum(sp.diff(j, P._csym[c]) for j, c in zip(self.J, self.coords))

    def identity_defect(self):
        """``D_mu J^mu + sum_f E_f Q_f`` (must simplify to 0 identically, for any field configuration)."""
        P = self.principle
        eq = P.euler_lagrange().residuals
        tot = self.divergence() + sum(e * P._adopt(self.Q[f]) for e, f in zip(eq, P.fields) if f in self.Q)
        return sp.simplify(tot.doit())

    def density(self, coord: Optional[str] = None):
        """The time component ``J^t`` (the charge density)."""
        c = coord or self.principle.time
        return self.J[self.coords.index(c)]

    def on_shell(self, solution: Mapping[str, Any], params: Optional[Mapping[str, float]] = None) -> Any:
        """``D_mu J^mu`` evaluated on a solution: should be 0."""
        P = self.principle
        sub = {P._ffun[n]: P._adopt(e) for n, e in solution.items()}
        return sp.simplify(P._subs_params(self.divergence().subs(sub).doit(), {**P.parameters, **(params or {})}))


@dataclass
class StationarityResult:
    """First variation ``delta S`` of the action about a candidate, for several boundary-vanishing variations."""

    variations: np.ndarray        # delta S for each trial variation
    scale: np.ndarray             # integral |dL/d eps| (the size delta S would have by accident)
    control: np.ndarray           # same for a deliberately non-stationary configuration (candidate + bump)
    control_scale: np.ndarray

    @property
    def relative(self) -> np.ndarray:
        return np.abs(self.variations) / np.maximum(self.scale, 1e-300)

    @property
    def control_relative(self) -> np.ndarray:
        return np.abs(self.control) / np.maximum(self.control_scale, 1e-300)

    @property
    def max_relative(self) -> float:
        return float(self.relative.max())

    def stationary(self, tol: float = 1e-8) -> bool:
        return self.max_relative <= tol

    def __str__(self) -> str:
        return (f"max |dS|/scale = {self.max_relative:.2e} (control {self.control_relative.min():.2e}) -> "
                f"{'stationary' if self.stationary() else 'NOT stationary'}")


# ============================================================================ the action principle
class ActionPrinciple:
    """A Lagrangian (density) ``L(fields, derivatives, coords)`` over ``coords``.

    ``L`` is a string (``'u_t**2/2 - c**2*u_x**2/2'``; ``u_xx`` means ``d^2u/dx^2``, ``diff(u,x,t)`` also works) or a
    SymPy expression of ``Function`` fields. Unknown names are symbolic parameters, valued through
    ``parameters``. For mechanics use ``coords=('t',)`` and the generalised coordinates as ``fields``.

    >>> a = ActionPrinciple('u_t**2/2 - c**2*u_x**2/2', ['u'], ['x', 't'], parameters={'c': 2.0})
    >>> a.euler_lagrange().strings()
    ['-u_tt + c**2*u_xx = 0']
    """

    def __init__(self, L: Union[str, Any], fields: Union[str, Sequence[str]] = ("u",),
                 coords: Union[str, Sequence[str]] = ("x", "t"), parameters: Optional[Mapping[str, float]] = None,
                 time: Optional[str] = None) -> None:
        _need()
        self.fields = (fields,) if isinstance(fields, str) else tuple(fields)
        self.coords = (coords,) if isinstance(coords, str) else tuple(coords)
        self.time = time if time is not None else ("t" if "t" in self.coords else None)
        self.parameters = dict(parameters or {})
        self._csym = {c: sp.Symbol(c, real=True) for c in self.coords}
        self._ffun = {f: sp.Function(f)(*[self._csym[c] for c in self.coords]) for f in self.fields}
        self.L = self._parse(L) if isinstance(L, str) else self._adopt(L)

    # ---- construction helpers
    def _parse(self, text: str):
        from sympy.parsing.sympy_parser import parse_expr, standard_transformations, convert_xor
        t = _shorthand(text, self.fields, self.coords)
        local: Dict[str, Any] = {**self._csym, **self._ffun}
        for name in set(re.findall(r"[A-Za-z_]\w*", t)) - set(local) - _KNOWN:
            local[name] = sp.Symbol(name, real=True)
        return parse_expr(t, local_dict=local, transformations=standard_transformations + (convert_xor,))

    def _adopt(self, expr):
        if isinstance(expr, str):
            return self._parse(expr)
        expr = sp.sympify(expr)
        return expr.xreplace({s: self._csym[s.name] for s in expr.free_symbols if s.name in self._csym})

    def _subs_params(self, expr, params: Mapping[str, float]):
        by_name = {s.name: s for s in expr.free_symbols}
        return expr.subs({by_name[k]: v for k, v in params.items() if k in by_name})

    @property
    def order(self) -> int:
        """Highest derivative order in the Lagrangian."""
        return _total_order(self.L)

    @property
    def parameter_names(self) -> List[str]:
        return sorted({s.name for s in self.L.free_symbols} - set(self.coords))

    # ---- Euler-Lagrange
    def euler_lagrange(self) -> FieldEquations:
        """The Euler-Lagrange equations of ``S = int L`` (derivatives of any order)."""
        from sympy.calculus.euler import euler_equations
        eqs = euler_equations(self.L, [self._ffun[f] for f in self.fields], [self._csym[c] for c in self.coords])
        res = []
        for e in eqs:
            r = sp.expand(e.lhs - e.rhs)
            if r.has(sp.sqrt) or r.has(sp.Pow) and any(x.exp.is_Rational and not x.exp.is_Integer for x in r.atoms(sp.Pow)):
                s = sp.simplify(r)                           # expansion of radicals is unreadable: keep the shorter form
                r = s if sp.count_ops(s) < sp.count_ops(r) else r
            res.append(r)
        if len(res) != len(self.fields):                      # a field that does not appear gives no equation
            res = res + [sp.Integer(0)] * (len(self.fields) - len(res))
        return FieldEquations(res, self.fields, self.coords, self)

    def latex(self) -> str:
        return sp.latex(self.L)

    # ---- Noether
    def _momenta(self) -> Dict[str, List[Any]]:
        if self.order > 1:
            raise NotImplementedError("Noether currents are implemented for first-order Lagrangians")
        out = {}
        for f in self.fields:
            fn = self._ffun[f]
            out[f] = [sp.diff(self.L, sp.Derivative(fn, self._csym[c])) for c in self.coords]
        return out

    def noether(self, Q: Mapping[str, Any], K: Optional[Sequence[Any]] = None) -> NoetherCurrent:
        """Conserved current of the infinitesimal symmetry ``f -> f + eps Q_f`` (``Q`` in terms of the fields and
        their derivatives, strings allowed). ``K`` satisfies ``delta L = D_mu K^mu``; omit it for a strict
        symmetry (``delta L = 0``). Raises ``ValueError`` if the claimed symmetry is not one."""
        P = self._momenta()
        Qs = {f: self._adopt(q) for f, q in Q.items()}
        e = sp.Symbol("epsilon")
        Leps = self.L.xreplace({self._ffun[f]: self._ffun[f] + e * q for f, q in Qs.items()}).doit()
        dL = sp.diff(Leps, e).subs(e, 0)
        Ks = [sp.Integer(0)] * len(self.coords) if K is None else [self._adopt(k) for k in K]
        if len(Ks) != len(self.coords):
            raise ValueError("K needs one component per coordinate")
        defect = sp.simplify(sp.expand(dL - sum(sp.diff(k, self._csym[c]) for k, c in zip(Ks, self.coords))))
        if defect != 0:
            raise ValueError(f"not a symmetry: delta L - D_mu K^mu = {defect}")
        J = []
        for m in range(len(self.coords)):
            J.append(sp.expand(sum(P[f][m] * q for f, q in Qs.items()) - Ks[m]))
        return NoetherCurrent(J, self.coords, Qs, Ks, self)

    def _depends_explicitly(self, coord: str) -> bool:
        """Whether ``L`` contains ``coord`` other than through the fields (fields and jets are frozen first)."""
        from sympy.core.function import AppliedUndef
        frozen = self.L.xreplace({d: sp.Dummy() for d in self.L.atoms(sp.Derivative)})
        frozen = frozen.replace(lambda e: isinstance(e, AppliedUndef), lambda e: sp.Dummy())
        return sp.diff(frozen, self._csym[coord]) != 0

    def translation(self, direction: str) -> NoetherCurrent:
        """Current of translation invariance along ``direction`` (``f -> f - eps d_dir f``); minus the
        corresponding row of the stress-energy tensor. Requires no explicit dependence on ``direction``."""
        if self._depends_explicitly(direction):
            raise ValueError(f"L depends explicitly on {direction!r}: no translation symmetry")
        Q = {f: -sp.diff(self._ffun[f], self._csym[direction]) for f in self.fields}
        K = [-self.L if c == direction else sp.Integer(0) for c in self.coords]
        return self.noether(Q, K)

    def stress_energy(self):
        """Canonical stress-energy tensor ``T[mu, nu] = sum_f dL/d(f_mu) d_nu f - delta_mu_nu L`` (a SymPy
        ``Matrix``; ``mu`` indexes the flux direction, ``nu`` the translation). ``T[t, t]`` is the energy density and
        ``D_mu T[mu, nu] = 0`` on shell. Requires every coordinate to be a symmetry direction."""
        rows = [self.translation(c).J for c in self.coords]       # rows[nu][mu] = -T[mu, nu]
        n = len(self.coords)
        return sp.Matrix(n, n, lambda m, nu: -rows[nu][m])

    def energy_density(self):
        """``T[t, t]`` (for mechanics, the energy ``sum v dL/dv - L``)."""
        if self.time is None:
            raise ValueError("no time coordinate")
        i = self.coords.index(self.time)
        return self.stress_energy()[i, i]

    def u1_current(self, psi: str, psibar: str) -> NoetherCurrent:
        """Current of the phase symmetry ``psi -> e^{i a} psi``, ``psibar -> e^{-i a} psibar``."""
        return self.noether({psi: sp.I * self._ffun[psi], psibar: -sp.I * self._ffun[psibar]})

    # ---- numerical check of the principle itself
    def check_stationary(self, solution: Mapping[str, Any], bounds: Sequence[Tuple[float, float]], *,
                         params: Optional[Mapping[str, float]] = None,
                         n: int = 32, n_variations: int = 3, seed: int = 0) -> StationarityResult:
        """Test ``delta S = 0`` for a candidate ``solution`` over the box ``bounds`` (one ``(lo, hi)`` per coordinate).

        The first variation ``d/de S[f + e eta]`` is integrated by tensor Gauss-Legendre quadrature for several
        random smooth variations ``eta`` that vanish (with enough derivatives) on the boundary, so no boundary term
        survives. For a solution it is zero to quadrature accuracy; a control (candidate plus a bump) shows the same
        test is not zero otherwise. ``n`` is the number of quadrature nodes per axis."""
        if len(bounds) != len(self.coords):
            raise ValueError("bounds needs one (lo, hi) per coordinate")
        pw = max(2, self.order + 1)
        pars = {**self.parameters, **(params or {})}
        rng = np.random.default_rng(seed)
        xs, ws = [], []
        for lo, hi in bounds:
            x, w = np.polynomial.legendre.leggauss(n)
            xs.append(0.5 * (hi - lo) * x + 0.5 * (hi + lo))
            ws.append(0.5 * (hi - lo) * w)
        grids = np.meshgrid(*xs, indexing="ij")
        W = ws[0]
        for w in ws[1:]:
            W = np.multiply.outer(W, w)
        cs = [self._csym[c] for c in self.coords]
        env = 1
        for s, (lo, hi) in zip(cs, bounds):
            env = env * (4 * (s - lo) * (hi - s) / (hi - lo) ** 2) ** pw
        sol = {f: self._adopt(e) for f, e in solution.items()}

        def modulation():
            return 1 + sum(rng.uniform(-0.7, 0.7) * sp.cos(rng.uniform(0.5, 3.0) * s + rng.uniform(0, 6.28))
                           for s in cs)

        def integrate(base: Mapping[str, Any]) -> Tuple[float, float]:
            eta = {f: env * modulation() for f in self.fields}
            e = sp.Symbol("epsilon")
            Le = self.L.xreplace({self._ffun[f]: base[f] + e * eta[f] for f in self.fields}).doit()
            dL = self._subs_params(sp.diff(Le, e).subs(e, 0), pars)
            fn = sp.lambdify(cs, dL, "numpy")
            vals = np.broadcast_to(np.asarray(fn(*grids), dtype=complex), W.shape)
            return float(np.real((vals * W).sum())), float((np.abs(vals) * W).sum())

        missing = [f for f in self.fields if f not in sol]
        if missing:
            raise KeyError(f"solution lacks fields {missing}")
        v, sc, cv, cs_ = [], [], [], []
        ctrl = {f: sol[f] + 0.1 * env * modulation() for f in self.fields}
        for _ in range(n_variations):
            a, b = integrate(sol)
            c, d = integrate(ctrl)
            v.append(a), sc.append(b), cv.append(c), cs_.append(d)
        return StationarityResult(np.array(v), np.array(sc), np.array(cv), np.array(cs_))

    # ---- mechanics hooks (implemented in the second half of the module)
    def _jets(self):
        """Mechanics: ``L`` with ``q(t)`` and ``q'(t)`` replaced by plain symbols ``q``, ``q_t``."""
        if len(self.coords) != 1:
            raise ValueError("mechanics needs exactly one independent variable (time)")
        if self.order > 1:
            raise NotImplementedError("mechanics routines need a first-order Lagrangian L(q, q', t)")
        t = self._csym[self.coords[0]]
        qs = [sp.Symbol(f, real=True) for f in self.fields]
        vs = [sp.Symbol(f"{f}_t", real=True) for f in self.fields]
        L = self.L.xreplace({sp.Derivative(self._ffun[f], t): v for f, v in zip(self.fields, vs)})
        L = L.xreplace({self._ffun[f]: q for f, q in zip(self.fields, qs)})
        return L, qs, vs, t

    def hamiltonian(self) -> "HamiltonianSystem":
        """Legendre transform of a regular mechanical Lagrangian."""
        L, qs, vs, t = self._jets()
        ps = [sp.Symbol(f"p_{f}", real=True) for f in self.fields]
        sol = sp.solve([p - sp.diff(L, v) for p, v in zip(ps, vs)], vs, dict=True)
        if len(sol) != 1 or set(sol[0]) != set(vs):
            raise NotImplementedError("the velocities cannot be solved uniquely from the momenta "
                                      "(singular or multi-valued Legendre map)")
        vsol = sol[0]
        H = sp.simplify(sum(p * vsol[v] for p, v in zip(ps, vs)) - L.xreplace(vsol))
        return HamiltonianSystem(H, qs, ps, t, dict(self.parameters))

    def __repr__(self) -> str:
        return f"ActionPrinciple(L={self.L}, fields={self.fields}, coords={self.coords})"


def euler_lagrange(L: Union[str, Any], fields: Union[str, Sequence[str]] = ("u",),
                   coords: Union[str, Sequence[str]] = ("x", "t"),
                   parameters: Optional[Mapping[str, float]] = None) -> FieldEquations:
    """Euler-Lagrange equations of ``L``: shorthand for ``ActionPrinciple(...).euler_lagrange()``."""
    return ActionPrinciple(L, fields, coords, parameters).euler_lagrange()


def to_real_fields(L: Union[str, Any], pairs: Sequence[Tuple[str, str]], real: Sequence[Tuple[str, str]],
                   fields: Sequence[str], coords: Sequence[str] = ("x", "t"),
                   parameters: Optional[Mapping[str, float]] = None) -> ActionPrinciple:
    """Rewrite a Lagrangian of complex fields ``(psi, psibar)`` in real fields with ``psi = u + i v``,
    ``psibar = u - i v``. ``pairs=[('psi', 'psibar')]``, ``real=[('u', 'v')]``; the other ``fields`` are kept. The result must
    be real (``ValueError`` otherwise), and its Euler-Lagrange equations are the real and imaginary parts of the
    complex equations."""
    _need()
    base = ActionPrinciple(L, fields, coords, parameters)
    new_fields = [f for f in fields if f not in {x for p in pairs for x in p}] + [x for r in real for x in r]
    out = ActionPrinciple("0", new_fields, coords, parameters)
    rep = {}
    for (c, cb), (u, v) in zip(pairs, real):
        rep[base._ffun[c]] = out._ffun[u] + sp.I * out._ffun[v]
        rep[base._ffun[cb]] = out._ffun[u] - sp.I * out._ffun[v]
    expr = sp.expand(base.L.xreplace({s: out._csym[s.name] for s in base.L.free_symbols if s.name in out._csym})
                     .xreplace({k.xreplace({s: out._csym[s.name] for s in k.free_symbols if s.name in out._csym}): w
                                for k, w in rep.items()}).doit())
    if expr.has(sp.I):
        raise ValueError("the Lagrangian is not real in the real fields")
    out.L = expr
    return out


# ============================================================================ Hamiltonian mechanics
@dataclass
class HamiltonianSystem:
    """``H(q, p)`` from a Legendre transform, with Hamilton's equations ``q' = dH/dp``, ``p' = -dH/dq``."""

    H: Any
    q: List[Any]
    p: List[Any]
    t: Any
    parameters: Dict[str, float] = field(default_factory=dict)

    @property
    def parameter_names(self) -> List[str]:
        return sorted({s.name for s in self.H.free_symbols} - {s.name for s in self.q + self.p})

    def equations(self) -> Tuple[List[Any], List[Any]]:
        """``(q_dot, p_dot)`` as symbolic expressions of ``q`` and ``p``."""
        return [sp.diff(self.H, p) for p in self.p], [-sp.diff(self.H, q) for q in self.q]

    def poisson_bracket(self, f, g):
        """``{f, g} = sum (df/dq dg/dp - df/dp dg/dq)``; ``dF/dt = {F, H}`` along the flow."""
        return sp.simplify(sum(sp.diff(f, q) * sp.diff(g, p) - sp.diff(f, p) * sp.diff(g, q)
                               for q, p in zip(self.q, self.p)))

    def _numeric(self, expr, params):
        vals = {**self.parameters, **(params or {})}
        names = self.parameter_names
        miss = [n for n in names if n not in vals]
        if miss:
            raise KeyError(f"give numeric values for the parameters {miss}")
        syms = {s.name: s for s in self.H.free_symbols}
        fn = sp.lambdify(self.q + self.p + [syms[n] for n in names], expr, "numpy")
        extra = [float(vals[n]) for n in names]
        return lambda z: fn(*np.asarray(z, float), *extra)

    def energy(self, z, params: Optional[Mapping[str, float]] = None) -> float:
        """``H`` at the phase-space point ``z = (q..., p...)``."""
        return float(self._numeric(self.H, params)(z))

    def simulate(self, z0: Sequence[float], t_span: Tuple[float, float], params: Optional[Mapping[str, float]] = None,
                 t_eval: Optional[np.ndarray] = None, rtol: float = 1e-11, atol: float = 1e-13):
        """Integrate Hamilton's equations (DOP853) from ``z0 = (q..., p...)``; returns the SciPy solution."""
        from scipy.integrate import solve_ivp
        qd, pd = self.equations()
        f = self._numeric(qd + pd, params)
        return solve_ivp(lambda t, z: np.asarray(f(z), dtype=float), t_span, np.asarray(z0, float), method="DOP853",
                         rtol=rtol, atol=atol, t_eval=t_eval)


# ============================================================================ variational integrators
@dataclass
class VariationalTrajectory:
    """Output of :func:`variational_integrator`: positions ``q[k]`` at ``t[k]``, momenta ``p[k]`` and the energy
    ``sum v dL/dv - L`` at the step midpoints ``t_mid`` (which oscillates but does not drift)."""

    t: np.ndarray
    q: np.ndarray
    p: np.ndarray
    t_mid: np.ndarray
    energy: np.ndarray


def variational_integrator(principle: ActionPrinciple, q0: Sequence[float], v0: Sequence[float], h: float,
                           n_steps: int, params: Optional[Mapping[str, float]] = None, *,
                           scheme: str = "midpoint") -> VariationalTrajectory:
    """Integrate a mechanical system by making the *discrete* action ``sum_k L_d(q_k, q_{k+1})`` stationary.

    ``L_d`` is ``h L((q_k + q_{k+1})/2, (q_{k+1} - q_k)/h)`` (``scheme='midpoint'``) or the trapezoidal average
    (``'trapezoid'``). The discrete Euler-Lagrange equations ``D_2 L_d(q_{k-1}, q_k) + D_1 L_d(q_k, q_{k+1}) = 0``
    give a symplectic, momentum-preserving map of second order; ``(q_1)`` follows from matching the initial
    momentum ``p_0 = dL/dv(q_0, v_0)``. Implicit equations are solved by Newton's method.
    """
    L, qs, vs, t = principle._jets()
    if scheme not in ("midpoint", "trapezoid"):
        raise ValueError("scheme must be 'midpoint' or 'trapezoid'")
    n = len(qs)
    pars = {**principle.parameters, **(params or {})}
    pnames = sorted({s.name for s in L.free_symbols} - {s.name for s in qs + vs} - {principle.coords[0]})
    if any(k not in pars for k in pnames):
        raise KeyError(f"give numeric values for the parameters {[k for k in pnames if k not in pars]}")
    if t in L.free_symbols:
        raise NotImplementedError("explicitly time-dependent Lagrangians are not supported")
    psym = {s.name: s for s in L.free_symbols if s.name in pnames}
    ps = [psym[k] for k in pnames]
    pv = [float(pars[k]) for k in pnames]
    a = sp.symbols(f"a0:{n}", real=True)
    b = sp.symbols(f"b0:{n}", real=True)
    hs = sp.Symbol("h", positive=True)
    vel = {v: (bb - aa) / hs for v, aa, bb in zip(vs, a, b)}
    if scheme == "midpoint":
        Ld = hs * L.xreplace({**vel, **{q: (aa + bb) / 2 for q, aa, bb in zip(qs, a, b)}})
    else:
        Ld = hs / 2 * (L.xreplace({**vel, **{q: aa for q, aa in zip(qs, a)}})
                       + L.xreplace({**vel, **{q: bb for q, bb in zip(qs, b)}}))
    D1 = [sp.diff(Ld, x) for x in a]
    D2 = [sp.diff(Ld, x) for x in b]
    J = sp.Matrix(D1).jacobian(b)                          # d(D1)/d(q_{k+1}), the Newton Jacobian
    args = list(a) + list(b) + [hs] + ps
    fD1 = sp.lambdify(args, D1, "numpy")
    fD2 = sp.lambdify(args, D2, "numpy")
    fJ = sp.lambdify(args, J, "numpy")
    dLdv = sp.lambdify(qs + vs + ps, [sp.diff(L, v) for v in vs], "numpy")
    energy = sp.lambdify(qs + vs + ps, sum(v * sp.diff(L, v) for v in vs) - L, "numpy")

    def newton(F, Jf, x):
        x = np.array(x, float)
        for _ in range(60):
            r = F(x)
            if np.max(np.abs(r)) < 1e-13:
                return x
            x = x - np.linalg.solve(np.atleast_2d(Jf(x)), r)
        raise RuntimeError("discrete Euler-Lagrange solve did not converge: reduce h")

    q = np.zeros((n_steps + 1, n))
    q[0] = np.asarray(q0, float)
    p0 = np.asarray(dLdv(*q[0], *np.asarray(v0, float), *pv), dtype=float).reshape(n)
    d1 = lambda qa, qb: np.asarray(fD1(*qa, *qb, h, *pv), float).reshape(n)
    d2 = lambda qa, qb: np.asarray(fD2(*qa, *qb, h, *pv), float).reshape(n)
    jac = lambda qa, qb: np.asarray(fJ(*qa, *qb, h, *pv), float).reshape(n, n)
    q[1] = newton(lambda x: p0 + d1(q[0], x), lambda x: jac(q[0], x), q[0] + h * np.asarray(v0, float))
    for k in range(1, n_steps):
        q[k + 1] = newton(lambda x: d2(q[k - 1], q[k]) + d1(q[k], x), lambda x: jac(q[k], x), 2 * q[k] - q[k - 1])
    p = np.zeros_like(q)
    for k in range(n_steps):
        p[k] = -d1(q[k], q[k + 1])
    p[n_steps] = d2(q[n_steps - 1], q[n_steps])
    vmid = np.diff(q, axis=0) / h
    qmid = 0.5 * (q[1:] + q[:-1])
    E = np.array([float(energy(*qm, *vm, *pv)) for qm, vm in zip(qmid, vmid)])
    tt = np.arange(n_steps + 1) * h
    return VariationalTrajectory(tt, q, p, 0.5 * (tt[1:] + tt[:-1]), E)


# ============================================================================ library of named actions
_ACTIONS: Dict[str, Dict[str, Any]] = {
    "wave": dict(L="rho*u_t**2/2 - T*u_x**2/2", fields=("u",), coords=("x", "t"), params=dict(rho=1.0, T=1.0),
                 doc="vibrating string: rho u_tt = T u_xx"),
    "wave_2d": dict(L="rho*u_t**2/2 - T*(u_x**2 + u_y**2)/2", fields=("u",), coords=("x", "y", "t"),
                    params=dict(rho=1.0, T=1.0), doc="membrane: rho u_tt = T (u_xx + u_yy)"),
    "klein_gordon": dict(L="(u_t**2 - u_x**2)/2 - m**2*u**2/2", fields=("u",), coords=("x", "t"),
                         params=dict(m=1.0), doc="u_tt - u_xx + m^2 u = 0"),
    "phi4": dict(L="(u_t**2 - u_x**2)/2 - lam*(u**2 - 1)**2/4", fields=("u",), coords=("x", "t"),
                 params=dict(lam=1.0), doc="u_tt - u_xx = lam (u - u^3); kinks"),
    "sine_gordon": dict(L="(u_t**2 - u_x**2)/2 - (1 - cos(u))", fields=("u",), coords=("x", "t"), params={},
                        doc="u_tt - u_xx + sin u = 0; solitons"),
    "beam": dict(L="rho_A*w_t**2/2 - EI*w_xx**2/2", fields=("w",), coords=("x", "t"),
                 params=dict(rho_A=1.0, EI=1.0), doc="Euler-Bernoulli beam: rho_A w_tt + EI w_xxxx = 0"),
    "kdv": dict(L="phi_x*phi_t/2 + phi_x**3 - phi_xx**2/2", fields=("phi",), coords=("x", "t"), params={},
                doc="potential KdV, u = phi_x: u_t + 6 u u_x + u_xxx = 0 (second-order Lagrangian)"),
    "nls": dict(L="I*(psibar*psi_t - psi*psibar_t)/2 - psibar_x*psi_x/2 + g*(psibar*psi)**2/2",
                fields=("psi", "psibar"), coords=("x", "t"), params=dict(g=1.0),
                doc="i psi_t + psi_xx/2 + g |psi|^2 psi = 0 (psibar is the independent conjugate field)"),
    "poisson": dict(L="(u_x**2 + u_y**2)/2 + rho*u", fields=("u",), coords=("x", "y"), params=dict(rho=0.0),
                    doc="Laplacian u = rho (Dirichlet principle)"),
    "minimal_surface": dict(L="sqrt(1 + u_x**2 + u_y**2)", fields=("u",), coords=("x", "y"), params={},
                            doc="area functional of a graph z = u(x, y): minimal-surface equation"),
    "harmonic_oscillator": dict(L="m*q_t**2/2 - k*q**2/2", fields=("q",), coords=("t",),
                                params=dict(m=1.0, k=1.0), doc="m q'' + k q = 0"),
    "pendulum": dict(L="m*l**2*theta_t**2/2 + m*g*l*cos(theta)", fields=("theta",), coords=("t",),
                     params=dict(m=1.0, l=1.0, g=9.81), doc="m l^2 theta'' + m g l sin(theta) = 0"),
    "kepler": dict(L="m*(x_t**2 + y_t**2)/2 + k*m/sqrt(x**2 + y**2)", fields=("x", "y"), coords=("t",),
                   params=dict(m=1.0, k=1.0), doc="planar Kepler problem, potential -k m / r"),
}


def available_actions() -> Dict[str, str]:
    """Names and one-line descriptions of the Lagrangians in :func:`named_action`."""
    return {k: v["doc"] for k, v in _ACTIONS.items()}


def named_action(name: str, **parameters: float) -> ActionPrinciple:
    """A ready-made :class:`ActionPrinciple` (see :func:`available_actions`); keyword arguments override the
    default parameter values.

    >>> named_action('sine_gordon').euler_lagrange().strings()
    ['-u_tt + u_xx - sin(u) = 0']
    """
    key = name.lower().replace("-", "_").replace(" ", "_")
    if key not in _ACTIONS:
        raise KeyError(f"unknown action {name!r}; available: {sorted(_ACTIONS)}")
    spec = _ACTIONS[key]
    unknown = set(parameters) - set(spec["params"])
    if unknown:
        raise TypeError(f"{name!r} has parameters {sorted(spec['params'])}; got {sorted(unknown)}")
    return ActionPrinciple(spec["L"], spec["fields"], spec["coords"], {**spec["params"], **parameters})