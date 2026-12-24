"""Abstract-index tensor calculus and backend-differentiable tensor PDEs.

Design
------
* Equations are written in LaTeX with abstract indices and parsed by
  :mod:`physresearch.core._tensor_parser` into a tree. A binder assigns every index
  label to an index space, finds dummy (contracted) indices and checks
  variance, so ill-typed equations fail at compile time with a clear message.
* Numerical residuals never touch Cadabra. Each equation is expanded component
  by component with an exact SymPy engine (covariant derivatives, metric
  raising and lowering, symmetric packing and the Leibniz rule fall out of the
  algebra), identically-zero and proportional components are pruned, and the
  remaining scalar expressions are evaluated on the active PhysResearch backend, with
  the backend's autodiff supplying the field derivatives.
* Cadabra (optional, ``physresearch[field-theory]``) is used for abstract algebra:
  canonicalisation, dummy renaming, Fierz/Clifford manipulations. Every call
  runs in a private, freshly created Cadabra scope, so properties declared by
  one context (or one call) can never leak into another.
"""
from __future__ import annotations

import ast
import itertools
import keyword
import math
import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from physresearch.core._tensor_parser import (
    Add, Box, Deriv, Div, Equation, Func, Index, Mul, Node, Num, Pow, Ref, Sym,
    TensorParseError, TensorParser, split_equations,
)
from physresearch.core.pde_residual import PDEResidual, register_pde

_SYMMETRIES = (None, "symmetric", "antisymmetric", "riemann")

_GREEK_NAMES = frozenset(
    "alpha beta gamma delta epsilon varepsilon zeta eta theta vartheta iota kappa "
    "lambda mu nu xi pi varpi rho varrho sigma varsigma tau upsilon phi varphi chi "
    "psi omega Gamma Delta Theta Lambda Xi Pi Sigma Upsilon Phi Psi Omega".split()
)


def _identifier(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]", "", name)
    if not cleaned or not cleaned[0].isalpha():
        cleaned = "field" + cleaned
    return cleaned


def _latex_name(name: str) -> str:
    return "\\" + name if name in _GREEK_NAMES else name


# =============================================================================
# declarations
# =============================================================================
@dataclass(frozen=True)
class TensorIndexSpaceSpec:
    """Declaration for a finite-dimensional abstract index space."""

    name: str
    dimension: int
    metric_symmetry: Optional[int] = 1
    metric_name: Optional[str] = "g"
    coordinates: Tuple[str, ...] = ()
    signature: Optional[Tuple[int, ...]] = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("Index-space name must be a non-empty string.")
        if not isinstance(self.dimension, int) or isinstance(self.dimension, bool) or self.dimension <= 0:
            raise ValueError("Index-space dimension must be a positive integer.")
        if self.metric_symmetry not in (None, -1, 0, 1):
            raise ValueError("metric_symmetry must be None, -1, 0, or 1.")
        if (self.metric_name is None) != (self.metric_symmetry is None):
            raise ValueError("Set both metric_name and metric_symmetry, or set both to None.")
        if self.coordinates and (
            len(self.coordinates) != self.dimension
            or any(not isinstance(axis, str) or not axis for axis in self.coordinates)
        ):
            raise ValueError("Coordinates must contain one non-empty name per dimension.")
        if self.signature is not None and (
            len(self.signature) != self.dimension
            or any(value not in (-1, 1) for value in self.signature)
        ):
            raise ValueError("signature must contain one +1 or -1 entry per dimension.")


@dataclass(frozen=True)
class TensorFieldSpec:
    """Tensor field slot types and optional symmetry / Cadabra conventions."""

    name: str
    slots: Tuple[Tuple[str, str], ...] = ()
    symmetry: Any = None
    commutation_group: int = 0
    conventions: Optional[Mapping[str, Any]] = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("Tensor field name must be a non-empty string.")
        if any(
            not isinstance(space, str) or not space or variance not in ("up", "down")
            for space, variance in self.slots
        ):
            raise ValueError("Each tensor slot must be declared as (index_space, 'up'|'down').")
        if not isinstance(self.commutation_group, int) or isinstance(self.commutation_group, bool):
            raise ValueError("commutation_group must be an integer.")
        if self.symmetry not in _SYMMETRIES:
            raise ValueError(
                f"Unknown symmetry {self.symmetry!r}; use None, 'symmetric', 'antisymmetric' or 'riemann'."
            )
        if self.symmetry == "riemann" and len(self.slots) != 4:
            raise ValueError("Riemann symmetry requires four slots from the same index space.")
        if self.symmetry is not None:
            if len(self.slots) < 2 or len({space for space, _ in self.slots}) != 1:
                raise ValueError("A symmetric tensor needs at least two slots, all in one index space.")
            if len({variance for _, variance in self.slots}) != 1:
                raise ValueError(
                    f"Tensor {self.name!r}: {self.symmetry} symmetry needs all slots with the same "
                    "variance (a mixed-variance tensor has no slot-exchange symmetry); declare it "
                    "with all slots 'down' or all 'up' and raise/lower with the metric."
                )


@dataclass(frozen=True)
class CadabraIndex:
    """Typed abstract index used to construct expressions."""

    name: str
    space: str
    variance: str

    def __neg__(self):
        return CadabraIndex(self.name, self.space, "down" if self.variance == "up" else "up")


# =============================================================================
# scalar helpers (sympy)
# =============================================================================
def _sympy():
    try:
        import sympy
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Tensor components need sympy: `pip install sympy`.") from exc
    return sympy


def _scalar_functions():
    sp = _sympy()
    return {
        "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "sinh": sp.sinh, "cosh": sp.cosh,
        "tanh": sp.tanh, "exp": sp.exp, "log": sp.log, "sqrt": sp.sqrt, "abs": sp.Abs,
        "Abs": sp.Abs, "atan": sp.atan,
    }


def _to_sympy(value, symbols: Mapping[str, Any]):
    """Convert a number, sympy object or restricted Python/LaTeX-ish string to sympy."""
    sp = _sympy()
    if isinstance(value, sp.Basic):
        return value
    if isinstance(value, bool):
        raise ValueError("Boolean values are not valid tensor components.")
    if callable(value):  # e.g. ``lambda r, th: r**2``: called with the coordinate symbols
        import inspect
        names = list(inspect.signature(value).parameters)
        missing = [n for n in names if n not in symbols]
        if missing:
            raise ValueError(f"Callable component uses unknown coordinate(s) {missing}.")
        return _to_sympy(value(*[symbols[n] for n in names]), symbols)
    if hasattr(value, "item") and getattr(value, "ndim", None) == 0:
        value = value.item()
    if isinstance(value, int):
        return sp.Integer(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Tensor components must be finite.")
        return sp.Rational(repr(value))
    if not isinstance(value, str):
        raise TypeError(f"Unsupported tensor component {value!r}.")
    text = value.replace("^", "**").strip()
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Cannot parse tensor component {value!r}.") from exc
    funcs = _scalar_functions()

    def walk(node):
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
                and not isinstance(node.value, bool):
            return _to_sympy(node.value, symbols)
        if isinstance(node, ast.Name):
            if node.id in symbols:
                return symbols[node.id]
            if node.id == "pi":
                return sp.pi
            if node.id == "E":
                return sp.E
            raise ValueError(f"Unbound symbol {node.id!r} in tensor component {value!r}.")
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            inner = walk(node.operand)
            return -inner if isinstance(node.op, ast.USub) else inner
        if isinstance(node, ast.BinOp):
            left, right = walk(node.left), walk(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
            if isinstance(node.op, ast.Pow):
                return left ** right
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id in funcs and len(node.args) == 1 and not node.keywords:
            return funcs[node.func.id](walk(node.args[0]))
        raise ValueError(f"Unsupported operation in tensor component {value!r}.")

    return walk(tree)


def _flatten_nested(value):
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from _flatten_nested(item)
    else:
        yield value


# =============================================================================
# symmetric packing
# =============================================================================
def _inverse_index(index, shape):
    if not shape:
        return ()
    result = [0] * len(shape)
    for pos in range(len(shape) - 1, -1, -1):
        result[pos] = index % shape[pos]
        index //= shape[pos]
    return tuple(result)


def _permutation_sign(values) -> int:
    sign, values = 1, list(values)
    for i in range(len(values)):
        for j in range(i + 1, len(values)):
            if values[i] > values[j]:
                sign = -sign
    return sign


def _canonical_component(symmetry, indices):
    """Return ``(canonical_indices, sign)``, or ``None`` if identically zero."""
    indices = tuple(indices)
    if symmetry == "symmetric":
        return tuple(sorted(indices)), 1
    if symmetry == "antisymmetric":
        if len(set(indices)) != len(indices):
            return None
        return tuple(sorted(indices)), _permutation_sign(indices)
    if symmetry == "riemann":
        a, b, c, d = indices
        if a == b or c == d:
            return None
        sign = 1
        if a > b:
            a, b, sign = b, a, -sign
        if c > d:
            c, d, sign = d, c, -sign
        if (c, d) < (a, b):
            a, b, c, d = c, d, a, b
        return (a, b, c, d), sign
    return indices, 1


def _pack_tensor(spec, shape, enabled: bool = True, cyclic: bool = False):
    """Independent-channel layout of one tensor field.

    Returns ``(entries, representatives)``: ``entries[flat] = (channel, sign)``
    where ``channel`` is ``None`` for an identically-zero component, an ``int``,
    or ``("combo", key, ((channel, coefficient), ...))`` for a component fixed
    by the first Bianchi identity (``cyclic=True``). ``representatives[channel]``
    is the canonical index tuple. A packable tensor with *no* independent
    component (an antisymmetric rank-2 field in one dimension) has zero
    channels.
    """
    total = math.prod(shape) if shape else 1
    packable = (
        enabled and spec.symmetry in ("symmetric", "antisymmetric", "riemann")
        and len(shape) >= 2 and len({space for space, _ in spec.slots}) == 1
    )
    if not packable:
        return (
            tuple((flat, 1) for flat in range(total)),
            tuple(_inverse_index(flat, shape) for flat in range(total)),
        )
    canonicals = [_canonical_component(spec.symmetry, _inverse_index(f, shape)) for f in range(total)]
    eliminated = set()
    if cyclic and spec.symmetry == "riemann":
        eliminated = {
            c[0] for c in canonicals
            if c is not None and len(set(c[0])) == 4 and tuple(c[0]) == tuple(sorted(c[0]))
        }
    channels, representatives = {}, []
    for canonical in canonicals:
        if canonical is None:
            continue
        key = canonical[0]
        if key not in channels and key not in eliminated:
            channels[key] = len(channels)
            representatives.append(key)
    entries = []
    for canonical in canonicals:
        if canonical is None:
            entries.append((None, 0))
            continue
        key, sign = canonical
        if key in eliminated:
            a, b, c, d = key
            combo = ((channels[(a, c, b, d)], 1), (channels[(a, d, b, c)], -1))
            entries.append((("combo", key, combo), sign))
        else:
            entries.append((channels[key], sign))
    return tuple(entries), tuple(representatives)


# =============================================================================
# bound (typed) equations
# =============================================================================
@dataclass
class BoundEquation:
    """A parsed equation with every index typed; ``lhs - rhs`` is the residual."""

    source: str
    lhs: Node
    rhs: Node
    free: Tuple[CadabraIndex, ...] = ()
    rhs_conv: Tuple[Any, ...] = ()

    def __str__(self) -> str:
        return _print_cadabra(self.lhs) + " - (" + _print_cadabra(self.rhs) + ")"


def _print_number(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    from fractions import Fraction
    frac = Fraction(value).limit_denominator(10**6)
    if abs(float(frac) - value) < 1e-15 * max(1.0, abs(value)):
        return f"\\frac{{{frac.numerator}}}{{{frac.denominator}}}"
    return repr(float(value))


def _print_index_group(indices: Sequence[Index], variance: str) -> str:
    labels = [_latex_name(i.label) for i in indices if i.variance == variance]
    return ("^" if variance == "up" else "_") + "{" + " ".join(labels) + "}" if labels else ""


def _print_cadabra(node: Node) -> str:
    if isinstance(node, Num):
        return _print_number(node.value)
    if isinstance(node, Sym):
        return _latex_name(node.name)
    if isinstance(node, Ref):
        return _latex_name(node.name) + _print_index_group(node.indices, "up") \
            + _print_index_group(node.indices, "down")
    if isinstance(node, Add):
        out = ""
        for k, (sign, term) in enumerate(node.terms):
            body = _print_cadabra(term)
            if isinstance(term, Add):
                body = "(" + body + ")"
            out += (" - " if sign < 0 else (" + " if k else "")) + body
        return out
    if isinstance(node, Mul):
        parts = []
        for f in node.factors:
            text = _print_cadabra(f)
            parts.append("(" + text + ")" if isinstance(f, Add) else text)
        return " ".join(parts)
    if isinstance(node, Div):
        return "(" + _print_cadabra(node.num) + ")*(" + _print_cadabra(node.den) + ")**(-1)"
    if isinstance(node, Pow):
        return "(" + _print_cadabra(node.base) + ")**(" + _print_cadabra(node.exp) + ")"
    if isinstance(node, Func):
        return "\\" + node.name + "{" + _print_cadabra(node.arg) + "}"
    if isinstance(node, Deriv):
        op = "\\partial" if node.kind == "partial" else "\\nabla"
        marker = "^" if node.index.variance == "up" else "_"
        return f"{op}{marker}{{{_latex_name(node.index.label)}}}{{{_print_cadabra(node.operand)}}}"
    if isinstance(node, Box):
        return "\\partial_{\\mu}{\\partial^{\\mu}{" + _print_cadabra(node.operand) + "}}"
    raise TypeError(type(node).__name__)


# =============================================================================
# the context
# =============================================================================
class CadabraTensorContext:
    """Declare index spaces and tensor fields, then compile equations on them.

    Numerical compilation is pure SymPy/NumPy. Cadabra is imported only by the
    abstract-algebra helpers (:meth:`expression`, :meth:`simplify`,
    :meth:`canonicalize`) and runs in a private scope per call.
    """

    def __init__(self, *, raise_lower_indices: bool = False):
        # When True, an index written with a different variance than declared
        # (``F^{mu nu}`` for a ``(down, down)`` field, ``A_mu B_mu``) is
        # rewritten with the space's metric instead of being rejected.
        self.raise_lower_indices = bool(raise_lower_indices)
        self.index_spaces: Dict[str, TensorIndexSpaceSpec] = {}
        self.tensor_specs: Dict[str, TensorFieldSpec] = {}
        self._metric_components: Dict[str, Any] = {}
        self._bound_components: Dict[str, Any] = {}
        self._levi_civita: Dict[str, str] = {}

    # -- declarations ---------------------------------------------------------
    @staticmethod
    def _load_cadabra():
        try:
            import cadabra2
        except ImportError as exc:
            raise ImportError(
                "Cadabra support is optional. Install `physresearch[field-theory]` "
                "or the official Cadabra2 package."
            ) from exc
        return cadabra2

    def add_index_space(
        self, name: str, dimension: int, *, metric_symmetry: Optional[int] = 1,
        metric_name: Optional[str] = "g", coordinates: Sequence[str] = (),
        signature: Optional[Sequence[int]] = None, metric_components: Any = None,
    ) -> TensorIndexSpaceSpec:
        if name in self.index_spaces:
            raise ValueError(f"Index space {name!r} is already declared.")
        coordinates = tuple(coordinates)
        existing = {c for spec in self.index_spaces.values() for c in spec.coordinates}
        if existing.intersection(coordinates):
            raise ValueError(
                f"Coordinate names must be unique; duplicates: {sorted(existing.intersection(coordinates))}."
            )
        spec = TensorIndexSpaceSpec(
            name, dimension, metric_symmetry, metric_name, coordinates,
            None if signature is None else tuple(signature),
        )
        if metric_components is not None:
            if spec.metric_name is None:
                raise ValueError("metric_components needs a metric (metric_name is None).")
            rows = list(_flatten_nested(metric_components))
            if len(rows) != dimension * dimension:
                raise ValueError("Metric component arrays must be square and match the space dimension.")
            self._metric_components[name] = metric_components
        self.index_spaces[name] = spec
        if metric_components is not None:
            self._metric_sympy(name)  # validate symmetry / singularity immediately
        return spec

    def add_tensor(
        self, name: str, slots: Sequence[Tuple[str, str]] = (), *, symmetry: Any = None,
        commutation_group: int = 0, conventions: Optional[Mapping[str, Any]] = None,
    ) -> TensorFieldSpec:
        if name in self.tensor_specs:
            raise ValueError(f"Tensor field {name!r} is already declared.")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9]*", name):
            raise ValueError(f"Tensor name {name!r} must be alphanumeric and start with a letter.")
        normalized = tuple((space, variance) for space, variance in slots)
        for space, variance in normalized:
            if space not in self.index_spaces:
                raise ValueError(f"Tensor {name!r} refers to undeclared index space {space!r}.")
            if variance not in ("up", "down"):
                raise ValueError(f"Tensor slot variance must be 'up' or 'down', got {variance!r}.")
        for space in self.index_spaces.values():
            if name in space.coordinates:
                raise ValueError(f"Tensor name {name!r} collides with a coordinate name.")
        spec = TensorFieldSpec(name, normalized, symmetry, commutation_group, dict(conventions or {}))
        self.tensor_specs[name] = spec
        return spec

    def add_vector(self, name: str, index_space: str, *, variance: str = "up"):
        return self.add_tensor(name, ((index_space, variance),))

    def add_spinor(
        self, name: str, spinor_space: str, *, variance: str = "down", dimension: int,
        spinor_type: str, anticommuting: bool = True,
    ):
        return self.add_tensor(
            name, ((spinor_space, variance),),
            commutation_group=1 if anticommuting else 0,
            conventions={"cadabra_properties": (
                ("Spinor", f"dimension={dimension}, type={spinor_type}"),
                ("AntiCommuting" if anticommuting else "Commuting", None),
            )},
        )

    def add_clifford_generator(
        self, name: str, vector_space: str, *, variance: str = "up",
        metric_name: Optional[str] = None,
    ):
        return self.add_tensor(
            name, ((vector_space, variance),),
            conventions={"cadabra_properties": (
                ("GammaMatrix", f"metric={metric_name or self.index_spaces[vector_space].metric_name}"),
            )},
        )

    def index(self, name: str, space: str, variance: str = "up") -> CadabraIndex:
        if space not in self.index_spaces:
            raise KeyError(f"Index space {space!r} has not been declared.")
        if variance not in ("up", "down"):
            raise ValueError("variance must be 'up' or 'down'.")
        return CadabraIndex(name, space, variance)

    def apply(self, name: str, *indices: CadabraIndex):
        if name not in self.tensor_specs:
            raise KeyError(f"Tensor {name!r} has not been declared.")
        spec = self.tensor_specs[name]
        if len(indices) != len(spec.slots):
            raise ValueError(f"Tensor {name!r} has rank {len(spec.slots)}, received {len(indices)} indices.")
        for (space, variance), index in zip(spec.slots, indices):
            if not isinstance(index, CadabraIndex):
                raise TypeError("Tensor indices must be created with context.index().")
            if index.space != space:
                raise TypeError(
                    f"Tensor {name!r} slot received an index from the wrong space; "
                    f"expected {space!r}, got {index.space!r}."
                )
            if index.variance != variance:
                raise TypeError(
                    f"Tensor {name!r} slot requires a {variance} index: it requires "
                    f"{variance} variance in space {space!r}."
                )
        ups = [i.name for i, (_, v) in zip(indices, spec.slots) if v == "up"]
        downs = [i.name for i, (_, v) in zip(indices, spec.slots) if v == "down"]
        text = _latex_name(name)
        if ups:
            text += "^{" + " ".join(_latex_name(u) for u in ups) + "}"
        if downs:
            text += "_{" + " ".join(_latex_name(d) for d in downs) + "}"
        return self.expression(text)

    def bind_components(self, name: str, components: Any) -> None:
        """Bind explicit (possibly coordinate dependent) components to a tensor.

        Bound tensors are not network outputs. Components may be numbers or
        strings such as ``"r**2*sin(th)**2"``; nested lists / arrays are
        flattened in row-major order.
        """
        if name not in self.tensor_specs:
            raise KeyError(f"Tensor {name!r} has not been declared.")
        spec = self.tensor_specs[name]
        shape = tuple(self.index_spaces[s].dimension for s, _ in spec.slots)
        flat = list(_flatten_nested(components))
        expected = math.prod(shape) if shape else 1
        if len(flat) != expected:
            raise ValueError(f"Bound tensor {name!r} has {len(flat)} components; expected {expected}.")
        self._bound_components[name] = components

    # -- metric & geometry (sympy) ---------------------------------------------
    def _coordinate_symbols(self):
        sp = _sympy()
        return {c: sp.Symbol(c, real=True) for s in self.index_spaces.values() for c in s.coordinates}

    def _metric_sympy(self, space: str):
        """``(metric, inverse, coordinate symbols)`` of a space as sympy objects."""
        sp = _sympy()
        if space not in self.index_spaces:
            raise KeyError(f"Index space {space!r} has not been declared.")
        spec = self.index_spaces[space]
        n = spec.dimension
        symbols = [sp.Symbol(c, real=True) for c in spec.coordinates]
        table = {c: s for c, s in zip(spec.coordinates, symbols)}
        if space in self._metric_components:
            flat = [_to_sympy(e, table) for e in _flatten_nested(self._metric_components[space])]
            metric = sp.Matrix(n, n, flat)
        elif spec.signature is not None:
            metric = sp.diag(*spec.signature)
        else:
            metric = sp.eye(n)
        if spec.metric_symmetry == 1 and sp.simplify(metric - metric.T) != sp.zeros(n, n):
            raise ValueError(f"Metric of index space {space!r} is not symmetric.")
        if sp.simplify(metric.det()) == 0:
            raise ValueError(f"Metric component array of index space {space!r} is singular.")
        inverse = metric.inv(method="LU").applyfunc(sp.simplify)
        return metric, inverse, symbols

    @staticmethod
    def _sympy_component(expression):
        sp = _sympy()
        expression = sp.simplify(expression)
        if expression == 0:
            return 0.0
        if expression.is_number and expression.is_real:
            return float(expression)
        return sp.sstr(expression)

    def add_levi_civita(self, space: str, name: Optional[str] = None) -> str:
        """Declare the Levi-Civita connection of ``space`` and bind its components.

        ``Gamma^{a}_{b c} = 1/2 g^{a d} (d_b g_{d c} + d_c g_{d b} - d_d g_{b c})``
        is computed with sympy from the metric and bound as a tensor with slots
        ``(up, down, down)``. Use ``connections={space: name}`` or
        ``connections="levi-civita"`` so ``\\nabla`` is metric compatible and
        torsion free. Returns the tensor name.
        """
        if space in self._levi_civita:
            return self._levi_civita[space]
        sp = _sympy()
        metric, inverse, symbols = self._metric_sympy(space)
        n = self.index_spaces[space].dimension
        if not symbols:
            raise ValueError(f"Index space {space!r} needs declared coordinates for a connection.")
        comps = []
        for a, b, c in itertools.product(range(n), repeat=3):
            total = sum(
                inverse[a, d] * (sp.diff(metric[d, c], symbols[b]) + sp.diff(metric[d, b], symbols[c])
                                 - sp.diff(metric[b, c], symbols[d]))
                for d in range(n)
            )
            comps.append(self._sympy_component(total / 2))
        name = name or f"Gamma{_identifier(space)}"
        self.add_tensor(name, ((space, "up"), (space, "down"), (space, "down")),
                        conventions={"levi_civita": space})
        self.bind_components(name, comps)
        self._levi_civita[space] = name
        return name

    def _metric_is_constant(self, space: str) -> bool:
        metric, inverse, symbols = self._metric_sympy(space)
        free = set(symbols)
        return not any(e.free_symbols & free for e in list(metric) + list(inverse))

    def _resolve_connections(self, connections) -> Dict[str, str]:
        sentinels = {"levi-civita", "levi_civita", "levicivita"}
        if isinstance(connections, str):
            if connections.lower() not in sentinels:
                raise ValueError(
                    "connections must be a mapping {index_space: tensor_name} or 'levi-civita'."
                )
            spaces = [s for s, spec in self.index_spaces.items() if spec.coordinates and spec.metric_name]
            if not spaces:
                raise ValueError("connections='levi-civita' needs an index space with a metric and coordinates.")
            connections = {s: "levi-civita" for s in spaces}
        resolved = {}
        for space, value in dict(connections or {}).items():
            if space not in self.index_spaces:
                raise ValueError(f"connections names undeclared index space {space!r}.")
            if isinstance(value, str) and value.lower() in sentinels:
                value = self.add_levi_civita(space)
            spec = self.tensor_specs.get(value)
            if spec is None or spec.slots != ((space, "up"), (space, "down"), (space, "down")):
                raise ValueError(
                    f"Connection {value!r} must be a tensor with slots (up, down, down) in space {space!r}."
                )
            resolved[space] = value
        return resolved

    # -- parsing & binding -----------------------------------------------------
    def _parser(self, parameters: Iterable[str] = ()):
        tensors = {name: len(spec.slots) for name, spec in self.tensor_specs.items()}
        for spec in self.index_spaces.values():
            if spec.metric_name and spec.metric_name not in tensors:
                tensors[spec.metric_name] = 2
        tensors.setdefault("delta", 2)
        coordinates = {c for spec in self.index_spaces.values() for c in spec.coordinates}
        return TensorParser(tensors, coordinates, parameters)

    def _metric_spaces(self, name: str) -> List[str]:
        return [s for s, spec in self.index_spaces.items() if spec.metric_name == name]

    def parse_equations(self, equations, connections=None, parameters: Iterable[str] = ()):
        """Parse and type-check equations; returns :class:`BoundEquation` objects."""
        resolved = self._resolve_connections(connections) if connections else {}
        sources = (equations,) if isinstance(equations, str) else tuple(equations)
        parser = self._parser(parameters)
        bound = []
        for source in sources:
            if not isinstance(source, str) or not source.strip():
                raise ValueError("Tensor equations must be non-empty strings.")
            for chunk in split_equations(source):
                try:
                    equation = parser.parse_equation(chunk)
                    equation.lhs = _expand_boxes(equation.lhs, self, resolved)
                    equation.rhs = _expand_boxes(equation.rhs, self, resolved)
                    bound.append(_Binder(self, resolved).bind_equation(equation))
                except TensorParseError as error:
                    raise ValueError(str(error)) from error
        if not bound:
            raise ValueError("No tensor equations were given.")
        return tuple(bound)

    # kept for API symmetry with earlier releases
    def _prepare_sources(self, equations, connections=None):
        return tuple((e.lhs, e.rhs, e) for e in self.parse_equations(equations, connections))

    def free_indices(self, expression) -> Tuple[CadabraIndex, ...]:
        """Free indices (name, space, variance) of an equation, string or Cadabra ``Ex``."""
        if isinstance(expression, BoundEquation):
            return expression.free
        text = str(expression)
        parser = self._parser()
        try:
            if "=" in text:
                eq = parser.parse_equation(text)
                eq.lhs, eq.rhs = _expand_boxes(eq.lhs, self, {}), _expand_boxes(eq.rhs, self, {})
                return _Binder(self, {}).bind_equation(eq, check_connections=False).free
            node = _expand_boxes(parser.parse_expression(text), self, {})
        except TensorParseError as error:
            raise ValueError(str(error)) from error
        binder = _Binder(self, {})
        binder.assign_spaces([node])
        return binder.free_of(node)

    # -- Cadabra layer (private scope per call) --------------------------------
    def expression(self, source: str):
        """Return a Cadabra ``Ex`` for ``source`` (no algorithm applied)."""
        return self._scoped(source, ())

    def canonicalize(self, expression):
        return self._scoped(str(expression), ("canonicalise", "rename_dummies", "collect_terms"))

    def simplify(self, source: str, *, algorithms=("canonicalise", "rename_dummies", "collect_terms")):
        return self._scoped(source, tuple(algorithms))

    def _scoped(self, source: str, algorithms: Sequence[str]):
        if not isinstance(source, str) or not source.strip():
            raise ValueError("Cadabra expression must be a non-empty string.")
        cdb = self._load_cadabra()
        parser = self._parser()
        try:
            tree = _expand_boxes(parser.parse_expression(source), self, {})
        except TensorParseError as error:
            raise ValueError(str(error)) from error
        binder = _Binder(self, {})
        binder.assign_spaces([tree])
        binder.free_of(tree)  # type-checks the expression
        labels: Dict[str, List[str]] = {}
        tensors, pinned = set(), set()
        for node in _walk(tree):
            if isinstance(node, Ref):
                tensors.add(node.name)
            for idx in _indices_of(node):
                if idx.pin is not None:
                    pinned.add(idx.label)
                else:
                    labels.setdefault(idx.space, [])
                    if idx.label not in labels[idx.space]:
                        labels[idx.space].append(idx.label)
        text = _print_cadabra(tree)
        return _run_cadabra(
            cdb, self, labels, tensors, pinned, text, algorithms,
        )

    # -- results ----------------------------------------------------------------
    def _slot_shape(self, name):
        return tuple(self.index_spaces[s].dimension for s, _ in self.tensor_specs[name].slots)


def _walk(node: Node):
    yield node
    for child in _children(node):
        yield from _walk(child)


def _children(node: Node):
    if isinstance(node, Add):
        return [t for _, t in node.terms]
    if isinstance(node, Mul):
        return list(node.factors)
    if isinstance(node, Div):
        return [node.num, node.den]
    if isinstance(node, Pow):
        return [node.base, node.exp]
    if isinstance(node, Func):
        return [node.arg]
    if isinstance(node, (Deriv, Box)):
        return [node.operand]
    return []


def _indices_of(node: Node):
    if isinstance(node, Ref):
        return list(node.indices)
    if isinstance(node, Deriv):
        return [node.index]
    return []


def _run_cadabra(cdb, ctx, labels, tensors, pinned, text, algorithms):
    """Declare properties in a *fresh* kernel scope and run algorithms.

    Cadabra looks up its kernel as ``__cdbkernel__`` in the calling frame, so
    every Cadabra call must be made directly from this function.
    """
    __cdbkernel__ = cdb.create_scope()  # noqa: F841  (read by cadabra2 through the frame)
    used = {l for ls in labels.values() for l in ls}
    reserved = used | pinned | {c for s in ctx.index_spaces.values() for c in s.coordinates}
    pool = [c for c in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ" if c not in reserved]
    fresh: Dict[str, List[str]] = {}

    def spare(space: str, count: int) -> List[str]:
        have = fresh.setdefault(space, [])
        while len(have) < count:
            if not pool:
                raise ValueError("Ran out of spare Cadabra index labels.")
            have.append(pool.pop(0))
        return have[:count]

    for name in tensors:
        spec = ctx.tensor_specs.get(name)
        if spec is not None:
            for space in {s for s, _ in spec.slots}:
                spare(space, sum(1 for s, _ in spec.slots if s == space))
    metric_spaces = {s: spec.metric_name for s, spec in ctx.index_spaces.items()
                     if spec.metric_name and (s in labels or any(
                         ctx.tensor_specs[t].slots and any(sl[0] == s for sl in ctx.tensor_specs[t].slots)
                         for t in tensors if t in ctx.tensor_specs))}
    for space in metric_spaces:
        spare(space, 2)
    for space in set(labels) | set(fresh):
        spec = ctx.index_spaces[space]
        names = [_latex_name(l) for l in labels.get(space, [])] + fresh.get(space, [])
        values = spec.coordinates or tuple(str(i) for i in range(spec.dimension))
        cdb.Indices(cdb.Ex("{" + ",".join(names) + "}"),
                    cdb.Ex(f"name={_identifier(space)}, values={{{','.join(values)}}}, position=independent"))
    for coordinate in sorted(pinned):
        if any(coordinate in s.coordinates for s in ctx.index_spaces.values()):
            cdb.Coordinate(cdb.Ex(coordinate))
    cdb.PartialDerivative(cdb.Ex(r"\partial{#}"))
    cdb.Derivative(cdb.Ex(r"\nabla{#}"))

    def pattern(name, spec, variances=None):
        counters: Dict[str, int] = {}
        ups, downs = [], []
        for space, variance in spec.slots:
            k = counters.get(space, 0)
            counters[space] = k + 1
            (ups if variance == "up" else downs).append(fresh[space][k])
        text = _latex_name(name)
        if ups:
            text += "^{" + " ".join(ups) + "}"
        if downs:
            text += "_{" + " ".join(downs) + "}"
        return text

    for name in tensors:
        spec = ctx.tensor_specs.get(name)
        if spec is None:
            continue
        shape_pattern = pattern(name, spec)
        if spec.symmetry in ("symmetric", "antisymmetric"):
            (cdb.Symmetric if spec.symmetry == "symmetric" else cdb.AntiSymmetric)(cdb.Ex(shape_pattern))
        elif spec.symmetry == "riemann":
            cdb.RiemannTensor(cdb.Ex(shape_pattern))
        if spec.commutation_group:
            cdb.AntiCommuting(cdb.Ex(_latex_name(name)))
        for prop, options in (spec.conventions or {}).get("cadabra_properties", ()):
            target = f"{_latex_name(name)}_{{#}}" if prop == "GammaMatrix" else _latex_name(name)
            fn = getattr(cdb, prop, None)
            if not callable(fn):
                raise ValueError(f"Cadabra does not provide property {prop!r}.")
            fn(cdb.Ex(target)) if options is None else fn(cdb.Ex(target), cdb.Ex(options))
    for space, mname in metric_spaces.items():
        p, q = fresh[space][:2]
        cdb.Metric(cdb.Ex(f"{mname}_{{{p} {q}}}"))
        cdb.InverseMetric(cdb.Ex(f"{mname}^{{{p} {q}}}"))
    result = cdb.Ex(text)
    for algorithm in algorithms:
        fn = getattr(cdb, algorithm, None)
        if not callable(fn):
            raise ValueError(f"Cadabra does not provide algorithm {algorithm!r}.")
        fn(result)
    return result


# =============================================================================
# binder: index spaces, variance, contractions
# =============================================================================
class _Binder:
    """Assigns spaces to index labels and annotates nodes with their index structure.

    After binding, every node has ``free`` (tuple of ``(label, variance, space)``),
    ``dummies`` (labels summed at this node) and ``mpairs`` (contractions of two
    same-variance indices through the metric, only with ``raise_lower_indices``).
    """

    def __init__(self, context: CadabraTensorContext, connections: Mapping[str, str]):
        self.ctx = context
        self.connections = dict(connections)
        self.label_space: Dict[str, str] = {}
        self._fresh = 0

    # -- space assignment ------------------------------------------------------
    def _coordinate_spaces(self, token: str) -> List[str]:
        return [s for s, spec in self.ctx.index_spaces.items() if token in spec.coordinates]

    def assign_spaces(self, roots: Sequence[Node]):
        nodes = [n for r in roots for n in _walk(r)]
        # 1. declared tensors fix the space of their labels
        for node in nodes:
            if isinstance(node, Ref) and node.name in self.ctx.tensor_specs:
                spec = self.ctx.tensor_specs[node.name]
                self._reorder(node, spec)
                for idx, (space, _) in zip(node.indices, spec.slots):
                    self._set(idx, space)
        # 2. metric / delta refs and derivatives inherit from partners
        for _ in range(4):
            for node in nodes:
                if isinstance(node, Ref) and node.name not in self.ctx.tensor_specs:
                    self._metric_ref(node)
        for node in nodes:
            if isinstance(node, Deriv):
                self._deriv_index(node)
        for node in nodes:
            if isinstance(node, Ref) and node.name not in self.ctx.tensor_specs:
                self._metric_ref(node, final=True)

    def _reorder(self, node: Ref, spec: TensorFieldSpec):
        ups = [i for i in node.indices if i.variance == "up"]
        downs = [i for i in node.indices if i.variance == "down"]
        want_up = sum(1 for _, v in spec.slots if v == "up")
        if len(ups) == want_up and len(downs) == len(spec.slots) - want_up:
            ordered, ui, di = [], iter(ups), iter(downs)
            for _, variance in spec.slots:
                ordered.append(next(ui) if variance == "up" else next(di))
            node.indices = tuple(ordered)
            return
        if not self.ctx.raise_lower_indices:
            declared = ", ".join(f"{v}:{s}" for s, v in spec.slots)
            raise TensorParseError(
                f"Tensor {node.name!r} is declared with slots ({declared}) but written with "
                f"{len(ups)} upper and {len(downs)} lower indices; write it with the declared "
                "variance or create the context with raise_lower_indices=True."
            )
        node.indices = tuple(ups + downs)  # positional assignment to slots

    def _set(self, idx: Index, space: str):
        if idx.label.isdigit():
            idx.space = space
            if int(idx.label) >= self.ctx.index_spaces[space].dimension:
                raise TensorParseError(f"Index {idx.label} is outside index space {space!r}.")
            idx.pin = int(idx.label)
            return
        coords = self.ctx.index_spaces[space].coordinates
        if idx.label in coords:
            idx.space, idx.pin = space, coords.index(idx.label)
            return
        previous = self.label_space.get(idx.label)
        if previous is not None and previous != space:
            raise TensorParseError(
                f"Index label {idx.label!r} is used in index spaces {previous!r} and {space!r}; "
                "use distinct labels for distinct spaces."
            )
        self.label_space[idx.label] = space
        idx.space = space

    def _fill(self, idx: Index, space: Optional[str]):
        if idx.space is not None:
            return True
        if idx.label.isdigit() or self._coordinate_spaces(idx.label):
            return False
        known = self.label_space.get(idx.label) or space
        if known:
            self._set(idx, known)
            return True
        return False

    def _metric_ref(self, node: Ref, final: bool = False):
        spaces = self._metric_spaces_for(node)
        space = None
        for idx in node.indices:
            if idx.space is None and idx.label in self.label_space:
                self._set(idx, self.label_space[idx.label])
        known = {i.space for i in node.indices if i.space}
        if len(known) == 1:
            space = known.pop()
        elif len(spaces) == 1:
            space = spaces[0]
        elif final and not known:
            raise TensorParseError(
                f"Cannot tell which index space {node.name!r} refers to; "
                "contract it with a typed tensor index."
            )
        if space is None:
            return
        if space not in spaces:
            raise TensorParseError(f"{node.name!r} is not a metric (or delta) of index space {space!r}.")
        for idx in node.indices:
            if idx.space is None:
                self._set(idx, space)

    def _metric_spaces_for(self, node: Ref) -> List[str]:
        if node.name == "delta" and not self.ctx._metric_spaces("delta"):
            return list(self.ctx.index_spaces)
        spaces = self.ctx._metric_spaces(node.name)
        if not spaces:
            raise TensorParseError(f"Unknown tensor {node.name!r}.")
        return spaces

    def _deriv_index(self, node: Deriv):
        idx = node.index
        if idx.space is not None:
            return
        if idx.label.isdigit():
            candidates = [s for s, spec in self.ctx.index_spaces.items() if spec.coordinates]
            if len(candidates) != 1:
                raise TensorParseError(
                    f"Derivative index {idx.label!r} is ambiguous; use a coordinate name."
                )
            self._set(idx, candidates[0])
            return
        owners = self._coordinate_spaces(idx.label)
        if owners and idx.label not in self.label_space:
            self._set(idx, owners[0])
            return
        if idx.label in self.label_space:
            self._set(idx, self.label_space[idx.label])
            return
        candidates = [s for s, spec in self.ctx.index_spaces.items() if spec.coordinates]
        if len(candidates) == 1:
            self._set(idx, candidates[0])
            return
        raise TensorParseError(
            f"Cannot tell which coordinate space the derivative index {idx.label!r} belongs to; "
            "contract it with a typed tensor index or use a coordinate name."
        )

    # -- structure analysis ----------------------------------------------------
    def bind_equation(self, equation: Equation, check_connections: bool = True) -> BoundEquation:
        self.assign_spaces([equation.lhs, equation.rhs])
        left, right = self.free_of(equation.lhs), self.free_of(equation.rhs)
        conv = ()
        if isinstance(equation.rhs, Num) and equation.rhs.value == 0:
            free = left
        else:
            if {(a.name, a.space) for a in left} != {(a.name, a.space) for a in right}:
                raise TensorParseError(
                    f"Both sides of {equation.source!r} must have the same free indices: "
                    f"{[a.name for a in left]} versus {[a.name for a in right]}."
                )
            target = {a.name: a.variance for a in left}
            conv = tuple((a.name, a.space, a.variance, target[a.name]) for a in right
                         if a.variance != target[a.name])
            if conv and not self.ctx.raise_lower_indices:
                raise TensorParseError(
                    f"The two sides of {equation.source!r} carry the same index with different "
                    "variance; enable raise_lower_indices or raise/lower it with the metric."
                )
            free = left
        if check_connections:
            for node in itertools.chain(_walk(equation.lhs), _walk(equation.rhs)):
                self._check_nabla(node)
        return BoundEquation(equation.source, equation.lhs, equation.rhs, free, conv)

    def _check_nabla(self, node):
        if isinstance(node, Deriv) and node.kind == "nabla":
            space = node.index.space
            if space not in self.connections:
                raise TensorParseError(
                    f"\\nabla needs a connection for index space {space!r}: pass "
                    "connections={space: tensor_name} or connections='levi-civita'."
                )
            for inner in _walk(node.operand):
                for idx in _indices_of(inner):
                    if idx.pin is not None and idx.space == space:
                        raise TensorParseError(
                            "Explicit components (e.g. A^{x}) are not supported inside a covariant "
                            "derivative; use an index label and contract it."
                        )

    def free_of(self, node: Node):
        self._analyze(node)
        return tuple(CadabraIndex(l, s, v) for l, v, s in node.free)

    def _contract(self, entries, where: str):
        """entries: (label, variance, space, owner) -> (free, dummies, mpairs)."""
        groups: Dict[str, list] = {}
        for entry in entries:
            groups.setdefault(entry[0], []).append(entry)
        free, dummies, mpairs = [], [], []
        for label, items in groups.items():
            if len(items) == 1:
                free.append((label, items[0][1], items[0][2]))
                continue
            if len(items) > 2:
                raise TensorParseError(f"Index {label!r} appears more than twice in {where}.")
            (_, v1, s1, o1), (_, v2, s2, o2) = items
            if s1 != s2:
                raise TensorParseError(f"Index {label!r} contracts across index spaces {s1!r} and {s2!r}.")
            if v1 != v2:
                dummies.append((label, s1))
            elif self.ctx.raise_lower_indices and self.ctx.index_spaces[s1].metric_name:
                if o1 == o2:
                    raise TensorParseError(f"Index {label!r} repeats with the same variance in {where}.")
                dummies.append((label, s1))
                mpairs.append((label, s1, v1, o1, o2))
            else:
                raise TensorParseError(
                    f"Index {label!r} is contracted with the same variance in {where}; contract one "
                    "upper with one lower index (or enable raise_lower_indices)."
                )
        return tuple(free), tuple(dummies), tuple(mpairs)

    def _analyze(self, node: Node):
        if hasattr(node, "free"):
            return
        node.free, node.dummies, node.mpairs = (), (), ()
        if isinstance(node, (Num, Sym)):
            return
        if isinstance(node, Ref):
            self._analyze_ref(node)
            return
        if isinstance(node, Box):
            raise TensorParseError("internal: Box must be expanded before analysis.")
        if isinstance(node, Add):
            first = None
            node.conv = []
            for _, term in node.terms:
                self._analyze(term)
                if first is None:
                    first = term
                    node.free = term.free
                    node.conv.append(())
                    continue
                if {(l, s) for l, _, s in term.free} != {(l, s) for l, _, s in first.free}:
                    raise TensorParseError(
                        "Every additive term must have the same free indices: "
                        f"{[l for l, _, _ in first.free]} versus {[l for l, _, _ in term.free]}."
                    )
                target = {l: v for l, v, _ in first.free}
                differing = tuple((l, s, v, target[l]) for l, v, s in term.free if v != target[l])
                if differing and not self.ctx.raise_lower_indices:
                    raise TensorParseError(
                        "Additive terms carry the same index with different variance; "
                        "enable raise_lower_indices or raise/lower it explicitly with the metric."
                    )
                node.conv.append(differing)
            return
        if isinstance(node, Mul):
            entries = []
            for pos, factor in enumerate(node.factors):
                self._analyze(factor)
                entries.extend((l, v, s, pos) for l, v, s in factor.free)
            node.free, node.dummies, node.mpairs = self._contract(entries, "a product")
            return
        if isinstance(node, Div):
            self._analyze(node.num)
            self._analyze(node.den)
            if node.den.free:
                raise TensorParseError("Cannot divide by an indexed expression.")
            node.free = node.num.free
            return
        if isinstance(node, (Pow, Func)):
            for child in _children(node):
                self._analyze(child)
                if child.free:
                    raise TensorParseError("Powers and functions need index-free (scalar) arguments.")
            return
        if isinstance(node, Deriv):
            self._analyze(node.operand)
            entries = [(l, v, s, 0) for l, v, s in node.operand.free]
            if node.index.pin is None:
                entries.append((node.index.label, node.index.variance, node.index.space, 1))
            node.free, node.dummies, node.mpairs = self._contract(entries, "a derivative")
            return
        raise TypeError(type(node).__name__)

    def _analyze_ref(self, node: Ref):
        if node.name not in self.ctx.tensor_specs:
            self._analyze_metric_ref(node)
            return
        entries = [
            (i.label, i.variance, i.space, k)
            for k, i in enumerate(node.indices) if i.pin is None
        ]
        node.free, node.dummies, node.mpairs = self._contract(entries, f"tensor {node.name!r}")
        for idx in node.indices:
            if idx.pin is None and idx.space is None:
                raise TensorParseError(f"Index {idx.label!r} has no index space.")

    def _analyze_metric_ref(self, node: Ref):
        entries = [(i.label, i.variance, i.space, k) for k, i in enumerate(node.indices) if i.pin is None]
        node.free, node.dummies, node.mpairs = self._contract(entries, f"{node.name!r}")
        spaces = {i.space for i in node.indices}
        if len(spaces) != 1 or None in spaces:
            raise TensorParseError(f"Cannot resolve the index space of {node.name!r}.")
        node.space = spaces.pop()


def _expand_boxes(node: Node, binder_ctx: CadabraTensorContext, connections: Mapping[str, str], counter=[0]) -> Node:
    """Replace ``\\Box X`` by ``D_a D^a X`` (covariant if the space has a connection)."""
    if isinstance(node, Box):
        operand = _expand_boxes(node.operand, binder_ctx, connections)
        spaces = [s for s, spec in binder_ctx.index_spaces.items() if spec.coordinates and spec.metric_name]
        if len(spaces) != 1:
            raise TensorParseError(
                r"\Box needs exactly one index space with coordinates and a metric; "
                r"write \partial_\mu \partial^\mu explicitly."
            )
        space = spaces[0]
        counter[0] += 1
        label = f"q{counter[0]}"
        kind = "nabla" if space in connections else "partial"
        up = Deriv(kind, Index(label, "up", space), operand)
        return Deriv(kind, Index(label, "down", space), up)
    if isinstance(node, Add):
        node.terms = tuple((s, _expand_boxes(t, binder_ctx, connections)) for s, t in node.terms)
    elif isinstance(node, Mul):
        node.factors = tuple(_expand_boxes(f, binder_ctx, connections) for f in node.factors)
    elif isinstance(node, Div):
        node.num = _expand_boxes(node.num, binder_ctx, connections)
        node.den = _expand_boxes(node.den, binder_ctx, connections)
    elif isinstance(node, Pow):
        node.base = _expand_boxes(node.base, binder_ctx, connections)
        node.exp = _expand_boxes(node.exp, binder_ctx, connections)
    elif isinstance(node, Func):
        node.arg = _expand_boxes(node.arg, binder_ctx, connections)
    elif isinstance(node, Deriv):
        node.operand = _expand_boxes(node.operand, binder_ctx, connections)
    return node


# =============================================================================
# symbolic component engine
# =============================================================================
class _Engine:
    """Expands bound equations into scalar SymPy expressions, one per component.

    Field components are undefined SymPy functions ``_ch<k>(coords)`` of the
    coordinates (``k`` is the network output channel), so derivatives, the
    product rule and the chain rule are exact. Bound tensors (metric,
    connection, user components) are explicit expressions.
    """

    def __init__(self, context, connections, parameters, layout):
        sp = _sympy()
        self.sp = sp
        self.ctx = context
        self.connections = dict(connections)
        self.coord_order = tuple(dict.fromkeys(
            c for spec in context.index_spaces.values() for c in spec.coordinates
        ))
        self.coord_symbols = {c: sp.Symbol(c, real=True) for c in self.coord_order}
        self.param_symbols = {n: sp.Symbol(n, real=True) for n in parameters}
        self.symbols = {**self.coord_symbols, **self.param_symbols}
        self.layout = layout
        self._channels: Dict[int, Any] = {}
        self._metric: Dict[str, Any] = {}
        self._bound: Dict[str, list] = {}
        self._memo: Dict[Any, Any] = {}
        self._funcs = _scalar_functions()

    # -- leaves ---------------------------------------------------------------
    def channel(self, k: int):
        if k not in self._channels:
            self._channels[k] = self.sp.Function(f"_ch{k}", real=True)(
                *[self.coord_symbols[c] for c in self.coord_order]
            )
        return self._channels[k]

    def metric(self, space: str):
        if space not in self._metric:
            m, inv, _ = self.ctx._metric_sympy(space)
            self._metric[space] = (m, inv)
        return self._metric[space]

    def _bound_values(self, name):
        if name not in self._bound:
            raw = list(_flatten_nested(self.ctx._bound_components[name]))
            self._bound[name] = [_to_sympy(v, self.symbols) for v in raw]
        return self._bound[name]

    def component(self, name, idx):
        shape = self.ctx._slot_shape(name)
        flat = 0
        for i, size in zip(idx, shape):
            flat = flat * size + i
        if name in self.ctx._bound_components:
            return self._bound_values(name)[flat]
        offset, _, entries = self.layout[name]
        channel, sign = entries[flat]
        if channel is None:
            return self.sp.Integer(0)
        if isinstance(channel, tuple):
            value = sum(coef * self.channel(offset + part) for part, coef in channel[2])
        else:
            value = self.channel(offset + channel)
        return sign * value

    # -- evaluation ------------------------------------------------------------
    def ev(self, node, env):
        key = (id(node), tuple(env[l] for l, _, _ in node.free))
        hit = self._memo.get(key)
        if hit is None:
            value = self._ev(node, env)
            self._memo[key] = hit = (node, value)
        return hit[1]

    def _range(self, space):
        return range(self.ctx.index_spaces[space].dimension)

    def _sum(self, node, env, body):
        if not node.dummies:
            return body(env)
        labels = [l for l, _ in node.dummies]
        total = 0
        for values in itertools.product(*(self._range(s) for _, s in node.dummies)):
            e2 = dict(env)
            e2.update(zip(labels, values))
            total += body(e2)
        return total

    def _ev(self, node, env):
        sp = self.sp
        if isinstance(node, Num):
            return _to_sympy(node.value, {})
        if isinstance(node, Sym):
            if node.name == "pi":
                return sp.pi
            if node.name == "E":
                return sp.E
            return self.symbols[node.name]
        if isinstance(node, Ref):
            return self._sum(node, env, lambda e: self._ref(node, e))
        if isinstance(node, Add):
            total = 0
            for (sign, term), conv in zip(node.terms, node.conv):
                total += sign * self._converted(term, env, conv)
            return total
        if isinstance(node, Mul):
            return self._mul(node, env)
        if isinstance(node, Div):
            return self.ev(node.num, env) / self.ev(node.den, {})
        if isinstance(node, Pow):
            return self.ev(node.base, {}) ** self.ev(node.exp, {})
        if isinstance(node, Func):
            return self._funcs[node.name](self.ev(node.arg, {}))
        if isinstance(node, Deriv):
            return self._sum(node, env, lambda e: self._deriv_with_pairs(node, e))
        raise TypeError(type(node).__name__)

    def _converted(self, term, env, conv):
        if not conv:
            return self.ev(term, env)
        (label, space, _have, target), rest = conv[0], conv[1:]
        m = self.metric(space)[0 if target == "down" else 1]
        total = 0
        for d in self._range(space):
            weight = m[env[label], d]
            if weight == 0:
                continue
            e2 = dict(env)
            e2[label] = d
            total += weight * self._converted(term, e2, rest)
        return total

    def _mul(self, node, env):
        def body(e):
            pairs = node.mpairs
            if not pairs:
                result = 1
                for factor in node.factors:
                    result = result * self.ev(factor, e)
                    if result == 0:
                        return 0
                return result
            total = 0
            for extra in itertools.product(*(self._range(p[1]) for p in pairs)):
                weight, child_env = 1, [e] * len(node.factors)
                for (label, space, var, _o1, o2), kb in zip(pairs, extra):
                    weight = weight * self.metric(space)[0 if var == "up" else 1][e[label], kb]
                    child_env[o2] = {**child_env[o2], label: kb}
                if weight == 0:
                    continue
                result = weight
                for factor, fe in zip(node.factors, child_env):
                    result = result * self.ev(factor, fe)
                total += result
            return total
        return self._sum(node, env, body)

    def _ref(self, node, env):
        values = [i.pin if i.pin is not None else env[i.label] for i in node.indices]
        variances = [i.variance for i in node.indices]
        if node.name in self.ctx.tensor_specs:
            return self._tensor(node.name, values, variances)
        if node.name == "delta" or variances[0] != variances[1]:
            return self.sp.Integer(1 if values[0] == values[1] else 0)
        matrix = self.metric(node.space)[0 if variances[0] == "down" else 1]
        return matrix[values[0], values[1]]

    def _tensor(self, name, values, variances):
        spec = self.ctx.tensor_specs[name]
        for slot, ((space, declared), written) in enumerate(zip(spec.slots, variances)):
            if declared == written:
                continue
            if not self.ctx.index_spaces[space].metric_name:
                raise ValueError(f"Index space {space!r} has no metric to raise or lower indices.")
            m = self.metric(space)[0 if written == "down" else 1]
            total = 0
            for d in self._range(space):
                weight = m[values[slot], d]
                if weight == 0:
                    continue
                v2, w2 = list(values), list(variances)
                v2[slot], w2[slot] = d, declared
                total += weight * self._tensor(name, v2, w2)
            return total
        return self.component(name, tuple(values))

    def _deriv_with_pairs(self, node, env):
        idx = node.index
        if node.mpairs:
            label, space, var, _o1, _o2 = node.mpairs[0]
            total = 0
            for kb in self._range(space):
                weight = self.metric(space)[0 if var == "up" else 1][env[label], kb]
                if weight != 0:
                    total += weight * self._deriv(node, env, kb)
            return total
        dv = idx.pin if idx.pin is not None else env[idx.label]
        return self._deriv(node, env, dv)

    def _deriv(self, node, env, dv):
        idx = node.index
        space = idx.space
        n = self.ctx.index_spaces[space].dimension
        if idx.variance == "up":
            inverse = self.metric(space)[1]
            return sum(
                inverse[dv, nu] * self._lower_deriv(node, env, nu)
                for nu in range(n) if inverse[dv, nu] != 0
            )
        return self._lower_deriv(node, env, dv)

    def _lower_deriv(self, node, env, nu):
        space = node.index.space
        coordinate = self.ctx.index_spaces[space].coordinates[nu]
        value = self.ev(node.operand, env)
        total = self.sp.diff(value, self.coord_symbols[coordinate])
        if node.kind == "partial":
            return total
        connection = self.connections[space]
        for label, variance, s in node.operand.free:
            if s != space:
                continue
            here = env[label]
            for d in self._range(space):
                e2 = dict(env)
                e2[label] = d
                x = self.ev(node.operand, e2)
                if x == 0:
                    continue
                if variance == "up":
                    total += self.component(connection, (here, nu, d)) * x
                else:
                    total -= self.component(connection, (d, nu, here)) * x
        return total

    # -- equations -------------------------------------------------------------
    def residuals(self, equation: BoundEquation):
        free = equation.free
        ranges = [self._range(i.space) for i in free]
        for values in itertools.product(*ranges):
            env = {i.name: v for i, v in zip(free, values)}
            right = self.ev(equation.rhs, env) if not (
                isinstance(equation.rhs, Num) and equation.rhs.value == 0
            ) else 0
            if equation.rhs_conv and right != 0:
                right = self._converted(equation.rhs, env, equation.rhs_conv)
            yield env, self.ev(equation.lhs, env) - right


# =============================================================================
# residual
# =============================================================================
def _leaf_key(expr, sp):
    """``(channel, ((coordinate, count), ...))`` for a field leaf, else ``None``."""
    from sympy.core.function import AppliedUndef
    if isinstance(expr, sp.Derivative):
        base = expr.expr
        if isinstance(base, AppliedUndef) and base.func.__name__.startswith("_ch"):
            counts = sorted((v.name, int(c)) for v, c in expr.variable_count)
            return int(base.func.__name__[3:]), tuple(counts)
    elif isinstance(expr, AppliedUndef) and expr.func.__name__.startswith("_ch"):
        return int(expr.func.__name__[3:]), ()
    return None


class CadabraTensorResidual(PDEResidual):
    """Compile tensor equations into a backend PDE residual.

    Parameters beyond the equations:

    ``pack_symmetries`` -- allocate only independent network channels for
        symmetric / antisymmetric / Riemann tensor fields (default True).
    ``prune_trivial`` -- drop components that simplify to ``0`` and components
        that repeat another one up to a nonzero constant factor (default True).
    ``eliminate_cyclic`` -- for ``riemann`` fields also solve the cyclic
        (first Bianchi) identity so 4D uses 20 channels instead of 21.
    ``point_columns`` -- coordinate names in the order they appear in the
        ``points`` columns, if that differs from the declaration order.
    ``time_coordinate`` -- shortcut for ``point_columns``: move this coordinate
        to the last column.

    Network output layout: the declared, unbound tensor fields in declaration
    order, each flattened row-major (packed to independent components when
    symmetric). ``n_components`` is the total channel count.
    """

    _field_packing: Dict[str, Any] = {}
    _point_columns = None

    @property
    def point_columns(self):
        return self._point_columns if self._point_columns else self.coordinates

    @point_columns.setter
    def point_columns(self, value):
        self._point_columns = tuple(value)

    def __init__(
        self, context, equations, backend, *, parameters=None, connections=None,
        diff_mode="reverse", pack_symmetries=True, prune_trivial=True,
        point_columns=None, time_coordinate=None, eliminate_cyclic=False,
    ):
        super().__init__(backend, diff_mode=diff_mode)
        sp = _sympy()
        self.context = context
        self.pack_symmetries = bool(pack_symmetries)
        self.eliminate_cyclic = bool(eliminate_cyclic)
        self.prune_trivial = bool(prune_trivial)
        self.parameters = dict(parameters or {})
        self.coordinates = tuple(dict.fromkeys(
            c for spec in context.index_spaces.values() for c in spec.coordinates
        ))
        if not self.coordinates:
            raise ValueError("Declare coordinates on an index space before compiling a residual.")
        _validate_parameters(self.parameters, self.coordinates)
        if point_columns is None and time_coordinate is not None:
            if time_coordinate not in self.coordinates:
                raise ValueError(f"time_coordinate {time_coordinate!r} is not a declared coordinate.")
            point_columns = tuple(c for c in self.coordinates if c != time_coordinate) + (time_coordinate,)
        if point_columns is not None:
            if sorted(point_columns) != sorted(self.coordinates):
                raise ValueError(
                    f"point_columns {tuple(point_columns)!r} must be a permutation of the declared "
                    f"coordinates {self.coordinates!r}."
                )
            self.point_columns = tuple(point_columns)
        resolved = context._resolve_connections(connections) if connections else {}
        bound = context.parse_equations(equations, connections, parameters=self.parameters)
        self.output_fields = tuple(
            name for name in context.tensor_specs if name not in context._bound_components
        )
        self._field_offsets, self._field_packing, layout = {}, {}, {}
        channels = 0
        for name in self.output_fields:
            spec = context.tensor_specs[name]
            shape = context._slot_shape(name)
            entries, representatives = _pack_tensor(spec, shape, self.pack_symmetries, cyclic=self.eliminate_cyclic)
            self._field_offsets[name] = (channels, shape, len(representatives))
            self._field_packing[name] = (entries, representatives)
            layout[name] = (channels, shape, entries)
            channels += len(representatives)
        self.n_components = channels
        engine = _Engine(context, resolved, self.parameters, layout)
        expressions, seen, pruned = [], set(), 0
        for equation in bound:
            for _env, expr in engine.residuals(equation):
                expr = sp.expand(sp.sympify(expr))
                if self.prune_trivial:
                    if expr == 0:
                        pruned += 1
                        continue
                    key = self._proportional_key(sp, expr)
                    if key in seen:
                        pruned += 1
                        continue
                    seen.add(key)
                expressions.append(expr)
        if not expressions:
            if pruned:
                raise ValueError(
                    "Every component of the tensor equations is identically zero "
                    f"({pruned} trivial component(s) pruned)."
                )
            raise ValueError("Tensor equations produced no residual components.")
        self.pruned_components = pruned
        self.output_components = len(expressions)
        self._expressions = tuple(expressions)
        leaves = {}
        for expr in expressions:
            for atom in expr.atoms(sp.Derivative, sp.core.function.AppliedUndef):
                key = _leaf_key(atom, sp)
                if key is not None:
                    leaves[atom] = key
        self._leaves = leaves
        self.order = max((sum(c for _, c in key[1]) for key in leaves.values()), default=0)
        self.nonlinear = self._is_nonlinear(sp, expressions, leaves)
        self._funcs = {
            sp.sin: "sin", sp.cos: "cos", sp.exp: "exp", sp.log: "log", sp.tanh: "tanh",
            sp.atan: "atan", sp.Abs: "abs", sp.tan: "tan", sp.sinh: "sinh", sp.cosh: "cosh",
        }

    @staticmethod
    def _proportional_key(sp, expr):
        lead = expr.as_ordered_terms()[0].as_coeff_Mul()[0]
        return sp.expand(expr / lead)

    @staticmethod
    def _is_nonlinear(sp, expressions, leaves) -> bool:
        symbols = {atom: sp.Dummy(f"u{i}") for i, atom in enumerate(leaves)}
        gens = list(symbols.values())
        for expr in expressions:
            replaced = expr.xreplace(symbols)
            present = [g for g in gens if replaced.has(g)]
            if not present:
                continue
            try:
                if sp.Poly(replaced, *present).total_degree() > 1:
                    return True
            except Exception:  # non-polynomial in the fields (sin(u), 1/u, ...)
                return True
        return False

    # -- evaluation ---------------------------------------------------------------
    def _channel_value(self, model_fn, query, channel, cache):
        key = (id(query), "model")
        if key not in cache:
            cache[key] = (query, model_fn(query))
        prediction = cache[key][1]
        if self.n_components == 1 and prediction.ndim == 1:
            return prediction
        if prediction.ndim < 2 or prediction.shape[-1] < self.n_components:
            raise ValueError(
                f"model_fn must return {self.n_components} flattened tensor channels; "
                f"received {tuple(prediction.shape)}."
            )
        return prediction[..., channel]

    def _leaf_function(self, model_fn, channel, axes, closures):
        key = (channel, axes)
        if key in closures:
            return closures[key]
        if not axes:
            function = lambda query: self._channel_value(model_fn, query, channel, {})
        else:
            inner = self._leaf_function(model_fn, channel, axes[:-1], closures)
            column = self.point_columns.index(axes[-1])
            gradient = self.backend.grad(lambda q: self.backend.sum(inner(q)), mode=self.diff_mode)
            function = lambda query, gradient=gradient, column=column: gradient(query)[..., column]
        closures[key] = function
        return function

    def __call__(self, model_fn, points):
        if points.shape[-1] != len(self.coordinates):
            raise ValueError(
                f"Tensor context declares {len(self.coordinates)} coordinates; "
                f"received {points.shape[-1]} columns."
            )
        sp = _sympy()
        backend = self.backend
        coords = {name: points[..., i] for i, name in enumerate(self.point_columns)}
        closures: Dict[Any, Any] = {}
        leaf_values: Dict[Any, Any] = {}
        memo: Dict[Any, Any] = {}
        ones = backend.ones(points.shape[:-1])

        def leaf(atom):
            if atom not in leaf_values:
                channel, counts = self._leaves[atom]
                axes = tuple(name for name, count in counts for _ in range(count))
                axes = tuple(sorted(axes, key=self.point_columns.index))
                leaf_values[atom] = self._leaf_function(model_fn, channel, axes, closures)(points)
            return leaf_values[atom]

        def walk(e):
            if e in memo:
                return memo[e]
            if e.is_Number:
                value = float(e)
            elif e is sp.pi:
                value = math.pi
            elif e is sp.E:
                value = math.e
            elif e.is_Symbol:
                if e.name in coords:
                    value = coords[e.name]
                elif e.name in self.parameters:
                    value = float(self.parameters[e.name])
                else:
                    raise ValueError(f"Unbound symbol {e.name!r} in tensor residual.")
            elif e in self._leaves:
                value = leaf(e)
            elif e.is_Add:
                value = sum(walk(a) for a in e.args[1:]) + walk(e.args[0])
            elif e.is_Mul:
                value = 1.0
                for a in e.args:
                    value = value * walk(a)
            elif e.is_Pow:
                base, exponent = e.args
                value = self._power(walk(base), exponent)
            elif e.func in self._funcs:
                value = self._apply(self._funcs[e.func], walk(e.args[0]))
            else:
                raise ValueError(f"Unsupported operation {e.func.__name__} in tensor residual.")
            memo[e] = value
            return value

        residuals = []
        for expr in self._expressions:
            value = walk(expr)
            residuals.append(value if hasattr(value, "shape") else ones * value)
        return residuals[0] if len(residuals) == 1 else backend.stack(residuals, axis=-1)

    def _power(self, base, exponent):
        sp = _sympy()
        backend = self.backend
        if exponent.is_Integer:
            n = int(exponent)
            if n == 0:
                return 1.0
            if n > 0:
                return base ** n
            return 1.0 / (base ** (-n))
        if exponent == sp.Rational(1, 2):
            return backend.sqrt(base)
        if exponent == sp.Rational(-1, 2):
            return 1.0 / backend.sqrt(base)
        return base ** float(exponent)

    def _apply(self, name, value):
        b = self.backend
        if name == "tan":
            return b.sin(value) / b.cos(value)
        if name == "sinh":
            return (b.exp(value) - b.exp(-value)) * 0.5
        if name == "cosh":
            return (b.exp(value) + b.exp(-value)) * 0.5
        return getattr(b, name)(value)


def _validate_parameters(parameters, coordinates):
    for name, value in parameters.items():
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name) \
                or keyword.iskeyword(name):
            raise ValueError(f"Invalid parameter name {name!r}.")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"Parameter {name!r} must be a finite real number.")
    if set(parameters).intersection(coordinates):
        raise ValueError("Parameter names cannot overlap declared coordinate names.")


# =============================================================================
# public builders
# =============================================================================
def parse_tensor_latex_equations(
    equations: str | Sequence[str],
    context: CadabraTensorContext,
    *,
    parameters: Optional[Mapping[str, float]] = None,
    connections: Optional[Mapping[str, str]] = None,
):
    """Parse and type-check abstract-index equations (no Cadabra needed).

    Returns one :class:`BoundEquation` per equation; ``context.free_indices(eq)``
    lists its free indices and ``str(eq)`` prints ``lhs - (rhs)`` in Cadabra syntax.
    """
    if not isinstance(context, CadabraTensorContext):
        raise TypeError("Tensor LaTeX parsing requires a CadabraTensorContext.")
    coordinates = {c for spec in context.index_spaces.values() for c in spec.coordinates}
    _validate_parameters(dict(parameters or {}), coordinates)
    return context.parse_equations(equations, connections, parameters=tuple(parameters or ()))


def build_tensor_latex_residual(
    equations: str | Sequence[str],
    backend,
    *,
    context: CadabraTensorContext,
    parameters: Optional[Mapping[str, float]] = None,
    connections: Optional[Mapping[str, str]] = None,
    diff_mode: str = "reverse",
    pack_symmetries: bool = True,
    prune_trivial: bool = True,
    point_columns: Optional[Sequence[str]] = None,
    time_coordinate: Optional[str] = None,
    eliminate_cyclic: bool = False,
) -> CadabraTensorResidual:
    """Compile tensor equations into a PhysResearch backend residual.

    ``connections`` may be ``"levi-civita"`` (derived from the metric
    components) or ``{index_space: connection_tensor_name}``.
    """
    if not isinstance(context, CadabraTensorContext):
        raise TypeError("Tensor residual compilation requires a CadabraTensorContext.")
    return CadabraTensorResidual(
        context, equations, backend, parameters=parameters, connections=connections,
        diff_mode=diff_mode, pack_symmetries=pack_symmetries, prune_trivial=prune_trivial,
        point_columns=point_columns, time_coordinate=time_coordinate,
        eliminate_cyclic=eliminate_cyclic,
    )


def register_tensor_latex_pde(
    name: str,
    equations: str | Sequence[str],
    *,
    context: CadabraTensorContext,
    parameters: Optional[Mapping[str, float]] = None,
    connections: Optional[Mapping[str, str]] = None,
    meta: Any = None,
    aliases: Sequence[str] = (),
    overwrite: bool = False,
    pack_symmetries: bool = True,
    prune_trivial: bool = True,
    point_columns: Optional[Sequence[str]] = None,
    time_coordinate: Optional[str] = None,
    eliminate_cyclic: bool = False,
):
    """Register tensor equations in PhysResearch's PDE registry.

    The equations are compiled once at registration to validate them and to
    derive ``order``, ``nonlinear`` and ``n_components``; each instantiation
    recompiles only to apply parameter overrides. Pass ``meta`` to override.
    """
    defaults = dict(parameters or {})
    sources = (equations,) if isinstance(equations, str) else tuple(equations)
    options = dict(
        pack_symmetries=pack_symmetries, prune_trivial=prune_trivial, point_columns=point_columns,
        time_coordinate=time_coordinate, eliminate_cyclic=eliminate_cyclic,
    )
    probe = build_tensor_latex_residual(
        sources, None, context=context, parameters=defaults, connections=connections, **options,
    )

    class RegisteredTensorResidual(PDEResidual):
        def __init__(self, backend, *, diff_mode="reverse", **overrides):
            unknown = set(overrides) - set(defaults)
            if unknown:
                raise TypeError(f"Unknown PDE parameter(s): {sorted(unknown)}.")
            super().__init__(backend, diff_mode=diff_mode)
            self._compiled = build_tensor_latex_residual(
                sources, backend, context=context, parameters={**defaults, **overrides},
                connections=connections, diff_mode=diff_mode, **options,
            )
            self.order = self._compiled.order
            self.nonlinear = self._compiled.nonlinear
            self.n_components = self._compiled.n_components

        def __call__(self, model_fn, points):
            return self._compiled(model_fn, points)

    RegisteredTensorResidual.__name__ = "RegisteredTensorResidual"
    RegisteredTensorResidual.__qualname__ = f"{name}_TensorResidual"
    if meta is None:
        meta = {"order": max(1, probe.order), "nonlinear": probe.nonlinear,
                "n_components": probe.n_components}
    return register_pde(name, RegisteredTensorResidual, meta=meta, aliases=aliases, overwrite=overwrite)


# =============================================================================
# abstract algebra helpers
# =============================================================================
def _run_plain(cdb, properties, source, algorithms):
    __cdbkernel__ = cdb.create_scope()  # noqa: F841  (read by cadabra2 through the frame)
    result = cdb.Ex(source)
    for property_name, pattern in properties:
        fn = getattr(cdb, property_name, None)
        if not callable(fn):
            raise ValueError(f"Cadabra has no property named {property_name!r}.")
        fn(cdb.Ex(pattern))
    for algorithm_name in algorithms:
        fn = getattr(cdb, algorithm_name, None)
        if not callable(fn):
            raise ValueError(f"Cadabra does not provide algorithm {algorithm_name!r}.")
        fn(result)
    return result


def cadabra_simplify(
    expression: str,
    *,
    properties: Iterable[Tuple[str, str]] = (),
    context: Optional[CadabraTensorContext] = None,
    algorithms: Sequence[str] = ("canonicalise", "rename_dummies", "collect_terms"),
) -> str:
    """Canonicalize an expression with Cadabra, in a private scope.

    With ``context`` the declared index spaces, symmetries and metrics apply;
    otherwise only ``properties`` (``("Symmetric", "A_{a b}")``...) do. Nothing
    declared here is visible to any other call.
    """
    if context is not None:
        return str(context.simplify(expression, algorithms=algorithms))
    cdb = CadabraTensorContext._load_cadabra()
    return str(_run_plain(cdb, tuple(properties), expression, tuple(algorithms)))


def cadabra_geometry(context: CadabraTensorContext, index_space: str) -> Mapping[str, Any]:
    """Compute the Levi-Civita geometry of an index space exactly (SymPy).

    Returns a dict of SymPy objects in the coordinates of ``index_space``:
    ``metric``, ``inverse_metric`` (matrices), ``connection[a][b][c]`` =
    ``Gamma^a_{bc}``, ``riemann[a][b][c][d]`` = ``R^a_{bcd}`` with
    ``R^a_{bcd} = d_c Gamma^a_{db} - d_d Gamma^a_{cb} + Gamma^a_{ce}Gamma^e_{db}
    - Gamma^a_{de}Gamma^e_{cb}``, ``ricci[b][d]`` = ``R^a_{bad}`` and
    ``ricci_scalar``. The nested lists index with plain integers.
    """
    if index_space not in context.index_spaces:
        raise KeyError(f"Index space {index_space!r} has not been declared.")
    spec = context.index_spaces[index_space]
    if spec.metric_name is None or not spec.coordinates:
        raise ValueError("Geometry needs a metric and declared coordinates.")
    sp = _sympy()
    metric, inverse, x = context._metric_sympy(index_space)
    n = spec.dimension
    simp = sp.simplify
    gamma = [[[simp(sum(
        inverse[a, d] * (sp.diff(metric[d, c], x[b]) + sp.diff(metric[d, b], x[c])
                         - sp.diff(metric[b, c], x[d])) for d in range(n)) / 2)
        for c in range(n)] for b in range(n)] for a in range(n)]
    riemann = [[[[simp(
        sp.diff(gamma[a][d][b], x[c]) - sp.diff(gamma[a][c][b], x[d])
        + sum(gamma[a][c][e] * gamma[e][d][b] - gamma[a][d][e] * gamma[e][c][b] for e in range(n)))
        for d in range(n)] for c in range(n)] for b in range(n)] for a in range(n)]
    ricci = [[simp(sum(riemann[a][b][a][d] for a in range(n))) for d in range(n)] for b in range(n)]
    scalar = simp(sum(inverse[b, d] * ricci[b][d] for b in range(n) for d in range(n)))
    return {
        "metric": metric, "inverse_metric": inverse, "connection": gamma,
        "riemann": riemann, "ricci": ricci, "ricci_scalar": scalar,
    }


__all__ = [
    "TensorIndexSpaceSpec",
    "TensorFieldSpec",
    "CadabraIndex",
    "CadabraTensorContext",
    "CadabraTensorResidual",
    "BoundEquation",
    "parse_tensor_latex_equations",
    "build_tensor_latex_residual",
    "register_tensor_latex_pde",
    "cadabra_simplify",
    "cadabra_geometry",
]