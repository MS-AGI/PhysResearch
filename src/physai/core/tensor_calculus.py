"""Cadabra-backed abstract tensor calculus and backend-differentiable PDEs.

Cadabra owns tensor declarations, abstract-index algebra, canonicalization,
and component expansion. PhysAI evaluates the resulting scalar component
expressions with its selected autodiff backend.
"""
from __future__ import annotations

import ast
import itertools
import keyword
import math
import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

from physai.core.pde_residual import PDEResidual, register_pde

_GREEK = {
    r"\alpha": "alpha", r"\beta": "beta", r"\gamma": "gamma",
    r"\delta": "delta", r"\epsilon": "epsilon", r"\varepsilon": "varepsilon",
    r"\zeta": "zeta", r"\eta": "eta", r"\theta": "theta",
    r"\vartheta": "vartheta", r"\iota": "iota", r"\kappa": "kappa",
    r"\lambda": "lambda", r"\mu": "mu", r"\nu": "nu",
    r"\xi": "xi", r"\pi": "pi", r"\varpi": "varpi",
    r"\rho": "rho", r"\varrho": "varrho", r"\sigma": "sigma",
    r"\varsigma": "varsigma", r"\tau": "tau", r"\upsilon": "upsilon",
    r"\phi": "phi", r"\varphi": "varphi", r"\chi": "chi",
    r"\psi": "psi", r"\omega": "omega",
    r"\Gamma": "Gamma", r"\Delta": "Delta", r"\Theta": "Theta",
    r"\Lambda": "Lambda", r"\Xi": "Xi", r"\Pi": "Pi",
    r"\Sigma": "Sigma", r"\Upsilon": "Upsilon", r"\Phi": "Phi",
    r"\Psi": "Psi", r"\Omega": "Omega",
}

_GREEK_NAMES = frozenset(_GREEK.values())

_SCALAR_FUNCTIONS = {
    "sin": "sin", "cos": "cos", "tan": "tan", "tanh": "tanh",
    "exp": "exp", "log": "log", "sqrt": "sqrt", "abs": "abs",
    "Abs": "abs",
}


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
    """Tensor field slot types and optional Cadabra symmetry conventions."""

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


@dataclass(frozen=True)
class CadabraIndex:
    """Typed abstract index used to construct Cadabra expressions."""

    name: str
    space: str
    variance: str

    def __neg__(self):
        return CadabraIndex(self.name, self.space, "down" if self.variance == "up" else "up")


def _latex_group(text: str, start: int) -> Tuple[str, int]:
    while start < len(text) and text[start].isspace():
        start += 1
    if start >= len(text):
        raise ValueError("Unexpected end of LaTeX while reading an index group.")
    if text[start] != "{":
        if text[start] == "\\":
            match = re.match(r"\\[A-Za-z]+", text[start:])
            if match:
                return match.group(0), start + len(match.group(0))
        return text[start], start + 1
    depth, pos = 1, start + 1
    while pos < len(text) and depth:
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            depth -= 1
        pos += 1
    if depth:
        raise ValueError("Unclosed index group in tensor LaTeX.")
    return text[start + 1:pos - 1], pos


def _demacro_index_groups(text: str) -> str:
    """Replace Greek macros inside sub/superscript groups by bare names.

    Cadabra declares ``mu`` as an index label, so ``A^{\\mu}`` must be sent as
    ``A^{mu}``; macros outside index groups (``\\partial``) are left alone.
    """
    def fix_group(match):
        body = re.sub(
            r"\\[A-Za-z]+",
            lambda m: " " + _GREEK.get(m.group(0), m.group(0)) + " ",
            match.group(2),
        )
        return match.group(1) + " ".join(body.split())

    text = re.sub(r"([_^]\s*\{)([^{}]*)", lambda m: fix_group(m), text)
    return re.sub(
        r"([_^]\s*)(\\[A-Za-z]+)",
        lambda m: m.group(1) + _GREEK.get(m.group(2), m.group(2)),
        text,
    )


def _index_labels(group: str, allow_numeric: bool = False) -> Tuple[str, ...]:
    labels, pos = [], 0
    while pos < len(group):
        if group[pos].isspace() or group[pos] in ",;":
            pos += 1
        elif group[pos] == "\\":
            match = re.match(r"\\([A-Za-z]+)", group[pos:])
            if not match:
                raise ValueError(f"Unsupported index token near {group[pos:]!r}.")
            macro = "\\" + match.group(1)
            labels.append(_GREEK.get(macro, match.group(1)))
            pos += len(match.group(0))
        elif group[pos].isalpha():
            # An unbraced run `ijk` is three one-letter indices, but a whole
            # word that is a Greek name (``mu``, ``nu``, ...) is one index; this
            # is how Cadabra prints indices and how ``context.index("mu")`` renders.
            word = re.match(r"[A-Za-z]+", group[pos:]).group(0)
            numbered = re.match(r"[A-Za-z]\d+", group[pos:])
            if numbered:
                # Cadabra's own dummy names (``i0``, ``i1``, ...).
                labels.append(numbered.group(0))
                pos += len(numbered.group(0))
            elif word in _GREEK_NAMES:
                labels.append(word)
                pos += len(word)
            else:
                labels.append(group[pos])
                pos += 1
        elif allow_numeric and group[pos].isdigit():
            number = re.match(r"\d+", group[pos:]).group(0)
            labels.append(number)
            pos += len(number)
        else:
            raise ValueError(f"Only symbolic indices are accepted in abstract notation; found {group[pos]!r}.")
    return tuple(labels)


def _identifier(name: str) -> str:
    value = re.sub(r"[^A-Za-z0-9]", "", name)
    if not value or value[0].isdigit():
        value = "field" + value
    return value


def _flatten_nested(value):
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from _flatten_nested(item)
    elif hasattr(value, "tolist"):
        yield from _flatten_nested(value.tolist())
    else:
        yield value


def _split_additive_terms(source: str):
    source = source.replace(r"\left", "").replace(r"\right", "").strip()
    while source.startswith("(") and source.endswith(")"):
        depth, enclosed = 0, True
        for pos, char in enumerate(source):
            depth += char == "("
            depth -= char == ")"
            if depth == 0 and pos != len(source) - 1:
                enclosed = False
                break
        if not enclosed:
            break
        source = source[1:-1].strip()
    terms, start = [], 0
    brace_depth = paren_depth = 0
    for pos, char in enumerate(source):
        if char == "{":
            brace_depth += 1
        elif char == "}":
            brace_depth -= 1
        elif char == "(":
            paren_depth += 1
        elif char == ")":
            paren_depth -= 1
        elif char in "+-" and brace_depth == 0 and paren_depth == 0:
            if pos == start or source[pos - 1] in "+-*/":
                continue
            if char == "-" and pos > 0 and source[pos - 1] in "eE":
                continue
            terms.append(source[start:pos].strip())
            start = pos + 1
    terms.append(source[start:].strip())
    return tuple(term for term in terms if term)


class CadabraTensorContext:
    """Declare tensor fields and operate on them with Cadabra.

    Cadabra is imported only when this context is used. Numerical residuals
    use Cadabra's component evaluator and PhysAI backend autodiff.
    """

    def __init__(self):
        self.index_spaces: Dict[str, TensorIndexSpaceSpec] = {}
        self.tensor_specs: Dict[str, TensorFieldSpec] = {}
        self._index_names: Dict[str, set] = {}
        self._metric_components: Dict[str, Any] = {}
        self._bound_components: Dict[str, Any] = {}
        self._derivative_specs: Dict[str, Tuple[str, str, Optional[str]]] = {}
        self._derivative_names: Dict[Tuple[str, str, Optional[str]], str] = {}
        self._cadabra = None
        self._declared_properties = set()

    @staticmethod
    def _load_cadabra():
        try:
            import cadabra2
        except ImportError as exc:
            raise ImportError(
                "Cadabra support is optional. Install `physai[field-theory]` "
                "or the official Cadabra2 package."
            ) from exc
        return cadabra2

    def add_index_space(
        self,
        name: str,
        dimension: int,
        *,
        metric_symmetry: Optional[int] = 1,
        metric_name: Optional[str] = "g",
        coordinates: Sequence[str] = (),
        signature: Optional[Sequence[int]] = None,
        metric_components: Any = None,
    ) -> TensorIndexSpaceSpec:
        if name in self.index_spaces:
            raise ValueError(f"Index space {name!r} is already declared.")
        coordinates = tuple(coordinates)
        existing = {
            coordinate
            for spec in self.index_spaces.values()
            for coordinate in spec.coordinates
        }
        duplicates = existing.intersection(coordinates)
        if duplicates:
            raise ValueError(f"Coordinate names must be unique; duplicates: {sorted(duplicates)}.")
        spec = TensorIndexSpaceSpec(
            name, dimension, metric_symmetry, metric_name, coordinates,
            None if signature is None else tuple(signature),
        )
        self.index_spaces[name] = spec
        self._index_names[name] = set()
        if metric_components is not None:
            self._metric_components[name] = metric_components
        return spec

    def add_tensor(
        self,
        name: str,
        slots: Sequence[Tuple[str, str]] = (),
        *,
        symmetry: Any = None,
        commutation_group: int = 0,
        conventions: Optional[Mapping[str, Any]] = None,
    ) -> TensorFieldSpec:
        if name in self.tensor_specs:
            raise ValueError(f"Tensor field {name!r} is already declared.")
        normalized = tuple((space, variance) for space, variance in slots)
        for space, variance in normalized:
            if space not in self.index_spaces:
                raise ValueError(f"Tensor {name!r} refers to undeclared index space {space!r}.")
            if variance not in ("up", "down"):
                raise ValueError(f"Tensor slot variance must be 'up' or 'down', got {variance!r}.")
        if symmetry == "riemann" and (
            len(normalized) != 4 or len({space for space, _ in normalized}) != 1
        ):
            raise ValueError("Riemann symmetry requires four slots from the same index space.")
        spec = TensorFieldSpec(
            name, normalized, symmetry, commutation_group, dict(conventions or {}),
        )
        self.tensor_specs[name] = spec
        return spec

    def add_vector(self, name: str, index_space: str, *, variance: str = "up"):
        return self.add_tensor(name, ((index_space, variance),))

    def add_spinor(
        self,
        name: str,
        spinor_space: str,
        *,
        variance: str = "down",
        dimension: int,
        spinor_type: str,
        anticommuting: bool = True,
    ):
        return self.add_tensor(
            name, ((spinor_space, variance),),
            commutation_group=1 if anticommuting else 0,
            conventions={
                "cadabra_properties": (
                    ("Spinor", f"dimension={dimension}, type={spinor_type}"),
                    ("AntiCommuting" if anticommuting else "Commuting", None),
                ),
            },
        )

    def add_clifford_generator(
        self,
        name: str,
        vector_space: str,
        *,
        variance: str = "up",
        metric_name: Optional[str] = None,
    ):
        return self.add_tensor(
            name, ((vector_space, variance),),
            conventions={
                "cadabra_properties": (
                    ("GammaMatrix", f"metric={metric_name or self.index_spaces[vector_space].metric_name}"),
                ),
            },
        )

    def index(self, name: str, space: str, variance: str = "up") -> CadabraIndex:
        if space not in self.index_spaces:
            raise KeyError(f"Index space {space!r} has not been declared.")
        if variance not in ("up", "down"):
            raise ValueError("variance must be 'up' or 'down'.")
        self._index_names[space].add(name)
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
                raise TypeError(f"Tensor {name!r} slot received an index from the wrong space; expected {space!r}, got {index.space!r}.")
            if index.variance != variance:
                raise TypeError(f"Tensor {name!r} slot requires a {variance} index: it requires {variance} variance in space {space!r}.")
            self._index_names[space].add(index.name)
        return self.expression(self._render_tensor(name, spec, tuple(i.name for i in indices)))

    @staticmethod
    def _render_tensor(name: str, spec: TensorFieldSpec, labels: Sequence[str]) -> str:
        source = name
        for variance, marker in (("up", "^"), ("down", "_")):
            values = [
                label for label, (_, slot_variance) in zip(labels, spec.slots)
                if slot_variance == variance
            ]
            if values:
                source += marker + "{" + " ".join(values) + "}"
        return source

    def bind_components(self, name: str, components: Any) -> None:
        if name not in self.tensor_specs:
            raise KeyError(f"Tensor {name!r} has not been declared.")
        if name in self._derivative_specs:
            raise ValueError("Derivative components are generated from their source field.")
        self._bound_components[name] = components

    def partial(
        self,
        field_name: str,
        coordinate_space: Optional[str] = None,
        *,
        coordinate_axis: Optional[str] = None,
    ) -> str:
        if field_name not in self.tensor_specs:
            raise KeyError(f"Tensor field {field_name!r} has not been declared.")
        if coordinate_space is None:
            coordinate_space = next(
                (space for space, _ in self.tensor_specs[field_name].slots
                 if self.index_spaces[space].coordinates),
                next((space for space, spec in self.index_spaces.items() if spec.coordinates), None),
            )
        if coordinate_space not in self.index_spaces or not self.index_spaces[coordinate_space].coordinates:
            raise ValueError("A partial derivative needs a declared coordinate-bearing index space.")
        if coordinate_axis is not None and coordinate_axis not in self.index_spaces[coordinate_space].coordinates:
            raise ValueError(f"Coordinate {coordinate_axis!r} is not declared in {coordinate_space!r}.")
        key = (field_name, coordinate_space, coordinate_axis)
        if key in self._derivative_names:
            return self._derivative_names[key]
        derivative_name = "D" + _identifier(field_name) + str(len(self._derivative_names))
        while derivative_name in self.tensor_specs:
            derivative_name += "D"
        source_spec = self.tensor_specs[field_name]
        slots = source_spec.slots if coordinate_axis is not None else (
            *source_spec.slots, (coordinate_space, "down"),
        )
        self.add_tensor(
            derivative_name, slots,
            conventions={
                "derivative_of": field_name,
                "coordinate_space": coordinate_space,
                "coordinate_axis": coordinate_axis,
            },
        )
        self._derivative_specs[derivative_name] = key[0], coordinate_space, coordinate_axis
        self._derivative_names[key] = derivative_name
        return derivative_name

    def partial_component(self, field_name: str, *indices: CadabraIndex, coordinate_space=None, coordinate_axis=None):
        name = self.partial(field_name, coordinate_space, coordinate_axis=coordinate_axis)
        return self.apply(name, *indices)

    def covariant_derivative(self, field_name: str, *field_indices, derivative_index, connections):
        if field_name not in self.tensor_specs:
            raise KeyError(f"Tensor field {field_name!r} has not been declared.")
        spec = self.tensor_specs[field_name]
        if len(field_indices) != len(spec.slots):
            raise ValueError(f"Tensor {field_name!r} has rank {len(spec.slots)}, received {len(field_indices)} indices.")
        coordinate_space = derivative_index.space
        partial_name = self.partial(field_name, coordinate_space)
        result = self.apply(partial_name, *field_indices, derivative_index)
        for slot, (space, variance) in enumerate(spec.slots):
            connection_name = connections.get(space)
            if connection_name is None or connection_name not in self.tensor_specs:
                raise ValueError(f"No declared connection for field index space {space!r}.")
            dummy_name = self._fresh_index_label(space)
            if variance == "up":
                dummy_down = self.index(dummy_name, space, "down")
                gamma = self.apply(connection_name, field_indices[slot], derivative_index, dummy_down)
                changed = list(field_indices)
                changed[slot] = -dummy_down
                result += gamma * self.apply(field_name, *changed)
            else:
                dummy_up = self.index(dummy_name, space, "up")
                gamma = self.apply(connection_name, dummy_up, derivative_index, field_indices[slot])
                changed = list(field_indices)
                changed[slot] = -dummy_up
                result -= gamma * self.apply(field_name, *changed)
        return self.canonicalize(result)

    def _fresh_index_label(self, space: str) -> str:
        used = self._index_names[space]
        for label in "abcdefghijklnopqrstuvwxyz":
            if label not in used:
                used.add(label)
                return label
        raise ValueError(f"No unused one-letter dummy index remains in space {space!r}.")

    def _property(self, cadabra, name: str, pattern: str, options: Optional[str] = None):
        key = (name, pattern, options)
        if key in self._declared_properties:
            return
        property_fn = getattr(cadabra, name, None)
        if not callable(property_fn):
            raise ValueError(f"Cadabra does not provide property {name!r}.")
        target = cadabra.Ex(pattern)
        try:
            property_fn(target) if options is None else property_fn(target, cadabra.Ex(options))
        except RuntimeError as error:
            # Cadabra keeps properties in process-global state, so an identical
            # declaration made by an earlier context is already in force.
            if "already has" not in str(error):
                raise
        self._declared_properties.add(key)

    def _declare_properties(self):
        cadabra = self._cadabra
        for name, spec in self.index_spaces.items():
            if spec.metric_name:
                self._index_names[name].update(("i0", "i1"))
        for name, spec in self.index_spaces.items():
            # A coordinate name used as an explicit component (``A^{y}``) is a
            # value, not an abstract index label; Cadabra gives it its own
            # Coordinate property, which cannot also be an Indices label.
            labels = self._index_names[name] - set(spec.coordinates)
            if labels:
                values = spec.coordinates or tuple(str(i) for i in range(spec.dimension))
                for coordinate in spec.coordinates:
                    self._property(cadabra, "Coordinate", coordinate)
                self._property(
                    cadabra, "Indices", "{" + ",".join(sorted(labels)) + "}",
                    "values={" + ",".join(map(str, values)) + "}, position=independent",
                )
        for name, spec in self.tensor_specs.items():
            labels = {index: f"i{index}" for index in range(len(spec.slots))}
            pattern = self._render_tensor(name, spec, tuple(labels[i] for i in range(len(spec.slots))))
            if spec.symmetry in ("symmetric", "antisymmetric"):
                prop = "Symmetric" if spec.symmetry == "symmetric" else "AntiSymmetric"
                self._property(cadabra, prop, pattern)
            elif spec.symmetry == "riemann":
                self._property(cadabra, "RiemannTensor", pattern)
            if spec.commutation_group:
                self._property(cadabra, "AntiCommuting", name)
            for prop, options in (spec.conventions or {}).get("cadabra_properties", ()):
                pattern = f"{name}_{{#}}" if prop == "GammaMatrix" else name
                self._property(cadabra, prop, pattern, options)
        for spec in self.index_spaces.values():
            if spec.metric_name:
                self._property(cadabra, "Metric", f"{spec.metric_name}_{{i0 i1}}")
                self._property(cadabra, "InverseMetric", f"{spec.metric_name}^{{i0 i1}}")

    def _collect_index_names(self, source: str):
        aliases = _field_aliases(self)
        for alias, spec in aliases:
            pattern = re.compile(
                re.escape(alias) + r"(?P<groups>(?:\s*[_^]\s*(?:\{[^{}]*\}|\\[A-Za-z]+|[A-Za-z]))+)"
            )
            for match in pattern.finditer(source):
                slots = _order_slot_groups(_read_slot_groups(match.group("groups")), spec)
                for (variance, label), (space, required) in zip(slots, spec.slots):
                    self._index_names[space].add(label)

    def expression(self, source: str):
        if not isinstance(source, str) or not source.strip():
            raise ValueError("Cadabra expression must be a non-empty string.")
        self._cadabra = self._load_cadabra()
        self._collect_index_names(source)
        self._declare_properties()
        return self._cadabra.Ex(source)

    def free_indices(self, expression) -> Tuple[CadabraIndex, ...]:
        term_indices = []
        source = str(expression)
        for term in _split_additive_terms(source):
            counts = {}
            for match in re.finditer(r"([_^])\s*(\{[^{}]*\}|\\[A-Za-z]+|[A-Za-z])", term):
                group, _ = _latex_group(term, match.start(2))
                variance = "up" if match.group(1) == "^" else "down"
                for label in _index_labels(group, allow_numeric=True):
                    if not label.isdigit():
                        counts.setdefault(label, []).append(variance)
            free = {}
            for label, variances in counts.items():
                net = variances.count("up") - variances.count("down")
                if net:
                    spaces = [space for space, labels in self._index_names.items() if label in labels]
                    if len(spaces) != 1 or abs(net) != 1:
                        raise ValueError(f"Cannot determine the unique space/variance for free index {label!r}.")
                    free[label] = (spaces[0], "up" if net > 0 else "down")
            term_indices.append(free)
        if not term_indices:
            return ()
        expected = term_indices[0]
        if any(indices != expected for indices in term_indices[1:]):
            raise ValueError("Every additive term must have the same free indices and variances.")
        return tuple(CadabraIndex(label, space, variance) for label, (space, variance) in expected.items())

    def canonicalize(self, expression):
        cadabra = self._cadabra or self._load_cadabra()
        for name in ("canonicalise", "rename_dummies", "collect_terms"):
            algorithm = getattr(cadabra, name, None)
            if not callable(algorithm):
                raise RuntimeError(f"Cadabra does not provide {name!r}.")
            algorithm(expression)
        return expression

    def simplify(self, source: str, *, algorithms=("canonicalise", "rename_dummies", "collect_terms")):
        expression = self.expression(source)
        for name in algorithms:
            algorithm = getattr(self._cadabra, name, None)
            if not callable(algorithm):
                raise ValueError(f"Cadabra does not provide algorithm {name!r}.")
            algorithm(expression)
        return expression

    def _prepare_sources(self, equations, connections=None):
        sources = (equations,) if isinstance(equations, str) else tuple(equations)
        if not sources or any(not isinstance(item, str) or not item.strip() for item in sources):
            raise ValueError("equations must be a non-empty LaTeX equation or sequence of equations.")
        prepared = []
        connection_map = dict(connections or {})
        for source in sources:
            normalized = _normalize_equation(source)
            if normalized.count("=") != 1:
                raise ValueError(f"Each tensor equation must contain exactly one '=': {source!r}.")
            left, right = normalized.split("=", 1)
            self._collect_index_names(left + " " + right)
            left = _rewrite_derivatives(left, self, connection_map)
            right = _rewrite_derivatives(right, self, connection_map)
            self._collect_index_names(left + " " + right)
            expression = self.expression(_demacro_index_groups(f"({left}) - ({right})"))
            self.canonicalize(expression)
            prepared.append((left, right, expression))
        return tuple(prepared)

    def parse_equations(self, equations: str | Sequence[str]):
        return tuple(item[2] for item in self._prepare_sources(equations))


def _read_slot_groups(groups: str):
    slots, pos = [], 0
    while pos < len(groups):
        while pos < len(groups) and groups[pos].isspace():
            pos += 1
        if pos >= len(groups):
            break
        marker = groups[pos]
        value, pos = _latex_group(groups, pos + 1)
        slots.extend((("up" if marker == "^" else "down"), label) for label in _index_labels(value))
    return slots


def _order_slot_groups(groups, spec):
    by_variance = {
        variance: [label for found_variance, label in groups if found_variance == variance]
        for variance in ("up", "down")
    }
    if len(groups) != len(spec.slots) or any(
        len(by_variance[variance]) != sum(slot_variance == variance for _, slot_variance in spec.slots)
        for variance in by_variance
    ):
        raise ValueError(f"Tensor {spec.name!r} has the wrong number or variance of indices.")
    ordered = []
    for _, variance in spec.slots:
        ordered.append((variance, by_variance[variance].pop(0)))
    return ordered


def _field_aliases(context: CadabraTensorContext):
    aliases = []
    for name, spec in context.tensor_specs.items():
        aliases.append((name, spec))
        for macro, symbol in _GREEK.items():
            if symbol == name:
                aliases.append((macro, spec))
    return sorted(aliases, key=lambda item: len(item[0]), reverse=True)


def _field_reference_at(source: str, start: int, context: CadabraTensorContext):
    while start < len(source) and source[start].isspace():
        start += 1
    for alias, spec in _field_aliases(context):
        if not source.startswith(alias, start):
            continue
        end = start + len(alias)
        groups = []
        pos = end
        while pos < len(source):
            while pos < len(source) and source[pos].isspace():
                pos += 1
            if pos >= len(source) or source[pos] not in "_^":
                break
            marker = source[pos]
            value, pos = _latex_group(source, pos + 1)
            groups.extend((("up" if marker == "^" else "down"), label) for label in _index_labels(value))
        ordered = _order_slot_groups(groups, spec)
        return spec, ordered, pos
    raise ValueError(f"Expected a declared tensor field near {source[start:start + 32]!r}.")


def _render_reference(name: str, spec: TensorFieldSpec, groups):
    return CadabraTensorContext._render_tensor(name, spec, [label for _, label in groups])


def _normalize_equation(source: str):
    if any(token in source for token in ("__", "'", '"', ";")):
        raise ValueError("Python code fragments and unsupported TeX punctuation are not valid tensor equations.")
    normalized = re.sub(
        r"\\begin\{(?:equation|aligned|split)\}|\\end\{(?:equation|aligned|split)\}",
        "", source,
    )
    return normalized.replace(r"\[", "").replace(r"\]", "").strip()


def _rewrite_partial_fractions(source: str):
    source = re.sub(
        r"\\frac\s*\{\s*\\partial\s*\}\s*\{\s*\\partial\s*([A-Za-z])\s*\}",
        lambda match: r"\partial_{" + match.group(1) + "}",
        source,
    )
    source = re.sub(
        r"\\frac\s*\{\s*\\partial\s*\}\s*\{\s*\\partial\s*\{([^{}]+)\}\s*\}",
        lambda match: r"\partial_{" + match.group(1) + "}",
        source,
    )
    # \frac{\partial F}{\partial x} -> \partial_{x} (F). Otherwise Cadabra reads
    # the fraction as the product ``\partial F (\partial x)**(-1)``.
    return re.sub(
        r"\\frac\s*\{\s*\\partial\s*([^{}]+?)\s*\}\s*\{\s*\\partial\s*(?:\{([^{}]+)\}|([A-Za-z]))\s*\}",
        lambda match: r"\partial_{" + (match.group(2) or match.group(3)) + "} " + match.group(1).strip() + " ",
        source,
    )


def _rewrite_derivatives(source: str, context: CadabraTensorContext, connections):
    source = _rewrite_partial_fractions(source)
    operator = re.compile(r"\\(partial|nabla)\s*_\s*(\{[^{}]+\}|\\[A-Za-z]+|[A-Za-z])")
    while True:
        matches = list(operator.finditer(source))
        if not matches:
            return source
        match = matches[-1]
        op = match.group(1)
        derivative_group, _ = _latex_group(source, match.start(2))
        labels = _index_labels(derivative_group)
        if len(labels) != 1:
            raise ValueError("A derivative operator must carry exactly one index.")
        label = labels[0]
        field_start = match.end()
        while field_start < len(source) and source[field_start].isspace():
            field_start += 1
        wrapped = field_start < len(source) and source[field_start] == "{"
        if wrapped:
            field_start += 1
        field_spec, groups, field_end = _field_reference_at(source, field_start, context)
        if wrapped and field_end < len(source) and source[field_end] == "}":
            field_end += 1
        matching_spaces = [space for space, names in context._index_names.items() if label in names]
        if len(matching_spaces) > 1:
            raise ValueError(f"Derivative index {label!r} is ambiguous across index spaces.")
        coordinate_space = matching_spaces[0] if matching_spaces else None
        coordinate_axis = None
        for space, spec in context.index_spaces.items():
            if label in spec.coordinates:
                coordinate_space, coordinate_axis = space, label
                break
        if coordinate_space is None:
            raise ValueError(f"Cannot resolve derivative index {label!r} to an index space or coordinate.")
        derivative_name = context.partial(
            field_spec.name, coordinate_space,
            coordinate_axis=coordinate_axis if label in context.index_spaces[coordinate_space].coordinates else None,
        )
        if coordinate_axis is None:
            groups = list(groups) + [("down", label)]
        if op == "nabla":
            if field_spec.slots and any(space not in connections for space, _ in field_spec.slots):
                raise ValueError(f"No connection declared for covariant derivative in {coordinate_space!r}.")
            replacement = _covariant_derivative_text(
                context, field_spec, groups[:-1] if coordinate_axis is None else groups,
                label, coordinate_space, derivative_name, connections,
            )
        else:
            replacement = _render_reference(
                derivative_name, context.tensor_specs[derivative_name], groups,
            )
        source = source[:match.start()] + replacement + source[field_end:]


def _covariant_derivative_text(context, field_spec, groups, derivative_label, derivative_space, derivative_name, connections):
    source_spec = field_spec
    derivative_spec = context.tensor_specs[derivative_name]
    deriv_groups = list(groups)
    if derivative_label in context.index_spaces[derivative_space].coordinates:
        pass
    else:
        deriv_groups.append(("down", derivative_label))
    terms = [_render_reference(derivative_name, derivative_spec, deriv_groups)]
    for slot, (space, variance) in enumerate(source_spec.slots):
        connection = connections.get(space)
        if connection not in context.tensor_specs:
            if connection is None:
                raise ValueError(f"No connection declared for field index space {space!r}.")
            raise KeyError(f"Connection tensor {connection!r} has not been declared.")
        expected_connection_slots = (
            (space, "up"), (derivative_space, "down"), (space, "down"),
        )
        if context.tensor_specs[connection].slots != expected_connection_slots:
            raise ValueError(
                f"Connection {connection!r} must have slots {expected_connection_slots!r}."
            )
        dummy = context._fresh_index_label(space)
        original = list(groups)
        field_labels = [label for _, label in original]
        if variance == "up":
            gamma = _render_reference(
                connection, context.tensor_specs[connection],
                [("up", field_labels[slot]), ("down", derivative_label), ("down", dummy)],
            )
            field_labels[slot] = dummy
            field = _render_reference(
                source_spec.name, source_spec,
                [(slot_variance, label) for (slot_variance, _), label in zip(original, field_labels)],
            )
            terms.append(f"({gamma}) ({field})")
        else:
            gamma = _render_reference(
                connection, context.tensor_specs[connection],
                [("up", dummy), ("down", derivative_label), ("down", field_labels[slot])],
            )
            field_labels[slot] = dummy
            field = _render_reference(
                source_spec.name, source_spec,
                [(slot_variance, label) for (slot_variance, _), label in zip(original, field_labels)],
            )
            terms.append(f"-({gamma}) ({field})")
    return "(" + " + ".join(terms) + ")"


def _apply_component_rules_exactly(text: str, rules) -> str:
    for lhs, rhs in rules:
        pieces = [re.escape(piece) for piece in re.split(r"\s+", lhs.strip())]
        pattern = r"(?<![A-Za-z0-9_\\])" + r"\s*".join(pieces) + r"(?![A-Za-z0-9_])"
        text = re.sub(pattern, lambda _match, value=rhs: value, text)
    return text


def _component_pattern(name: str, spec: TensorFieldSpec, indices: Sequence[int], context):
    labels = []
    for value, (space, _) in zip(indices, spec.slots):
        values = context.index_spaces[space].coordinates or tuple(str(i) for i in range(context.index_spaces[space].dimension))
        labels.append(str(values[value]))
    return CadabraTensorContext._render_tensor(name, spec, labels)


def _inverse_matrix(matrix):
    rows = [list(map(float, row)) for row in matrix]
    size = len(rows)
    if any(len(row) != size for row in rows):
        raise ValueError("Metric component arrays must be square.")
    augmented = [row + [1.0 if i == j else 0.0 for j in range(size)] for i, row in enumerate(rows)]
    for col in range(size):
        pivot = max(range(col, size), key=lambda row: abs(augmented[row][col]))
        if abs(augmented[pivot][col]) < 1e-14:
            raise ValueError("Metric component array is singular.")
        augmented[col], augmented[pivot] = augmented[pivot], augmented[col]
        scale = augmented[col][col]
        augmented[col] = [value / scale for value in augmented[col]]
        for row in range(size):
            if row != col:
                scale = augmented[row][col]
                augmented[row] = [
                    value - scale * pivot_value
                    for value, pivot_value in zip(augmented[row], augmented[col])
                ]
    return [row[size:] for row in augmented]


def _metric_rules(context):
    rules = []
    for space, matrix in context._metric_components.items():
        spec = context.index_spaces[space]
        if hasattr(matrix, "tolist"):
            matrix = matrix.tolist()
        matrix = [list(row) for row in matrix]
        inverse = _inverse_matrix(matrix)
        coordinates = spec.coordinates or tuple(str(i) for i in range(spec.dimension))
        for i in range(spec.dimension):
            for j in range(spec.dimension):
                rules.append((f"{spec.metric_name}_{{{coordinates[i]} {coordinates[j]}}}", repr(matrix[i][j])))
                rules.append((f"{spec.metric_name}^{{{coordinates[i]} {coordinates[j]}}}", repr(inverse[i][j])))
    return rules


def _replace_braced_macro(source: str, macro: str, function: str):
    search_from = 0
    while True:
        start = source.find(macro, search_from)
        if start < 0:
            return source
        argument_start = start + len(macro)
        while argument_start < len(source) and source[argument_start].isspace():
            argument_start += 1
        if argument_start >= len(source) or source[argument_start] != "{":
            search_from = argument_start
            continue
        argument, end = _latex_group(source, argument_start)
        source = source[:start] + function + "(" + argument + ")" + source[end:]
        search_from = start + len(function) + len(argument) + 2


def _replace_latex_fractions(source: str):
    while True:
        start = source.find(r"\frac")
        if start < 0:
            return source
        numerator_start = start + len(r"\frac")
        while numerator_start < len(source) and source[numerator_start].isspace():
            numerator_start += 1
        numerator, numerator_end = _latex_group(source, numerator_start)
        denominator_start = numerator_end
        while denominator_start < len(source) and source[denominator_start].isspace():
            denominator_start += 1
        denominator, denominator_end = _latex_group(source, denominator_start)
        fraction = "((" + numerator + ")/(" + denominator + "))"
        source = source[:start] + fraction + source[denominator_end:]


def _scalar_latex_to_python(source: str):
    text = str(source).strip()
    text = text.replace(r"\left", "").replace(r"\right", "")
    text = re.sub(r"\\(?:,|;|:|!|quad|qquad)", " ", text)
    text = text.replace(r"\cdot", "*").replace(r"\times", "*")
    text = text.replace(r"\pi", "pi")
    for macro, name in ((r"\sin", "sin"), (r"\cos", "cos"), (r"\tan", "tan"),
                        (r"\tanh", "tanh"), (r"\exp", "exp"), (r"\log", "log"),
                        (r"\sqrt", "sqrt"), (r"\abs", "abs")):
        text = _replace_braced_macro(text, macro, name)
        text = text.replace(macro, name)
    for name in _SCALAR_FUNCTIONS:
        text = re.sub(r"\b" + name + r"\s*\(", name + "@(", text)
    text = _replace_latex_fractions(text)
    text = re.sub(r"\^\s*\{([^{}]+)\}", r"**(\1)", text)
    text = text.replace("{", "(").replace("}", ")")
    text = re.sub(r"(?<=[0-9)])\s+(?=[A-Za-z(])", "*", text)
    text = re.sub(r"(?<=[A-Za-z])\s+(?=[A-Za-z0-9(])", "*", text)
    # Implicit multiplication only after a standalone numeric literal; a digit
    # inside an identifier such as ``physaiDA0c0`` must not be split.
    text = re.sub(r"(?<![A-Za-z0-9_.])(\d+(?:\.\d+)?)(?![eE][+-]?\d)(?=[A-Za-z])", r"\1*", text)
    text = re.sub(r"(?<=\))(?=[A-Za-z0-9])", "*", text)
    text = re.sub(r"\s+", "", text)
    text = text.replace("@(", "(")
    text = text.replace("**", "^")
    text = text.replace("^", "**")
    return text


def _validate_scalar_ast(source: str):
    normalized = _scalar_latex_to_python(source)
    try:
        return ast.parse(normalized, mode="eval").body
    except SyntaxError as exc:
        raise ValueError(f"Cadabra produced an unsupported scalar component {source!r}.") from exc


def _ast_names(node):
    return {item.id for item in ast.walk(node) if isinstance(item, ast.Name)}


def _inverse_index(index, shape):
    if not shape:
        return ()
    result = [0] * len(shape)
    for pos in range(len(shape) - 1, -1, -1):
        result[pos] = index % shape[pos]
        index //= shape[pos]
    return tuple(result)


class CadabraTensorResidual(PDEResidual):
    """Compile Cadabra component expansions into a backend PDE residual."""

    def __init__(self, context, equations, backend, *, parameters=None, connections=None, diff_mode="reverse"):
        super().__init__(backend, diff_mode=diff_mode)
        self.context = context
        self.parameters = dict(parameters or {})
        self.coordinates = tuple(dict.fromkeys(
            coordinate for spec in context.index_spaces.values() for coordinate in spec.coordinates
        ))
        if not self.coordinates:
            raise ValueError("Declare coordinates on an index space before compiling a residual.")
        for name, value in self.parameters.items():
            if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name) or keyword.iskeyword(name):
                raise ValueError(f"Invalid parameter name {name!r}.")
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"Parameter {name!r} must be a finite real number.")
        if set(self.parameters).intersection(self.coordinates):
            raise ValueError("Parameter names cannot overlap declared coordinate names.")
        prepared = context._prepare_sources(equations, connections)
        self.output_fields = tuple(
            name for name in context.tensor_specs
            if name not in context._derivative_specs and name not in context._bound_components
        )
        self._field_offsets = {}
        channels = 0
        for name in self.output_fields:
            spec = context.tensor_specs[name]
            shape = tuple(context.index_spaces[space].dimension for space, _ in spec.slots)
            count = math.prod(shape) if shape else 1
            self._field_offsets[name] = channels, shape, count
            channels += count
        self.n_components = channels
        self._component_symbols = {}
        self._compiled_components = []
        self._bound_component_asts = {}
        self._prepare_bound_components()
        cadabra = context._cadabra
        for left, right, expression in prepared:
            free = context.free_indices(expression)
            free_values = [
                context.index_spaces[index.space].coordinates
                or tuple(str(i) for i in range(context.index_spaces[index.space].dimension))
                for index in free
            ]
            combinations = itertools.product(*free_values) if free_values else [()]
            for values in combinations:
                substitutions = {index.name: value for index, value in zip(free, values)}
                source = _replace_index_labels(str(expression), substitutions)
                component_expression = cadabra.Ex(source)
                rules = self._component_rules()
                if rules:
                    rule_list = cadabra.Ex("[" + ", ".join(f"{lhs} -> {rhs}" for lhs, rhs in rules) + "]")
                    cadabra.evaluate(component_expression, rule_list, simplify=False)
                    # ``evaluate`` expands index sums, but leaves index-free
                    # scalars and bare explicit components such as ``DDA01^{x}``
                    # untouched. Cadabra's ``substitute`` cannot finish the job
                    # because it treats the values ``x``/``y`` of one index set
                    # as interchangeable, so replace the exact leftovers here.
                    component_expression = cadabra.Ex(
                        _apply_component_rules_exactly(str(component_expression), rules)
                    )
                scalar_ast = _validate_scalar_ast(str(component_expression))
                references = {}
                for symbol in _ast_names(scalar_ast):
                    if symbol in self._component_symbols:
                        references[symbol] = ("field", *self._component_symbols[symbol])
                    elif symbol in self.coordinates:
                        references[symbol] = ("coordinate", self.coordinates.index(symbol))
                    elif symbol in self.parameters:
                        references[symbol] = ("parameter", symbol)
                    elif symbol not in _SCALAR_FUNCTIONS and symbol not in ("pi", "E"):
                        raise ValueError(f"Unbound symbol {symbol!r} in Cadabra tensor residual.")
                self._compiled_components.append((scalar_ast, references))
        if not self._compiled_components:
            raise ValueError("Cadabra tensor equations produced no residual components.")
        self.output_components = len(self._compiled_components)
        self.order = max(
            (self._derivative_depth(name) for name in context._derivative_specs),
            default=0,
        )
        self.nonlinear = True

    def _prepare_bound_components(self):
        for name, raw in self.context._bound_components.items():
            spec = self.context.tensor_specs[name]
            shape = tuple(self.context.index_spaces[space].dimension for space, _ in spec.slots)
            expected = math.prod(shape) if shape else 1
            components = tuple(_flatten_nested(raw))
            if len(components) != expected:
                raise ValueError(f"Bound tensor {name!r} has {len(components)} components; expected {expected}.")
            parsed = []
            for component in components:
                if isinstance(component, (int, float)):
                    parsed.append(float(component))
                elif isinstance(component, str):
                    parsed.append(_validate_scalar_ast(component))
                else:
                    raise TypeError("Bound components must be real numbers or scalar LaTeX strings.")
            self._bound_component_asts[name] = tuple(parsed)

    def _component_rules(self):
        rules = _metric_rules(self.context)
        for name, spec in self.context.tensor_specs.items():
            shape = tuple(self.context.index_spaces[space].dimension for space, _ in spec.slots)
            count = math.prod(shape) if shape else 1
            values = self._bound_component_asts.get(name)
            for flat in range(count):
                indices = _inverse_index(flat, shape)
                lhs = _component_pattern(name, spec, indices, self.context)
                if values is not None:
                    value = values[flat]
                    if isinstance(value, (int, float)):
                        rhs = repr(value)
                    else:
                        rhs = _ast_to_cadabra(value)
                else:
                    symbol = "physai" + _identifier(name) + "c" + str(flat)
                    self._component_symbols[symbol] = (name, indices)
                    rhs = symbol
                rules.append((lhs, rhs))
        return rules

    def _derivative_depth(self, name):
        depth, current = 0, name
        while current in self.context._derivative_specs:
            depth += 1
            current = self.context._derivative_specs[current][0]
        return depth

    def _field_value(self, model_fn, points, name, indices):
        if name in self.context._derivative_specs:
            source, coordinate_space, coordinate_axis = self.context._derivative_specs[name]
            if coordinate_axis is None:
                source_indices = indices[:-1]
                coordinate_axis = self.context.index_spaces[coordinate_space].coordinates[indices[-1]]
            else:
                source_indices = indices
            return self._differentiate_component(model_fn, points, source, source_indices, coordinate_axis)
        if name in self._bound_component_asts:
            shape = tuple(self.context.index_spaces[space].dimension for space, _ in self.context.tensor_specs[name].slots)
            flat = 0
            for index, size in zip(indices, shape):
                flat = flat * size + index
            component = self._bound_component_asts[name][flat]
            if isinstance(component, (int, float)):
                value = component
            else:
                value = self._eval_ast(
                    component, {},
                    {axis: points[..., i] for i, axis in enumerate(self.coordinates)},
                    {},
                )
            return value if hasattr(value, "shape") else self.backend.ones(points.shape[:-1]) * value
        offset, shape, _ = self._field_offsets[name]
        flat = 0
        for index, size in zip(indices, shape):
            flat = flat * size + index
        prediction = model_fn(points)
        if self.n_components == 1 and prediction.ndim == 1:
            return prediction
        if prediction.ndim < 2 or prediction.shape[-1] < self.n_components:
            raise ValueError(
                f"model_fn must return {self.n_components} flattened tensor channels; received {prediction.shape}."
            )
        return prediction[..., offset + flat]

    def _differentiate_component(self, model_fn, points, field, indices, coordinate):
        axis = self.coordinates.index(coordinate)
        current = lambda query: self._field_value(model_fn, query, field, indices)
        gradient = self.backend.grad(
            lambda query: self.backend.sum(current(query)),
            mode=self.diff_mode,
        )
        return gradient(points)[..., axis]

    def _eval_ast(self, node, fields, coordinates, parameters):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in fields:
                return fields[node.id]
            if node.id in coordinates:
                return coordinates[node.id]
            if node.id in parameters:
                return parameters[node.id]
            if node.id == "pi":
                return math.pi
            if node.id == "E":
                return math.e
            raise ValueError(f"Unsupported scalar symbol {node.id!r}.")
        if isinstance(node, ast.UnaryOp):
            value = self._eval_ast(node.operand, fields, coordinates, parameters)
            if isinstance(node.op, ast.USub):
                return -value
            if isinstance(node.op, ast.UAdd):
                return value
        if isinstance(node, ast.BinOp):
            left = self._eval_ast(node.left, fields, coordinates, parameters)
            right = self._eval_ast(node.right, fields, coordinates, parameters)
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
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and len(node.args) == 1:
            value = self._eval_ast(node.args[0], fields, coordinates, parameters)
            name = _SCALAR_FUNCTIONS.get(node.func.id)
            if name and callable(getattr(self.backend, name, None)):
                return getattr(self.backend, name)(value)
        raise ValueError(f"Unsupported scalar component operation {type(node).__name__}.")

    def __call__(self, model_fn, points):
        if points.shape[-1] != len(self.coordinates):
            raise ValueError(
                f"Tensor context declares {len(self.coordinates)} coordinates; received {points.shape[-1]} columns."
            )
        coordinate_values = {name: points[..., i] for i, name in enumerate(self.coordinates)}
        residuals = []
        for node, references in self._compiled_components:
            fields = {}
            parameters = {}
            for symbol, reference in references.items():
                if reference[0] == "field":
                    fields[symbol] = self._field_value(model_fn, points, reference[1], reference[2])
                elif reference[0] == "parameter":
                    parameters[symbol] = self.parameters[reference[1]]
            value = self._eval_ast(node, fields, coordinate_values, parameters)
            residuals.append(value if hasattr(value, "shape") else self.backend.ones(points.shape[:-1]) * value)
        return residuals[0] if len(residuals) == 1 else self.backend.stack(residuals, axis=-1)


def _replace_index_labels(source: str, substitutions: Mapping[str, str]):
    pieces, pos = [], 0
    pattern = re.compile(r"([_^])\s*(\{[^{}]*\}|\\[A-Za-z]+|[A-Za-z])")
    for match in pattern.finditer(source):
        pieces.append(source[pos:match.start()])
        group, _ = _latex_group(source, match.start(2))
        labels = _index_labels(group)
        replacement = " ".join(str(substitutions.get(label, label)) for label in labels)
        pieces.append(match.group(1) + "{" + replacement + "}")
        pos = match.end()
    pieces.append(source[pos:])
    return "".join(pieces)


def _ast_to_cadabra(node):
    if isinstance(node, ast.Constant):
        return repr(node.value)
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return "-" + _ast_to_cadabra(node.operand)
    if isinstance(node, ast.BinOp):
        operators = {
            ast.Add: "+", ast.Sub: "-", ast.Mult: " ", ast.Div: "/",
            ast.Pow: "^",
        }
        symbol = next((value for kind, value in operators.items() if isinstance(node.op, kind)), None)
        if symbol is not None:
            return "(" + _ast_to_cadabra(node.left) + symbol + _ast_to_cadabra(node.right) + ")"
    raise ValueError("Unsupported bound-component scalar expression.")


def parse_tensor_latex_equations(
    equations: str | Sequence[str],
    context: CadabraTensorContext,
    *,
    parameters: Optional[Mapping[str, float]] = None,
    connections: Optional[Mapping[str, str]] = None,
):
    """Parse and canonicalize abstract-index equations with Cadabra."""
    if not isinstance(context, CadabraTensorContext):
        raise TypeError("Tensor LaTeX parsing requires a CadabraTensorContext.")
    for name, value in (parameters or {}).items():
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name) or keyword.iskeyword(name):
            raise ValueError(f"Invalid parameter name {name!r}.")
        if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"Parameter {name!r} must be a finite real number.")
    coordinates = {
        coordinate for spec in context.index_spaces.values() for coordinate in spec.coordinates
    }
    if set(parameters or {}).intersection(coordinates):
        raise ValueError("Parameter names cannot overlap declared coordinate names.")
    return tuple(item[2] for item in context._prepare_sources(equations, connections))


def build_tensor_latex_residual(
    equations: str | Sequence[str],
    backend,
    *,
    context: CadabraTensorContext,
    parameters: Optional[Mapping[str, float]] = None,
    connections: Optional[Mapping[str, str]] = None,
    diff_mode: str = "reverse",
) -> CadabraTensorResidual:
    """Compile Cadabra tensor equations into a PhysAI backend residual."""
    if not isinstance(context, CadabraTensorContext):
        raise TypeError("Tensor residual compilation requires a CadabraTensorContext.")
    return CadabraTensorResidual(
        context, equations, backend, parameters=parameters,
        connections=connections, diff_mode=diff_mode,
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
):
    """Register Cadabra tensor equations in PhysAI's PDE registry."""
    defaults = dict(parameters or {})
    sources = (equations,) if isinstance(equations, str) else tuple(equations)
    context._prepare_sources(sources, connections)

    class RegisteredCadabraTensorResidual(PDEResidual):
        def __init__(self, backend, *, diff_mode="reverse", **overrides):
            unknown = set(overrides) - set(defaults)
            if unknown:
                raise TypeError(f"Unknown PDE parameter(s): {sorted(unknown)}.")
            super().__init__(backend, diff_mode=diff_mode)
            self._compiled = build_tensor_latex_residual(
                sources, backend, context=context,
                parameters={**defaults, **overrides},
                connections=connections, diff_mode=diff_mode,
            )
            self.order = self._compiled.order
            self.nonlinear = self._compiled.nonlinear
            self.n_components = self._compiled.n_components

        def __call__(self, model_fn, points):
            return self._compiled(model_fn, points)

    RegisteredCadabraTensorResidual.__name__ = "RegisteredCadabraTensorResidual"
    RegisteredCadabraTensorResidual.__qualname__ = f"{name}_CadabraTensorResidual"
    if meta is None:
        meta = {
            "order": 1,
            "nonlinear": True,
            "n_components": sum(
                math.prod(context.index_spaces[space].dimension for space, _ in spec.slots)
                if spec.slots else 1
                for field, spec in context.tensor_specs.items()
                if field not in context._derivative_specs and field not in context._bound_components
            ),
        }
    return register_pde(name, RegisteredCadabraTensorResidual, meta=meta, aliases=aliases, overwrite=overwrite)


def cadabra_simplify(
    expression: str,
    *,
    properties: Iterable[Tuple[str, str]] = (),
    context: Optional[CadabraTensorContext] = None,
    algorithms: Sequence[str] = ("canonicalise", "rename_dummies", "collect_terms"),
) -> str:
    """Canonicalize an expression with Cadabra tensor and field-theory algorithms."""
    if context is not None:
        return str(context.simplify(expression, algorithms=algorithms))
    cadabra = CadabraTensorContext._load_cadabra()
    result = cadabra.Ex(expression)
    for property_name, pattern in properties:
        property_fn = getattr(cadabra, property_name, None)
        if not callable(property_fn):
            raise ValueError(f"Cadabra has no property named {property_name!r}.")
        property_fn(cadabra.Ex(pattern))
    for algorithm_name in algorithms:
        algorithm = getattr(cadabra, algorithm_name, None)
        if not callable(algorithm):
            raise ValueError(f"Cadabra does not provide algorithm {algorithm_name!r}.")
        algorithm(result)
    return str(result)


def cadabra_geometry(context: CadabraTensorContext, index_space: str) -> Mapping[str, Any]:
    """Build metric, Levi-Civita connection, Riemann, and Ricci expressions.

    The returned values are Cadabra expressions.
    The caller must declare the metric and coordinate dependence explicitly.
    """
    if index_space not in context.index_spaces:
        raise KeyError(f"Index space {index_space!r} has not been declared.")
    spec = context.index_spaces[index_space]
    if spec.metric_name is None or not spec.coordinates:
        raise ValueError("Cadabra geometry needs a metric and declared coordinates.")
    for name, variance in (("a", "up"), ("b", "down"), ("c", "down"), ("d", "down"), ("e", "down")):
        context.index(name, index_space, variance)
    metric = spec.metric_name
    connection = (
        rf"\Gamma^{{a}}_{{b c}} - \frac{{1}}{{2}} {metric}^{{a d}} "
        rf"(\partial_{{b}} {metric}_{{c d}} + \partial_{{c}} {metric}_{{b d}} "
        rf"- \partial_{{d}} {metric}_{{b c}})"
    )
    riemann = (
        r"R^{a}_{b c d} - \partial_{c} \Gamma^{a}_{d b} + \partial_{d} \Gamma^{a}_{c b} "
        r"- \Gamma^{a}_{c e} \Gamma^{e}_{d b} + \Gamma^{a}_{d e} \Gamma^{e}_{c b}"
    )
    ricci = r"R_{b d} - R^{a}_{b a d}"
    return {
        "metric": context.expression(f"{metric}_{{b c}}"),
        "connection": context.expression(connection),
        "riemann": context.expression(riemann),
        "ricci": context.expression(ricci),
    }


__all__ = [
    "TensorIndexSpaceSpec",
    "TensorFieldSpec",
    "CadabraIndex",
    "CadabraTensorContext",
    "CadabraTensorResidual",
    "parse_tensor_latex_equations",
    "build_tensor_latex_residual",
    "register_tensor_latex_pde",
    "cadabra_simplify",
    "cadabra_geometry",
]