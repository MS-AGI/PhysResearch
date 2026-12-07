"""Optional compatibility fallback for pre-Cadabra tensor callers.

This module is not imported by PhysAI's default tensor-calculus path. Import
``physai.core.legacy_tensor_calculus`` explicitly to use its optional SymPy
tensor residual or EinsteinPy geometry adapters.

The key distinction is that *index contractions can be inferred from typed
indices*, while the mathematical structures themselves must be declared:
index-space dimensions, metric availability/signature, tensor variance and
symmetries, and (for spinors) representation and Clifford conventions. A
connection is not inferred from an arbitrary equation. A user may derive a
Levi-Civita connection from a declared metric, or supply an independent
connection for theories such as Einstein-Cartan gravity.

Cadabra is installed through the optional ``physai[field-theory]`` group.
SageManifolds is an external SageMath environment and is intentionally not a
PyPI dependency.
"""
from __future__ import annotations

import ast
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

_LATEX_FUNCTIONS = {
    r"\sin": "sin",
    r"\cos": "cos",
    r"\tan": "tan",
    r"\tanh": "tanh",
    r"\exp": "exp",
    r"\log": "log",
    r"\sqrt": "sqrt",
    r"\abs": "abs",
}


@dataclass(frozen=True)
class TensorIndexSpaceSpec:
    """Declaration for one abstract index space.

    Parameters
    ----------
    name:
        Stable identifier used in tensor declarations.
    dimension:
        Finite component dimension used when lowering abstract tensors.
    metric_symmetry:
        SymPy convention: ``1`` for symmetric, ``-1`` for antisymmetric,
        ``0`` for non-symmetric, or ``None`` when this space has no metric.
        The signature and actual metric components remain user supplied.
    metric_name:
        Abstract metric symbol. Set to ``None`` for a non-metric index space.
    coordinates:
        Optional coordinate names associated with a geometric index space.
    signature:
        Optional signature tuple, for example ``(1, -1, -1, -1)``. This is
        descriptive metadata and does not replace the component metric.
    """

    name: str
    dimension: int
    metric_symmetry: Optional[int] = 1
    metric_name: Optional[str] = "g"
    coordinates: Tuple[str, ...] = ()
    signature: Optional[Tuple[int, ...]] = None

    def __post_init__(self):
        if not self.name or not isinstance(self.name, str):
            raise ValueError("Index-space name must be a non-empty string.")
        if not isinstance(self.dimension, int) or isinstance(self.dimension, bool) or self.dimension <= 0:
            raise ValueError("Index-space dimension must be a positive integer.")
        if self.metric_symmetry not in (None, -1, 0, 1):
            raise ValueError("metric_symmetry must be None, -1, 0, or 1.")
        if self.metric_name is not None and (not isinstance(self.metric_name, str) or not self.metric_name):
            raise ValueError("metric_name must be a non-empty string or None.")
        if any(not isinstance(axis, str) or not axis for axis in self.coordinates):
            raise ValueError("Coordinate names must be non-empty strings.")
        if (self.metric_name is None) != (self.metric_symmetry is None):
            raise ValueError("Set both metric_name and metric_symmetry, or set both to None.")
        if self.coordinates and len(self.coordinates) != self.dimension:
            raise ValueError("Coordinate count must equal the index-space dimension.")
        if self.signature is not None:
            if len(self.signature) != self.dimension or any(s not in (-1, 1) for s in self.signature):
                raise ValueError("signature must contain one +1 or -1 entry per dimension.")


@dataclass(frozen=True)
class TensorFieldSpec:
    """Type information for one abstract tensor or spinor field.

    ``slots`` is an ordered tuple of ``(index_space_name, variance)`` pairs;
    variance is ``"up"`` or ``"down"``. ``symmetry`` may be
    ``"symmetric"``, ``"antisymmetric"``, or a field-theory convention
    understood by the active symbolic engine. For fermionic or spinor fields,
    set ``commutation_group`` and add Clifford/gamma conventions to
    ``conventions``.
    """

    name: str
    slots: Tuple[Tuple[str, str], ...] = ()
    symmetry: Any = None
    commutation_group: int = 0
    conventions: Optional[Mapping[str, Any]] = None

    def __post_init__(self):
        if not self.name or not isinstance(self.name, str):
            raise ValueError("Tensor field name must be a non-empty string.")
        if any(
            not isinstance(index_space, str) or not index_space
            or variance not in ("up", "down")
            for index_space, variance in self.slots
        ):
            raise ValueError("Each tensor slot must be declared as (index_space, 'up'|'down').")
        if not isinstance(self.commutation_group, int) or isinstance(self.commutation_group, bool):
            raise ValueError("commutation_group must be an integer.")


@dataclass(frozen=True)
class CadabraIndex:
    """Typed abstract index used to build Cadabra tensor expressions."""

    name: str
    space: str
    variance: str

    def __neg__(self):
        return CadabraIndex(
            self.name, self.space, "down" if self.variance == "up" else "up",
        )


class CadabraTensorContext:
    """Declare and manipulate abstract field-theory expressions with Cadabra.

    The context owns index-space and field declarations and applies them to
    each Cadabra expression before running algebra algorithms. Cadabra is
    loaded lazily, so scalar PDE users do not need to install it.
    """

    def __init__(self):
        self.index_spaces: Dict[str, TensorIndexSpaceSpec] = {}
        self.tensor_specs: Dict[str, TensorFieldSpec] = {}
        self._index_names: Dict[str, set] = {}
        self._metric_components: Dict[str, Any] = {}
        self._bound_components: Dict[str, Any] = {}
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

    def _property(self, cadabra, name: str, pattern: str, options: Optional[str] = None):
        key = (name, pattern, options)
        if key in self._declared_properties:
            return
        property_fn = getattr(cadabra, name, None)
        if property_fn is None:
            raise ValueError(f"Cadabra has no property named {name!r}.")
        target = cadabra.Ex(pattern)
        if options is None:
            property_fn(target)
        else:
            property_fn(target, cadabra.Ex(options))
        self._declared_properties.add(key)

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
        spec = TensorIndexSpaceSpec(
            name, dimension, metric_symmetry, metric_name,
            tuple(coordinates), None if signature is None else tuple(signature),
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
        normalized_slots = tuple((space, variance) for space, variance in slots)
        for space, variance in normalized_slots:
            if space not in self.index_spaces:
                raise ValueError(f"Tensor {name!r} refers to undeclared index space {space!r}.")
            if variance not in ("up", "down"):
                raise ValueError(f"Tensor slot variance must be 'up' or 'down', got {variance!r}.")
        if symmetry == "riemann" and (
            len(normalized_slots) != 4
            or len({space for space, _ in normalized_slots}) != 1
        ):
            raise ValueError("Riemann symmetry requires four slots from the same index space.")
        spec = TensorFieldSpec(
            name, normalized_slots, symmetry, commutation_group, dict(conventions or {}),
        )
        self.tensor_specs[name] = spec
        return spec

    def add_vector(self, name: str, index_space: str, *, variance: str = "up"):
        """Declare a vector as a rank-one tensor in ``index_space``."""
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
        """Declare a representation-valued spinor field in Cadabra."""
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
        """Declare a gamma/Clifford generator associated with a vector space."""
        spec = self.add_tensor(
            name, ((vector_space, variance),),
            conventions={
                "cadabra_properties": (
                    ("GammaMatrix", f"metric={metric_name or self.index_spaces[vector_space].metric_name}"),
                ),
            },
        )
        return spec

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
        for slot, index in zip(spec.slots, indices):
            if not isinstance(index, CadabraIndex):
                raise TypeError("Tensor indices must be created with context.index().")
            if slot != (index.space, index.variance):
                raise TypeError(
                    f"Tensor {name!r} slot requires {slot[1]} variance in space {slot[0]!r}."
                )
            self._index_names[index.space].add(index.name)
        groups = {
            variance: [index.name for index in indices if index.variance == variance]
            for variance in ("up", "down")
        }
        source = name
        if groups["up"]:
            source += "^{" + " ".join(groups["up"]) + "}"
        if groups["down"]:
            source += "_{" + " ".join(groups["down"]) + "}"
        return self.expression(source)

    def free_indices(self, expression) -> Tuple[CadabraIndex, ...]:
        counts = {}
        source = str(expression)
        for match in re.finditer(r"([_^])\s*(\{[^{}]*\}|\\[A-Za-z]+|[A-Za-z])", source):
            group, _ = _latex_group(source, match.start(2))
            variance = "up" if match.group(1) == "^" else "down"
            for label in _index_labels(group):
                if label.isdigit():
                    continue
                counts.setdefault(label, []).append(variance)
        free = []
        for label, variances in counts.items():
            net = variances.count("up") - variances.count("down")
            if abs(net) == 1:
                spaces = [
                    name for name, labels in self._index_names.items()
                    if label in labels
                ]
                if len(spaces) != 1:
                    raise ValueError(f"Cannot determine the index space for free index {label!r}.")
                free.append(CadabraIndex(label, spaces[0], "up" if net > 0 else "down"))
            elif net:
                raise ValueError(f"Index {label!r} has unmatched multiplicity {net}.")
        return tuple(free)

    def bind_components(self, name: str, components: Any) -> None:
        if name not in self.tensor_specs:
            raise KeyError(f"Tensor {name!r} has not been declared.")
        self._bound_components[name] = components

    def _declare_properties(self):
        cadabra = self._cadabra
        for space_name, spec in self.index_spaces.items():
            if spec.metric_name is not None:
                self._index_names[space_name].update(("i0", "i1"))
        for space_name, spec in self.index_spaces.items():
            labels = self._index_names[space_name]
            if not labels:
                continue
            values = spec.coordinates or tuple(str(i) for i in range(spec.dimension))
            for coordinate in spec.coordinates:
                self._property(cadabra, "Coordinate", coordinate)
            label_text = "{" + ",".join(sorted(labels)) + "}"
            value_text = "{" + ",".join(map(str, values)) + "}"
            self._property(
                cadabra, "Indices", label_text,
                f"values={value_text}, position=free",
            )
        for name, spec in self.tensor_specs.items():
            by_variance = {
                variance: [
                    slot_index for slot_index, (_, slot_variance) in enumerate(spec.slots)
                    if slot_variance == variance
                ]
                for variance in ("up", "down")
            }
            labels = {
                slot_index: f"i{slot_index}"
                for slot_index in range(len(spec.slots))
            }
            pattern = name
            for variance, marker in (("up", "^"), ("down", "_")):
                if by_variance[variance]:
                    pattern += marker + "{" + " ".join(
                        labels[index] for index in by_variance[variance]
                    ) + "}"
            if spec.symmetry in ("symmetric", "antisymmetric"):
                property_name = "Symmetric" if spec.symmetry == "symmetric" else "AntiSymmetric"
                self._property(cadabra, property_name, pattern)
            elif spec.symmetry == "riemann":
                self._property(cadabra, "RiemannTensor", pattern)
            elif isinstance(spec.symmetry, str):
                self._property(cadabra, spec.symmetry, pattern)
            if spec.commutation_group:
                self._property(cadabra, "AntiCommuting", name)
            for property_name, options in (spec.conventions or {}).get("cadabra_properties", ()):
                target = f"{name}_{{#}}" if property_name == "GammaMatrix" else name
                self._property(cadabra, property_name, target, options)
        for spec in self.index_spaces.values():
            if spec.metric_name is None:
                continue
            lower = f"{spec.metric_name}_{{i0 i1}}"
            upper = f"{spec.metric_name}^{{i0 i1}}"
            self._property(cadabra, "Metric", lower)
            self._property(cadabra, "InverseMetric", upper)

    def expression(self, source: str):
        """Parse a Cadabra LaTeX expression after applying context declarations."""
        if not isinstance(source, str) or not source.strip():
            raise ValueError("Cadabra expression must be a non-empty string.")
        cadabra = self._load_cadabra()
        self._cadabra = cadabra
        self._collect_index_names(source)
        self._declare_properties()
        return cadabra.Ex(source)

    def parse_equations(self, equations: str | Sequence[str]):
        sources = (equations,) if isinstance(equations, str) else tuple(equations)
        if not sources or any(not isinstance(item, str) or not item.strip() for item in sources):
            raise ValueError("equations must be a non-empty LaTeX equation or sequence of equations.")
        parsed = []
        for source in sources:
            if source.count("=") != 1:
                raise ValueError(f"Each tensor equation must contain exactly one '=': {source!r}.")
            left, right = source.split("=", 1)
            self._cadabra = self._load_cadabra()
            self._collect_index_names(source)
            self._declare_properties()
            expression = self._cadabra.Ex(f"({left}) - ({right})")
            parsed.append(self.canonicalize(expression))
        return tuple(parsed)

    def _collect_index_names(self, source: str):
        aliases = {}
        for name, spec in self.tensor_specs.items():
            aliases[re.escape(name)] = spec
            for macro, symbol_name in _GREEK.items():
                if symbol_name == name:
                    aliases[re.escape(macro)] = spec
        for alias, spec in aliases.items():
            pattern = re.compile(
                alias + r"(?P<groups>(?:\s*[_^]\s*(?:\{[^{}]*\}|[A-Za-z]))+)"
            )
            for match in pattern.finditer(source):
                position, slot_number = 0, 0
                groups = match.group("groups")
                while position < len(groups) and slot_number < len(spec.slots):
                    while position < len(groups) and groups[position].isspace():
                        position += 1
                    variance = groups[position]
                    group, position = _latex_group(groups, position + 1)
                    labels = _index_labels(group)
                    for label in labels:
                        if slot_number >= len(spec.slots):
                            raise ValueError(f"Too many indices supplied for tensor {spec.name!r}.")
                        space, declared_variance = spec.slots[slot_number]
                        if ("up" if variance == "^" else "down") != declared_variance:
                            raise TypeError(
                                f"Tensor {spec.name!r} slot {slot_number} requires "
                                f"{declared_variance} variance."
                            )
                        self._index_names[space].add(label)
                        slot_number += 1
                if slot_number != len(spec.slots):
                    raise ValueError(f"Tensor {spec.name!r} has the wrong number of indices.")

    def canonicalize(self, expression):
        """Canonicalize tensor symmetries and dummy indices with Cadabra."""
        cadabra = self._cadabra or self._load_cadabra()
        for algorithm_name in ("canonicalise", "rename_dummies", "collect_terms"):
            algorithm = getattr(cadabra, algorithm_name, None)
            if algorithm is None:
                raise RuntimeError(f"Cadabra does not provide {algorithm_name!r}.")
            algorithm(expression)
        return expression

    def simplify(self, source: str, *, algorithms: Sequence[str] = ("canonicalise", "collect_terms")):
        """Run named Cadabra algorithms on a LaTeX expression."""
        expression = self.expression(source)
        cadabra = self._cadabra
        for name in algorithms:
            algorithm = getattr(cadabra, name, None)
            if not callable(algorithm):
                raise ValueError(f"Cadabra does not provide algorithm {name!r}.")
            algorithm(expression)
        return expression

    def _lowering_context(self):
        """Build the compatibility component-lowering adapter."""
        lowering = SymPyTensorContext()
        for name, spec in self.index_spaces.items():
            lowering.add_index_space(
                name, spec.dimension, metric_symmetry=spec.metric_symmetry,
                metric_name=spec.metric_name, coordinates=spec.coordinates,
                signature=spec.signature,
                metric_components=self._metric_components.get(name),
            )
        symmetry_names = {
            "symmetric": "symmetric",
            "antisymmetric": "antisymmetric",
            "riemann": "riemann",
        }
        for name, spec in self.tensor_specs.items():
            symmetry = symmetry_names.get(spec.symmetry)
            lowering.add_tensor(
                name, spec.slots, symmetry=symmetry,
                commutation_group=spec.commutation_group,
            )
        for name, components in self._bound_components.items():
            lowering.bind_components(name, components)
        return lowering


class SymPyTensorContext:
    """Declare abstract tensor spaces and fields using SymPy Tensor objects.

    SymPy performs index-variance checking, Einstein contractions, free-index
    extraction, metric contractions, and monoterm symmetry canonicalization.
    This context deliberately does not guess tensor valence or metric choice.

    Example
    -------
    ::

        ctx = SymPyTensorContext()
        ctx.add_index_space("spacetime", 4, signature=(1, -1, -1, -1))
        ctx.add_tensor("A", (("spacetime", "up"),))
        ctx.add_tensor("B", (("spacetime", "down"),))
        mu_up = ctx.index("mu", "spacetime", "up")
        mu_down = -mu_up
        contracted = ctx.apply("A", mu_up) * ctx.apply("B", mu_down)
        canonical = ctx.canonicalize(contracted)

    For symbolic identities, this object is useful before numerical lowering.
    PhysAI's neural residual still needs concrete components or a lowering
    callback so that symbolic tensor expressions become backend tensors.
    """

    def __init__(self):
        self.index_spaces: Dict[str, TensorIndexSpaceSpec] = {}
        self.tensor_specs: Dict[str, TensorFieldSpec] = {}
        self._sympy_spaces: Dict[str, Any] = {}
        self._tensor_heads: Dict[str, Any] = {}
        self._metric_components: Dict[str, Any] = {}
        self._derivative_specs: Dict[str, Tuple[str, str, Optional[str]]] = {}
        self._bound_components: Dict[str, Any] = {}

    @staticmethod
    def _sympy_tensor_api():
        try:
            from sympy.tensor.tensor import TensorHead, TensorIndex, TensorIndexType, TensorSymmetry
        except ImportError as exc:
            raise ImportError(
                "The legacy SymPy tensor fallback is optional. Install "
                "`physai[legacy-symbolic-tensors]` to use it."
            ) from exc
        return TensorHead, TensorIndex, TensorIndexType, TensorSymmetry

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
        """Register an abstract index space, without inventing its metric."""
        coordinates = tuple(coordinates)
        if not isinstance(name, str) or not name:
            raise ValueError("Index-space name must be a non-empty string.")
        if name in self.index_spaces:
            raise ValueError(f"Index space {name!r} is already declared.")
        declared_coordinates = {
            coordinate
            for existing in self.index_spaces.values()
            for coordinate in existing.coordinates
        }
        duplicate_coordinates = declared_coordinates.intersection(coordinates)
        if duplicate_coordinates:
            raise ValueError(
                "Coordinate names must be unique across index spaces; duplicates: "
                f"{sorted(duplicate_coordinates)}."
            )
        spec = TensorIndexSpaceSpec(
            name, dimension, metric_symmetry, metric_name,
            tuple(coordinates), None if signature is None else tuple(signature),
        )
        _, _, TensorIndexType, _ = self._sympy_tensor_api()
        symbolic_type = TensorIndexType(
            name,
            dummy_name=f"{name[:1].upper()}D",
            dim=dimension,
            metric_symmetry=metric_symmetry,
            metric_name=metric_name,
        )
        self.index_spaces[name] = spec
        self._sympy_spaces[name] = symbolic_type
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
        """Declare a tensor head, including each slot's index type and variance."""
        if name in self.tensor_specs:
            raise ValueError(f"Tensor field {name!r} is already declared.")
        normalized_slots = tuple((space, variance) for space, variance in slots)
        for space, variance in normalized_slots:
            if space not in self.index_spaces:
                raise ValueError(f"Tensor {name!r} refers to undeclared index space {space!r}.")
            if variance not in ("up", "down"):
                raise ValueError(f"Tensor slot variance must be 'up' or 'down', got {variance!r}.")
        _, _, _, TensorSymmetry = self._sympy_tensor_api()
        if isinstance(symmetry, str):
            rank = len(normalized_slots)
            if symmetry == "symmetric":
                if rank == 0:
                    raise ValueError("A scalar field has no tensor slots to symmetrize.")
                symmetry = TensorSymmetry.fully_symmetric(rank)
            elif symmetry == "antisymmetric":
                if rank == 0:
                    raise ValueError("A scalar field has no tensor slots to antisymmetrize.")
                symmetry = TensorSymmetry.fully_symmetric(-rank)
            elif symmetry == "riemann":
                if rank != 4 or len({space for space, _ in normalized_slots}) != 1:
                    raise ValueError("Riemann symmetry requires four slots from the same index space.")
                symmetry = TensorSymmetry.riemann()
            else:
                raise ValueError("symmetry must be symmetric, antisymmetric, riemann, or a SymPy TensorSymmetry.")
        spec = TensorFieldSpec(
            name, normalized_slots, symmetry, commutation_group, dict(conventions or {}),
        )
        TensorHead, _, _, _ = self._sympy_tensor_api()
        head = TensorHead(
            name,
            [self._sympy_spaces[space] for space, _ in normalized_slots],
            symmetry=symmetry,
            comm=commutation_group,
        )
        self.tensor_specs[name] = spec
        self._tensor_heads[name] = head
        return spec

    def tensor(self, name: str):
        """Return the raw SymPy ``TensorHead`` for advanced expression construction.

        Use :meth:`apply` for standard construction because it checks the
        declared slot spaces and variance before creating a tensor component.
        """
        try:
            return self._tensor_heads[name]
        except KeyError:
            raise KeyError(f"Tensor {name!r} has not been declared.") from None

    def bind_components(self, name: str, components: Any) -> None:
        """Bind known symbolic components instead of predicting them with a model.

        Useful for prescribed connection coefficients, background tensors, or
        fixed sources. Components may contain SymPy coordinate symbols; those
        are evaluated on the supplied collocation points by the residual.
        """
        if name not in self.tensor_specs:
            raise KeyError(f"Tensor {name!r} has not been declared.")
        if name in self._derivative_specs:
            raise ValueError("Derivative tensor components are generated from their source field, not bound directly.")
        self._bound_components[name] = components

    def apply(self, name: str, *indices):
        """Apply a declared field to indices, enforcing its slot declarations."""
        try:
            spec = self.tensor_specs[name]
            head = self._tensor_heads[name]
        except KeyError:
            raise KeyError(f"Tensor {name!r} has not been declared.") from None
        if len(indices) != len(spec.slots):
            raise ValueError(f"Tensor {name!r} has rank {len(spec.slots)}, received {len(indices)} indices.")
        for slot, index in zip(spec.slots, indices):
            space_name, variance = slot
            expected_type = self._sympy_spaces[space_name]
            if index.tensor_index_type != expected_type:
                raise TypeError(f"Index {index} belongs to the wrong space for tensor {name!r}.")
            if bool(index.is_up) != (variance == "up"):
                raise TypeError(f"Slot of tensor {name!r} requires a {variance} index, got {index}.")
        return head(*indices)

    def partial(
        self,
        field_name: str,
        coordinate_space: Optional[str] = None,
        *,
        coordinate_axis: Optional[str] = None,
    ) -> str:
        """Declare a partial-derivative tensor for a field.

        The derivative index is appended as a covariant slot. The returned
        tensor name can be used with :meth:`apply`; at residual evaluation time
        that slot is differentiated with respect to the corresponding declared
        coordinate. Repeated applications represent higher partial derivatives.
        """
        if field_name not in self.tensor_specs:
            raise KeyError(f"Tensor field {field_name!r} has not been declared.")
        if coordinate_space is None:
            coordinate_space = next(
                (space for space, _ in self.tensor_specs[field_name].slots
                 if self.index_spaces[space].coordinates),
                None,
            )
        if coordinate_space not in self.index_spaces or not self.index_spaces[coordinate_space].coordinates:
            raise ValueError("A partial derivative needs a declared coordinate-bearing index space.")
        if coordinate_axis is not None and coordinate_axis not in self.index_spaces[coordinate_space].coordinates:
            raise ValueError(f"Coordinate {coordinate_axis!r} is not declared in index space {coordinate_space!r}.")
        derivative_name = f"partial__{field_name}__{coordinate_space}"
        if coordinate_axis is not None:
            derivative_name += f"__{coordinate_axis}"
        if derivative_name in self.tensor_specs:
            return derivative_name
        source_spec = self.tensor_specs[field_name]
        derivative_slots = source_spec.slots if coordinate_axis is not None else (
            *source_spec.slots, (coordinate_space, "down"),
        )
        self.add_tensor(
            derivative_name,
            derivative_slots,
            conventions={
                "derivative_of": field_name,
                "coordinate_space": coordinate_space,
                "coordinate_axis": coordinate_axis,
            },
        )
        self._derivative_specs[derivative_name] = (field_name, coordinate_space, coordinate_axis)
        return derivative_name

    def partial_component(
        self,
        field_name: str,
        *indices,
        coordinate_space: Optional[str] = None,
        coordinate_axis: Optional[str] = None,
    ):
        """Return a declared partial derivative component in SymPy notation."""
        name = self.partial(field_name, coordinate_space, coordinate_axis=coordinate_axis)
        return self.apply(name, *indices)

    def covariant_derivative(
        self,
        field_name: str,
        *field_indices,
        derivative_index,
        connections: Mapping[str, str],
    ):
        """Build a tensor covariant derivative from declared connection fields.

        ``connections`` maps each field-slot index space to a connection tensor
        with slots ``(slot-space up, derivative-space down, slot-space down)``.
        This covers tensor and representation-valued fields when the matching
        connection is declared (for a spinor, this is its spin connection).
        No Levi-Civita or spin connection is guessed here.
        """
        if field_name not in self.tensor_specs:
            raise KeyError(f"Tensor field {field_name!r} has not been declared.")
        spec = self.tensor_specs[field_name]
        if len(field_indices) != len(spec.slots):
            raise ValueError(f"Tensor {field_name!r} has rank {len(spec.slots)}, received {len(field_indices)} indices.")
        derivative_type = derivative_index.tensor_index_type
        derivative_space = next(
            (name for name, symbolic_type in self._sympy_spaces.items() if symbolic_type == derivative_type),
            None,
        )
        if derivative_space is None:
            raise TypeError("Covariant-derivative index belongs to an undeclared index space.")
        result = self.partial_component(
            field_name, *field_indices, derivative_index,
            coordinate_space=derivative_space,
        )
        for slot_number, ((slot_space, variance), index) in enumerate(zip(spec.slots, field_indices)):
            connection_name = connections.get(slot_space)
            if connection_name is None:
                raise ValueError(f"No connection declared for field index space {slot_space!r}.")
            if connection_name not in self.tensor_specs:
                raise KeyError(f"Connection tensor {connection_name!r} has not been declared.")
            dummy_name = f"__covd_{field_name}_{slot_number}_{len(self._derivative_specs)}"
            if variance == "up":
                dummy_down = self.index(dummy_name, slot_space, "down")
                dummy_up = -dummy_down
                gamma = self.apply(connection_name, index, derivative_index, dummy_down)
                changed = list(field_indices)
                changed[slot_number] = dummy_up
                result += gamma * self.apply(field_name, *changed)
            else:
                dummy_up = self.index(dummy_name, slot_space, "up")
                dummy_down = -dummy_up
                gamma = self.apply(connection_name, dummy_up, derivative_index, index)
                changed = list(field_indices)
                changed[slot_number] = dummy_down
                result -= gamma * self.apply(field_name, *changed)
        return result

    def build_residual(
        self,
        equations: Sequence[Any] | Any,
        backend,
        *,
        diff_mode: str = "reverse",
    ) -> "SymPyTensorResidual":
        """Compile SymPy tensor expressions into a backend-differentiable residual.

        Tensor expressions may have free indices; each free component becomes
        an output residual channel. Dummy-index sums and declared metric
        contractions are lowered by SymPy's ``replace_with_arrays`` before the
        backend evaluator is created.
        """
        return SymPyTensorResidual(self, equations, backend, diff_mode=diff_mode)

    def index(self, name: str, space: str, variance: str = "up"):
        """Create a typed SymPy index; use ``-index`` for the opposite variance."""
        if space not in self._sympy_spaces:
            raise KeyError(f"Index space {space!r} has not been declared.")
        if variance not in ("up", "down"):
            raise ValueError("variance must be 'up' or 'down'.")
        _, TensorIndex, _, _ = self._sympy_tensor_api()
        return TensorIndex(name, self._sympy_spaces[space], is_up=(variance == "up"))

    @staticmethod
    def canonicalize(expression):
        """Apply SymPy's Butler–Portugal monoterm tensor canonicalizer."""
        if not hasattr(expression, "canon_bp"):
            raise TypeError("expression must be a SymPy abstract tensor expression.")
        return expression.canon_bp()

    @staticmethod
    def free_indices(expression):
        """Return the free typed indices after Einstein dummy contractions."""
        if not hasattr(expression, "get_free_indices"):
            raise TypeError("expression must be a SymPy abstract tensor expression.")
        return tuple(expression.get_free_indices())


def _nested_component_array(symbols, shape):
    """Shape a flat sequence of symbolic components for SymPy lowering."""
    if not shape:
        return symbols[0]
    if len(shape) == 1:
        return list(symbols)
    stride = math.prod(shape[1:])
    return [
        _nested_component_array(symbols[i * stride:(i + 1) * stride], shape[1:])
        for i in range(shape[0])
    ]


def _flatten_nested(value):
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from _flatten_nested(item)
    else:
        yield value


class SymPyTensorResidual(PDEResidual):
    """Numerically evaluate symbolic tensor equations as a PhysAI residual.

    The model output uses flattened real-valued channels in declaration order.
    A field's channel count is the product of its slot dimensions. Partial
    derivative heads declared with ``context.partial(...)`` do not consume
    model channels; they are evaluated through the selected backend's AD.

    This path compiles SymPy tensor expressions created directly or by
    :func:`parse_tensor_latex_equations`. It is the typed tensor-calculus route
    for equations that need Einstein sums and metric contractions. The parser
    accepts a documented LaTeX subset rather than arbitrary TeX. A model must
    return one real-valued channel per unbound, non-derivative field component;
    component order follows field declaration order and row-major slot order.
    """

    def __init__(self, context: SymPyTensorContext, equations, backend, *, diff_mode="reverse"):
        super().__init__(backend, diff_mode=diff_mode)
        try:
            import sympy as sp
        except ImportError as exc:
            raise ImportError(
                "Install `physai[legacy-symbolic-tensors]` to compile legacy SymPy tensor equations."
            ) from exc
        self.context = context
        self.equations = (equations,) if not isinstance(equations, (list, tuple)) else tuple(equations)
        if not self.equations:
            raise ValueError("At least one tensor equation expression is required.")
        self.coordinates = tuple(dict.fromkeys(
            coordinate
            for spec in context.index_spaces.values()
            for coordinate in spec.coordinates
        ))
        if not self.coordinates:
            raise ValueError("Declare coordinates on at least one index space before compiling a residual.")
        self.output_fields = tuple(
            name for name in context.tensor_specs
            if name not in context._derivative_specs and name not in context._bound_components
        )
        self._field_offsets = {}
        channel_count = 0
        for name in self.output_fields:
            spec = context.tensor_specs[name]
            shape = tuple(context.index_spaces[space].dimension for space, _ in spec.slots)
            count = math.prod(shape) if shape else 1
            self._field_offsets[name] = (channel_count, shape, count)
            channel_count += count
        self.n_components = channel_count
        self._component_symbols = {}
        self._bound_component_evaluators = {}
        self._coordinate_symbol_indices = {
            sp.Symbol(name): i for i, name in enumerate(self.coordinates)
        }
        replacement = {}
        for name, spec in context.tensor_specs.items():
            shape = tuple(context.index_spaces[space].dimension for space, _ in spec.slots)
            count = math.prod(shape) if shape else 1
            index_objects = [
                context.index(f"__{name}_slot{i}", space, variance)
                for i, (space, variance) in enumerate(spec.slots)
            ]
            head = context.tensor(name)
            if name in context._bound_components:
                components = context._bound_components[name]
                if hasattr(components, "tolist"):
                    components = components.tolist()
                flat_components = tuple(_flatten_nested(components))
                if len(flat_components) != count:
                    raise ValueError(
                        f"Bound tensor {name!r} has {len(flat_components)} components; expected {count}."
                    )
                replacement[head(*index_objects)] = _nested_component_array(flat_components, shape)
                compiled = []
                for component in flat_components:
                    expression = sp.sympify(component)
                    symbols = sorted(expression.free_symbols, key=str)
                    unknown = set(symbols) - set(self._coordinate_symbol_indices)
                    if unknown:
                        raise ValueError(
                            f"Bound component of {name!r} contains undeclared symbols: "
                            f"{sorted(map(str, unknown))}."
                        )
                    evaluator = sp.lambdify(
                        symbols, expression,
                        modules=[self._backend_sympy_functions()],
                        cse=True,
                    )
                    coordinate_refs = [self._coordinate_symbol_indices[symbol] for symbol in symbols]
                    compiled.append((evaluator, coordinate_refs))
                self._bound_component_evaluators[name] = tuple(compiled)
            else:
                components = sp.symbols(f"__{name}_0:{count}")
                if count == 1 and not isinstance(components, tuple):
                    components = (components,)
                replacement[head(*index_objects)] = _nested_component_array(components, shape)
                for flat_i, symbol in enumerate(components):
                    indices = self._unflatten_index(flat_i, shape)
                    self._component_symbols[symbol] = (name, indices)
        for name, metric in context._metric_components.items():
            replacement[context._sympy_spaces[name]] = metric

        self._compiled_components = []
        nonlinear_components = []
        derivative_order = 1
        for eq in self.equations:
            if not hasattr(eq, "replace_with_arrays"):
                raise TypeError("Each equation must be a SymPy abstract tensor expression.")
            expression = eq.canon_bp() if hasattr(eq, "canon_bp") else eq
            free = tuple(expression.get_free_indices()) if hasattr(expression, "get_free_indices") else ()
            lowered = expression.replace_with_arrays(replacement, list(free))
            if hasattr(lowered, "tolist"):
                lowered = lowered.tolist()
            for scalar_expression in _flatten_nested(lowered):
                scalar_expression = sp.sympify(scalar_expression)
                symbols = sorted(scalar_expression.free_symbols, key=str)
                unknown = set(symbols) - set(self._component_symbols) - set(self._coordinate_symbol_indices)
                if unknown:
                    raise ValueError(f"Unbound symbols in tensor residual expression: {sorted(map(str, unknown))}.")
                evaluator = sp.lambdify(
                    symbols,
                    scalar_expression,
                    modules=[self._backend_sympy_functions()],
                    cse=True,
                )
                component_refs = [
                    ("field", *self._component_symbols[symbol])
                    if symbol in self._component_symbols else
                    ("coordinate", self._coordinate_symbol_indices[symbol])
                    for symbol in symbols
                ]
                field_symbols = set(symbols) & set(self._component_symbols)
                if field_symbols:
                    try:
                        nonlinear_components.append(sp.Poly(scalar_expression, *field_symbols).total_degree() > 1)
                    except (sp.PolynomialError, TypeError):
                        nonlinear_components.append(True)
                else:
                    nonlinear_components.append(False)
                for symbol in field_symbols:
                    field_name, _ = self._component_symbols[symbol]
                    depth, current = 0, field_name
                    while current in context._derivative_specs:
                        depth += 1
                        current = context._derivative_specs[current][0]
                    derivative_order = max(derivative_order, depth)
                self._compiled_components.append((evaluator, component_refs))
        self.output_components = len(self._compiled_components)
        if not self.output_components:
            raise ValueError("SymPy tensor expressions produced no residual components.")
        self.order = derivative_order
        self.nonlinear = any(nonlinear_components)

    @staticmethod
    def _unflatten_index(flat_index, shape):
        if not shape:
            return ()
        values = [0] * len(shape)
        for i in range(len(shape) - 1, -1, -1):
            values[i] = flat_index % shape[i]
            flat_index //= shape[i]
        return tuple(values)

    def _backend_sympy_functions(self):
        backend = self.backend
        return {
            "sin": backend.sin,
            "cos": backend.cos,
            "tanh": backend.tanh,
            "exp": backend.exp,
            "log": backend.log,
            "sqrt": backend.sqrt,
            "Abs": backend.abs,
        }

    def _field_value(self, model_fn, points, name, indices):
        if name in self.context._derivative_specs:
            source, coordinate_space, coordinate_axis = self.context._derivative_specs[name]
            if coordinate_axis is None:
                source_indices = indices[:-1]
                derivative_axis = indices[-1]
                coordinate = self.context.index_spaces[coordinate_space].coordinates[derivative_axis]
            else:
                source_indices = indices
                coordinate = coordinate_axis
            return self._differentiate_component(
                model_fn, points, source, source_indices, (coordinate,),
            )
        if name in self.context._bound_components:
            shape = tuple(
                self.context.index_spaces[space].dimension
                for space, _ in self.context.tensor_specs[name].slots
            )
            flat_index = 0
            for index, size in zip(indices, shape):
                flat_index = flat_index * size + index
            evaluator, coordinate_refs = self._bound_component_evaluators[name][flat_index]
            value = evaluator(*(points[..., axis] for axis in coordinate_refs))
            if not hasattr(value, "shape"):
                value = self.backend.ones(points.shape[:-1]) * value
            return value
        offset, shape, _ = self._field_offsets[name]
        flat_index = 0
        for index, size in zip(indices, shape):
            flat_index = flat_index * size + index
        channel = offset + flat_index
        prediction = model_fn(points)
        if self.n_components == 1 and prediction.ndim == 1:
            return prediction
        if prediction.ndim < 2 or prediction.shape[-1] < self.n_components:
            raise ValueError(
                f"model_fn must return {self.n_components} flattened tensor channels; received {prediction.shape}."
            )
        return prediction[..., channel]

    def _differentiate_component(self, model_fn, points, field, indices, axes):
        current = lambda query: self._field_value(model_fn, query, field, indices)
        for axis_name in axes:
            axis = self.coordinates.index(axis_name)
            grad = self.backend.grad(
                lambda query, previous=current: self.backend.sum(previous(query)),
                mode=self.diff_mode,
            )
            previous = grad
            current = lambda query, previous=previous, axis=axis: previous(query)[..., axis]
        return current(points)

    def __call__(self, model_fn, points):
        if points.shape[-1] != len(self.coordinates):
            raise ValueError(
                f"Tensor context declares {len(self.coordinates)} coordinates; received {points.shape[-1]} columns."
            )
        residuals = []
        for evaluator, refs in self._compiled_components:
            values = [
                self._field_value(model_fn, points, ref[1], ref[2])
                if ref[0] == "field" else points[..., ref[1]]
                for ref in refs
            ]
            value = evaluator(*values)
            if not hasattr(value, "shape"):
                value = self.backend.ones(points.shape[:-1]) * value
            residuals.append(value)
        return residuals[0] if len(residuals) == 1 else self.backend.stack(residuals, axis=-1)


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


def _index_labels(group: str) -> Tuple[str, ...]:
    labels, pos = [], 0
    while pos < len(group):
        if group[pos].isspace() or group[pos] in ",;":
            pos += 1
            continue
        if group[pos] == "\\":
            match = re.match(r"\\([A-Za-z]+)", group[pos:])
            if not match:
                raise ValueError(f"Unsupported index token near {group[pos:]!r}.")
            macro = "\\" + match.group(1)
            labels.append(_GREEK.get(macro, match.group(1)))
            pos += len(match.group(0))
            continue
        if group[pos].isalpha():
            # In standard abstract-index notation, an unbraced run `ijk`
            # means three one-letter indices; multi-letter names use macros.
            labels.append(group[pos])
            pos += 1
            continue
        raise ValueError(f"Only symbolic indices are accepted in abstract notation; found {group[pos]!r}.")
    return tuple(labels)


def _field_aliases(context: SymPyTensorContext):
    aliases = []
    for name in context.tensor_specs:
        macros = [macro for macro, value in _GREEK.items() if value == name]
        aliases.extend((alias, name) for alias in (name, *macros))
    return sorted(aliases, key=lambda item: len(item[0]), reverse=True)


def _field_reference_at(text: str, start: int, context: SymPyTensorContext):
    for alias, name in _field_aliases(context):
        if not text.startswith(alias, start):
            continue
        if start > 0 and (text[start - 1].isalnum() or text[start - 1] in "_\\"):
            continue
        end_name = start + len(alias)
        # An underscore or caret immediately after a field name begins its
        # abstract indices; only a following alphanumeric character means
        # this alias is a prefix of another field identifier.
        if end_name < len(text) and text[end_name].isalnum():
            continue
        grouped = {"up": [], "down": []}
        pos = end_name
        while True:
            group_start = pos
            while pos < len(text) and text[pos].isspace():
                pos += 1
            if not context.tensor_specs[name].slots or pos >= len(text) or text[pos] not in "_^":
                pos = group_start
                break
            variance = "up" if text[pos] == "^" else "down"
            group, pos = _latex_group(text, pos + 1)
            grouped[variance].extend(_index_labels(group))
        slots = context.tensor_specs[name].slots
        indices = []
        cursors = {"up": 0, "down": 0}
        for space, variance in slots:
            cursor = cursors[variance]
            labels = grouped[variance]
            if cursor >= len(labels):
                raise ValueError(
                    f"Field {name!r} requires a {variance} index in slot {len(indices)}; "
                    "check its declared tensor type."
                )
            indices.append(context.index(labels[cursor], space, variance))
            cursors[variance] += 1
        if any(cursors[v] != len(grouped[v]) for v in grouped):
            raise ValueError(f"Index count in {text[start:pos]!r} does not match field {name!r}'s declared rank.")
        return name, tuple(indices), pos
    return None


def _coordinate_space_for_field(context: SymPyTensorContext, field_name: str, index_space: Optional[str] = None):
    if index_space is not None:
        if index_space not in context.index_spaces or not context.index_spaces[index_space].coordinates:
            raise ValueError(f"Index space {index_space!r} has no declared coordinates.")
        return index_space
    candidates = list(dict.fromkeys(
        space for space, _ in context.tensor_specs[field_name].slots
        if context.index_spaces[space].coordinates
    ))
    if len(candidates) == 1:
        return candidates[0]
    all_coordinate_spaces = [
        name for name, spec in context.index_spaces.items() if spec.coordinates
    ]
    if not candidates and len(all_coordinate_spaces) == 1:
        return all_coordinate_spaces[0]
    raise ValueError(
        f"Cannot infer the coordinate space for derivative of {field_name!r}; "
        "declare one unambiguous coordinate-bearing index space."
    )


def _tensor_reference_rewrite(source: str, context: SymPyTensorContext, connections: Mapping[str, str]):
    """Replace abstract tensor references with safe placeholder symbols."""
    pieces, values, pos, counter = [], {}, 0, 0
    while pos < len(source):
        operator_match = re.match(r"\\(partial|nabla)(?![A-Za-z])", source[pos:])
        if operator_match:
            derivative_ops, cursor = [], pos
            while True:
                operator_match = re.match(r"\\(partial|nabla)(?![A-Za-z])", source[cursor:])
                if not operator_match:
                    break
                operator = operator_match.group(1)
                cursor += len(operator_match.group(0))
                while cursor < len(source) and source[cursor].isspace():
                    cursor += 1
                if cursor >= len(source) or source[cursor] != "_":
                    raise ValueError(f"\\{operator} in a tensor equation needs an explicit lower index.")
                derivative_group, cursor = _latex_group(source, cursor + 1)
                derivative_labels = _index_labels(derivative_group)
                if len(derivative_labels) != 1:
                    raise ValueError(f"\\{operator} takes one derivative index at a time.")
                derivative_ops.append((operator, derivative_labels[0]))
                while cursor < len(source) and source[cursor].isspace():
                    cursor += 1
            reference = _field_reference_at(source, cursor, context)
            if reference is None:
                raise ValueError("Expected a declared field after the derivative operator.")
            field_name, field_indices, end = reference
            if sum(operator == "nabla" for operator, _ in derivative_ops) > 1:
                raise ValueError(
                    "Nested covariant derivatives need explicit connection-curvature expansion; "
                    "declare that expansion as a tensor equation."
                )
            current_name, current_indices = field_name, field_indices
            for operator, index_label in reversed(derivative_ops):
                derivative_space = _coordinate_space_for_field(context, current_name)
                if operator == "partial":
                    coordinates = context.index_spaces[derivative_space].coordinates
                    if index_label in coordinates:
                        current_name = context.partial(
                            current_name, derivative_space, coordinate_axis=index_label,
                        )
                    else:
                        derivative_index = context.index(index_label, derivative_space, "down")
                        current_name = context.partial(current_name, derivative_space)
                        current_indices = (*current_indices, derivative_index)
                    value = context.apply(current_name, *current_indices)
                else:
                    derivative_index = context.index(index_label, derivative_space, "down")
                    value = context.covariant_derivative(
                        current_name, *current_indices, derivative_index=derivative_index,
                        connections=connections,
                    )
            placeholder = f"__physai_tensor_{counter}"
            counter += 1
            values[placeholder] = value
            pieces.append(placeholder)
            pos = end
            continue
        reference = _field_reference_at(source, pos, context)
        if reference is not None:
            field_name, indices, pos = reference
            placeholder = f"__physai_tensor_{counter}"
            counter += 1
            values[placeholder] = context.apply(field_name, *indices)
            pieces.append(placeholder)
            continue
        pieces.append(source[pos])
        pos += 1
    return "".join(pieces), values


def _replace_tensor_partial_fractions(text: str, context: SymPyTensorContext):
    """Turn ``partial(field)/partial(coordinate)`` into a typed derivative head."""
    commands = (r"\frac", r"\dfrac", r"\tfrac")
    values, counter = {}, 0
    while True:
        found = [(text.find(command), command) for command in commands]
        found = [(index, command) for index, command in found if index >= 0]
        if not found:
            return text, values
        start, command = min(found)
        numerator, after_numerator = _latex_group(text, start + len(command))
        denominator, after_denominator = _latex_group(text, after_numerator)
        numerator = numerator.strip()
        denominator = denominator.strip()
        numerator_match = re.match(r"^\\partial\s*(.*)$", numerator)
        denominator_match = re.fullmatch(
            r"\\partial\s*(?:_\s*)?(?:\{\s*)?(?:\\)?([A-Za-z][A-Za-z0-9]*)(?:\s*\})?",
            denominator,
        )
        replacement = f"(({numerator})/({denominator}))"
        if numerator_match and denominator_match:
            ref_text = numerator_match.group(1).strip()
            reference = _field_reference_at(ref_text, 0, context)
            if reference is None or ref_text[reference[2]:].strip():
                raise ValueError(f"Unsupported field derivative in LaTeX fraction {text[start:after_denominator]!r}.")
            field_name, indices, _ = reference
            coordinate = denominator_match.group(1)
            spaces = [
                name for name, spec in context.index_spaces.items()
                if coordinate in spec.coordinates
            ]
            if len(spaces) != 1:
                raise ValueError(
                    f"Coordinate {coordinate!r} must belong to exactly one declared index space."
                )
            value = context.partial_component(
                field_name, *indices, coordinate_space=spaces[0], coordinate_axis=coordinate,
            )
            placeholder = f"__physai_fraction_{counter}"
            counter += 1
            values[placeholder] = value
            replacement = placeholder
        else:
            numerator, nested_left = _replace_tensor_partial_fractions(numerator, context)
            denominator, nested_right = _replace_tensor_partial_fractions(denominator, context)
            values.update(nested_left)
            values.update(nested_right)
            replacement = f"(({numerator})/({denominator}))"
        text = text[:start] + replacement + text[after_denominator:]


def _replace_plain_fractions(text: str) -> str:
    commands = (r"\frac", r"\dfrac", r"\tfrac")
    while True:
        found = [(text.find(command), command) for command in commands]
        found = [(index, command) for index, command in found if index >= 0]
        if not found:
            return text
        index, command = min(found)
        numerator, after_num = _latex_group(text, index + len(command))
        denominator, after_den = _latex_group(text, after_num)
        numerator, denominator = _replace_plain_fractions(numerator), _replace_plain_fractions(denominator)
        replacement = f"(({numerator})/({denominator}))"
        text = text[:index] + replacement + text[after_den:]


def _safe_sympy_expression(source: str, symbols: Mapping[str, Any]):
    """Parse arithmetic into SymPy objects without using eval or parse_expr."""
    import sympy as sp

    text = source.strip().replace(r"\left", "").replace(r"\right", "")
    for spacing in (r"\,", r"\;", r"\quad", r"\qquad", r"\!", r"\ "):
        text = text.replace(spacing, " ")
    text = _replace_plain_fractions(text)
    for macro, name in _LATEX_FUNCTIONS.items():
        text = text.replace(macro, name)
    for macro, name in _GREEK.items():
        text = text.replace(macro, name)
    text = text.replace(r"\pi", "pi").replace(r"\cdot", "*").replace(r"\times", "*")
    while "sqrt{" in text:
        start = text.index("sqrt{") + len("sqrt")
        group, end = _latex_group(text, start)
        text = text[:start - len("sqrt")] + f"sqrt({group})" + text[end:]
    text = text.replace("^", "**").replace("{", "(").replace("}", ")")
    text = re.sub(r"(?<=\))(?=[A-Za-z_(])", "*", text)
    text = re.sub(r"(?<=[A-Za-z0-9_)])\s+(?=[A-Za-z_(])", "*", text)
    text = re.sub(r"(?<=\d)(?=[A-Za-z_(])", "*", text)
    try:
        parsed = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise ValueError(
            f"Unsupported tensor LaTeX expression {source!r} after normalization to {text!r}: {exc.msg}."
        ) from None
    safe_nodes = (
        ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call, ast.Name, ast.Constant,
        ast.Load, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.USub, ast.UAdd,
    )
    function_map = {
        "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "tanh": sp.tanh,
        "exp": sp.exp, "log": sp.log, "sqrt": sp.sqrt, "abs": sp.Abs,
    }

    def visit(node):
        if not isinstance(node, safe_nodes):
            raise ValueError(f"Unsupported tensor expression syntax: {type(node).__name__}.")
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return sp.sympify(node.value)
        if isinstance(node, ast.Name):
            if node.id == "pi": return sp.pi
            if node.id == "e": return sp.E
            if node.id in symbols: return symbols[node.id]
            raise ValueError(f"Unknown symbol {node.id!r} in tensor equation.")
        if isinstance(node, ast.UnaryOp):
            value = visit(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp):
            lhs, rhs = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Add): return lhs + rhs
            if isinstance(node.op, ast.Sub): return lhs - rhs
            if isinstance(node.op, ast.Mult): return lhs * rhs
            if isinstance(node.op, ast.Div): return lhs / rhs
            if isinstance(node.op, ast.Pow): return lhs ** rhs
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in function_map or node.keywords or len(node.args) != 1:
                raise ValueError(
                    "Only supported one-argument scalar functions are allowed in tensor equations; "
                    f"found {ast.unparse(node)!r}."
                )
            return function_map[node.func.id](visit(node.args[0]))
        raise ValueError(f"Unsupported tensor expression node {type(node).__name__}.")

    return visit(parsed)


def parse_tensor_latex_equations(
    equations: str | Sequence[str],
    context: SymPyTensorContext,
    *,
    parameters: Optional[Mapping[str, float]] = None,
    connections: Optional[Mapping[str, str]] = None,
):
    """Parse a documented tensor-LaTeX subset into SymPy abstract equations.

    Supports arithmetic, declared field references such as ``A^\\mu`` and
    ``T_{\\mu\\nu}``, explicit ``\\partial_\\mu A^\\nu`` and ``\\nabla_\\mu A^\\nu``
    derivatives, and scalar functions. SymPy checks index types, variance,
    contractions, and free-index consistency. A ``\nabla`` requires declared
    connection tensors through ``connections={index_space: field_name}``.
    """
    if isinstance(context, CadabraTensorContext):
        return context.parse_equations(equations)
    try:
        import sympy as sp
    except ImportError as exc:
        raise ImportError(
            "Install `physai[legacy-symbolic-tensors]` to parse legacy SymPy tensor LaTeX."
        ) from exc
    sources = (equations,) if isinstance(equations, str) else tuple(equations)
    if not sources or any(not isinstance(equation, str) or not equation.strip() for equation in sources):
        raise ValueError("equations must be a non-empty LaTeX equation or sequence of equations.")
    parameter_values = dict(parameters or {})
    for name, value in parameter_values.items():
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name) or keyword.iskeyword(name):
            raise ValueError(f"Invalid tensor-equation parameter name {name!r}.")
        if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"Tensor equation parameter {name!r} must be a finite real number.")
    coordinate_symbols = {name: sp.Symbol(name) for spec in context.index_spaces.values() for name in spec.coordinates}
    if set(parameter_values) & set(coordinate_symbols):
        raise ValueError("Parameter names cannot overlap declared coordinate names.")
    parameter_symbols = {name: sp.Float(value) for name, value in parameter_values.items()}
    parsed_equations = []
    connection_map = dict(connections or {})
    for source in sources:
        normalized = re.sub(r"\\begin\{(?:equation|aligned|split)\}|\\end\{(?:equation|aligned|split)\}", "", source)
        normalized = normalized.replace(r"\[", "").replace(r"\]", "")
        if normalized.count("=") != 1:
            raise ValueError(f"Each tensor equation must contain exactly one '=': {source!r}.")
        left, right = normalized.split("=", 1)
        left, left_fraction_values = _replace_tensor_partial_fractions(left, context)
        right, right_fraction_values = _replace_tensor_partial_fractions(right, context)
        left, left_values = _tensor_reference_rewrite(left, context, connection_map)
        right, right_values = _tensor_reference_rewrite(right, context, connection_map)
        symbols = {
            **coordinate_symbols, **parameter_symbols,
            **left_fraction_values, **right_fraction_values,
            **left_values, **right_values,
        }
        lhs = _safe_sympy_expression(left, symbols)
        rhs = _safe_sympy_expression(right, symbols)
        parsed_equations.append(lhs - rhs)
    return tuple(parsed_equations)


def build_tensor_latex_residual(
    equations: str | Sequence[str],
    backend,
    *,
    context: SymPyTensorContext,
    parameters: Optional[Mapping[str, float]] = None,
    connections: Optional[Mapping[str, str]] = None,
    diff_mode: str = "reverse",
) -> SymPyTensorResidual:
    """Compile abstract-index LaTeX to a backend residual.

    With :class:`CadabraTensorContext`, Cadabra parses and canonicalizes the
    declared field-theory expression first; the legacy component adapter then
    lowers it to backend operations.
    """
    if isinstance(context, CadabraTensorContext):
        cadabra = context._load_cadabra()
        lowered_sources = []
        for source in ((equations,) if isinstance(equations, str) else tuple(equations)):
            normalized = re.sub(
                r"\\begin\{(?:equation|aligned|split)\}|\\end\{(?:equation|aligned|split)\}",
                "",
                source,
            ).replace(r"\[", "").replace(r"\]", "")
            if normalized.count("=") != 1:
                raise ValueError(f"Each tensor equation must contain exactly one '=': {source!r}.")
            left, right = normalized.split("=", 1)
            left_expr = context.canonicalize(context.expression(left))
            right_expr = context.canonicalize(context.expression(right))
            lowered_sources.append(f"{left_expr} = {right_expr}")
        return build_tensor_latex_residual(
            lowered_sources, backend, context=context._lowering_context(),
            parameters=parameters, connections=connections, diff_mode=diff_mode,
        )
    symbolic_equations = parse_tensor_latex_equations(
        equations, context, parameters=parameters, connections=connections,
    )
    return context.build_residual(symbolic_equations, backend, diff_mode=diff_mode)


def register_tensor_latex_pde(
    name: str,
    equations: str | Sequence[str],
    *,
    context: SymPyTensorContext,
    parameters: Optional[Mapping[str, float]] = None,
    connections: Optional[Mapping[str, str]] = None,
    meta: Any = None,
    aliases: Sequence[str] = (),
    overwrite: bool = False,
):
    """Register a declared abstract-index PDE for ``build_residual(name, ...)``.

    The index spaces, tensors, metric arrays, bound geometry components, and
    connection map are captured from ``context``. Numeric parameters may be
    overridden when the residual is built, just as for ``register_latex_pde``.
    """
    if isinstance(context, CadabraTensorContext):
        defaults = dict(parameters or {})
        sources = (equations,) if isinstance(equations, str) else tuple(equations)
        context.parse_equations(sources)

        class RegisteredCadabraTensorLatexResidual(PDEResidual):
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

        RegisteredCadabraTensorLatexResidual.__name__ = "RegisteredCadabraTensorLatexResidual"
        RegisteredCadabraTensorLatexResidual.__qualname__ = f"{name}_CadabraTensorLatexResidual"
        if meta is None:
            meta = {
                "order": 1,
                "nonlinear": True,
                "n_components": sum(
                    math.prod(context.index_spaces[space].dimension for space, _ in spec.slots)
                    if spec.slots else 1
                    for field_name, spec in context.tensor_specs.items()
                    if field_name not in context._bound_components
                ),
            }
        return register_pde(
            name, RegisteredCadabraTensorLatexResidual,
            meta=meta, aliases=aliases, overwrite=overwrite,
        )

    defaults = dict(parameters or {})
    sources = (equations,) if isinstance(equations, str) else tuple(equations)
    equations_parsed = parse_tensor_latex_equations(
        sources, context, parameters=defaults, connections=connections,
    )

    class RegisteredTensorLatexResidual(SymPyTensorResidual):
        def __init__(self, backend, *, diff_mode="reverse", **overrides):
            unknown = set(overrides) - set(defaults)
            if unknown:
                raise TypeError(f"Unknown PDE parameter(s): {sorted(unknown)}.")
            symbolic = equations_parsed if not overrides else parse_tensor_latex_equations(
                sources, context, parameters={**defaults, **overrides}, connections=connections,
            )
            super().__init__(context, symbolic, backend, diff_mode=diff_mode)

    RegisteredTensorLatexResidual.__name__ = "RegisteredTensorLatexResidual"
    RegisteredTensorLatexResidual.__qualname__ = f"{name}_TensorLatexResidual"
    if meta is None:
        meta = {
            "order": 1,
            "nonlinear": True,
            "n_components": sum(
                math.prod(context.index_spaces[space].dimension for space, _ in context.tensor_specs[field].slots)
                if context.tensor_specs[field].slots else 1
                for field in context.tensor_specs
                if field not in context._derivative_specs and field not in context._bound_components
            ),
        }
    return register_pde(
        name, RegisteredTensorLatexResidual, meta=meta, aliases=aliases, overwrite=overwrite,
    )


def cadabra_simplify(
    expression: str,
    *,
    properties: Iterable[Tuple[str, str]] = (),
    context: Optional[CadabraTensorContext] = None,
    algorithms: Sequence[str] = ("canonicalise", "rename_dummies", "collect_terms"),
) -> str:
    """Canonicalize a field-theory expression with Cadabra.

    Pass a :class:`CadabraTensorContext` to apply declared spaces, fields,
    spinors, and Clifford conventions. ``properties`` remains available for
    simple legacy declarations. Any Cadabra algorithm may be selected,
    including ``join_gamma`` and ``eliminate_kronecker``.
    """
    if context is not None:
        return str(context.simplify(expression, algorithms=algorithms))
    cadabra2 = CadabraTensorContext._load_cadabra()
    ex = cadabra2.Ex(expression)
    for property_name, pattern in properties:
        property_fn = getattr(cadabra2, property_name, None)
        if property_fn is None:
            raise ValueError(f"Cadabra has no property named {property_name!r}.")
        property_fn(cadabra2.Ex(pattern))
    for algorithm_name in algorithms:
        algorithm = getattr(cadabra2, algorithm_name, None)
        if not callable(algorithm):
            raise ValueError(f"Cadabra does not provide algorithm {algorithm_name!r}.")
        algorithm(ex)
    return str(ex)


def einsteinpy_geometry(metric, coordinates: Sequence[Any]) -> Mapping[str, Any]:
    """Construct EinsteinPy's symbolic metric, connection, and curvature.

    The caller supplies the metric components and coordinate symbols; this
    helper derives GR quantities from that declared geometry. It does not
    choose a signature, coordinates, or metric on the caller's behalf.
    """
    try:
        from einsteinpy.symbolic import ChristoffelSymbols, MetricTensor, RicciTensor, RiemannCurvatureTensor
    except ImportError as exc:
        raise ImportError(
            "The legacy EinsteinPy geometry fallback is optional. "
            "Install `physai[legacy-relativity]` to use it."
        ) from exc
    if hasattr(metric, "tolist"):
        metric = metric.tolist()
    metric_tensor = MetricTensor(metric, tuple(coordinates))
    connection = ChristoffelSymbols.from_metric(metric_tensor)
    riemann = RiemannCurvatureTensor.from_christoffels(connection)
    ricci = RicciTensor.from_riemann(riemann)
    return {
        "metric": metric_tensor,
        "connection": connection,
        "riemann": riemann,
        "ricci": ricci,
    }


__all__ = [
    "TensorIndexSpaceSpec",
    "TensorFieldSpec",
    "CadabraIndex",
    "CadabraTensorContext",
    "SymPyTensorContext",
    "SymPyTensorResidual",
    "parse_tensor_latex_equations",
    "build_tensor_latex_residual",
    "register_tensor_latex_pde",
    "cadabra_simplify",
    "einsteinpy_geometry",
]
