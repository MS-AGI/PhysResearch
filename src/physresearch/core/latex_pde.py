"""Compile a safe, useful subset of LaTeX PDE equations into residuals.

Supported notation includes arithmetic, scalar fields, explicitly indexed
vector/tensor/spinor components, partial derivative fractions and subscripts,
Laplacians, and common scalar functions. Tensor components use explicit
integer indices (for example ``A_{0}`` or ``T_{0,1}``); one equation represents
one scalar residual component. Geometry-specific operators can be supplied by
the caller. Expressions are checked with Python's AST and interpreted directly;
user text is never passed to eval.
"""
from __future__ import annotations

import ast
import keyword
import math
import re
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, Sequence, Tuple

from physresearch.core.pde_residual import PDEResidual, register_pde


_GREEK = {
    r"\alpha": "alpha", r"\beta": "beta", r"\gamma": "gamma",
    r"\delta": "delta", r"\epsilon": "epsilon", r"\theta": "theta",
    r"\kappa": "kappa", r"\lambda": "lambda", r"\mu": "mu",
    r"\nu": "nu", r"\omega": "omega", r"\rho": "rho",
    r"\sigma": "sigma", r"\tau": "tau", r"\phi": "phi",
    r"\psi": "psi", r"\xi": "xi", r"\chi": "chi",
}
_LATEX_FUNCTIONS = {
    r"\sin": "sin", r"\cos": "cos", r"\tan": "tan",
    r"\tanh": "tanh", r"\exp": "exp", r"\log": "log",
    r"\ln": "log", r"\sqrt": "sqrt",
}
_SAFE_FUNCTIONS = {"sin", "cos", "tan", "tanh", "exp", "log", "sqrt", "abs"}
_SAFE_NODES = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call, ast.Name, ast.Constant,
    ast.Load, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod,
    ast.USub, ast.UAdd, ast.Subscript, ast.Tuple,
)


@dataclass(frozen=True)
class FieldComponent:
    """Reference passed to custom operators for one declared field component."""

    name: str
    indices: Tuple[int, ...] = ()


@dataclass(frozen=True)
class _ParsedEquation:
    source: str
    lhs: ast.Expression
    rhs: ast.Expression
    derivative_order: int
    nonlinear: bool


def _read_group(text: str, start: int) -> Tuple[str, int]:
    while start < len(text) and text[start].isspace():
        start += 1
    if start >= len(text):
        raise ValueError("Unexpected end of LaTeX after a command.")
    if text[start] != "{":
        if text[start] == "\\":
            match = re.match(r"\\[A-Za-z]+", text[start:])
            if match:
                return match.group(0), start + len(match.group(0))
        match = re.match(r"[A-Za-z][A-Za-z0-9_]*|\d+(?:\.\d+)?|.", text[start:])
        if not match:
            raise ValueError("Expected a LaTeX argument.")
        return match.group(0), start + len(match.group(0))
    depth, pos = 1, start + 1
    while pos < len(text) and depth:
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            depth -= 1
        pos += 1
    if depth:
        raise ValueError("Unclosed '{' group in LaTeX equation.")
    return text[start + 1:pos - 1], pos


def _latex_symbol(token: str) -> str:
    token = re.sub(r"\\(?:mathrm|mathit|mathbf)\s*\{([^{}]+)\}", r"\1", token.strip())
    token = re.sub(r"\s+", "", token)
    applied = re.fullmatch(r"([A-Za-z][A-Za-z0-9_]*)\([^()]*\)", token)
    return (applied.group(1) if applied else token).lstrip("\\")


def _replace_derivative_fractions(
    text: str,
    fields: Sequence[str],
    coordinates: Sequence[str],
    field_shapes: Optional[Mapping[str, Tuple[int, ...]]] = None,
) -> str:
    commands = (r"\frac", r"\dfrac", r"\tfrac")
    pos = 0
    while True:
        found = [(text.find(command, pos), command) for command in commands]
        found = [(idx, command) for idx, command in found if idx >= 0]
        if not found:
            break
        idx, command = min(found)
        numerator_text, after_num = _read_group(text, idx + len(command))
        denominator_text, after_den = _read_group(text, after_num)
        numerator_text = _replace_derivative_fractions(numerator_text, fields, coordinates, field_shapes)
        denominator_text = _replace_derivative_fractions(denominator_text, fields, coordinates, field_shapes)
        numerator = re.fullmatch(
            r"\s*\\partial(?:\s*\^\s*\{?(\d+)\}?)?\s*(.+?)\s*",
            numerator_text,
        )
        variables = re.findall(
            r"\\partial(?:\s*_\s*)?\{?\s*([A-Za-z][A-Za-z0-9_]*)\}?"
            r"(?:\s*\^\s*\{?(\d+)\}?)?",
            denominator_text,
        )
        replacement = f"({numerator_text})/({denominator_text})"
        if numerator and variables:
            field_token = numerator.group(2).strip()
            component = re.fullmatch(
                r"([A-Za-z][A-Za-z0-9_]*)\s*_\s*\{\s*(\d+(?:\s*,\s*\d+)*)\s*\}",
                field_token,
            )
            field = component.group(1) if component else _latex_symbol(field_token)
            field_expr = field
            if component:
                indices = tuple(int(i.strip()) for i in component.group(2).split(","))
                shape = (field_shapes or {}).get(field, ())
                if len(indices) == len(shape) and shape and all(0 <= i < size for i, size in zip(indices, shape)):
                    field_expr += "[" + ",".join(map(str, indices)) + "]"
                else:
                    field = ""  # fail closed: leave unsupported fraction unevaluated
            derivative_vars = []
            valid = field in fields
            for variable, power in variables:
                variable = _latex_symbol(variable)
                if variable not in coordinates:
                    valid = False
                    break
                derivative_vars.extend([variable] * int(power or 1))
            if valid and len(derivative_vars) == int(numerator.group(1) or 1):
                replacement = "D(" + ", ".join([field_expr, *derivative_vars]) + ")"
        text = text[:idx] + replacement + text[after_den:]
        pos = idx + len(replacement)
    return text


def _replace_shorthand_derivatives(text: str, fields: Sequence[str], coordinates: Sequence[str]) -> str:
    for field in sorted(fields, key=len, reverse=True):
        f = re.escape(field)
        for pattern in (
            rf"\\partial\s*_\s*\{{([A-Za-z]+)\}}\s*{f}\b",
            rf"\\partial\s*_\s*([A-Za-z]+)\s*{f}\b",
        ):
            text = re.sub(
                pattern,
                lambda m: "D(" + ", ".join([field, *list(m.group(1))]) + ")",
                text,
            )
        for pattern in (rf"\b{f}_\{{([A-Za-z]+)\}}", rf"\b{f}_([A-Za-z]+)\b"):
            text = re.sub(
                pattern,
                lambda m: "D(" + ", ".join([field, *list(m.group(1))]) + ")"
                if all(axis in coordinates for axis in m.group(1)) else m.group(0),
                text,
            )
    text = re.sub(r"\\(?:nabla\s*\^\s*\{?2\}?|Delta|triangle)", "Lap", text)
    for field in sorted(fields, key=len, reverse=True):
        text = re.sub(rf"\bLap\s*{re.escape(field)}\b", f"Lap({field})", text)
    return text


def _latex_to_python(
    expression: str,
    fields: Sequence[str],
    coordinates: Sequence[str],
    field_shapes: Optional[Mapping[str, Tuple[int, ...]]] = None,
) -> str:
    text = expression.strip()
    text = re.sub(r"^\$+|\$+$", "", text).strip()
    text = text.replace(r"\left", "").replace(r"\right", "")
    for spacing in (r"\,", r"\;", r"\quad", r"\qquad", r"\!", r"\ "):
        text = text.replace(spacing, " ")
    text = _replace_derivative_fractions(text, fields, coordinates, field_shapes)
    text = _replace_shorthand_derivatives(text, fields, coordinates)
    # Explicit numeric tensor indices are deliberately required: free-index
    # Einstein notation needs equation-level index inference and is not guessed.
    for field in sorted(fields, key=len, reverse=True):
        if field_shapes and field_shapes.get(field, ()):
            text = re.sub(
                rf"\b{re.escape(field)}\s*_\s*\{{\s*(\d+(?:\s*,\s*\d+)*)\s*\}}",
                lambda m: field + "[" + ",".join(i.strip() for i in m.group(1).split(",")) + "]",
                text,
            )
    # A macro directly against a derivative it multiplies (e.g. \nu\frac{...})
    # must not fuse with the D(/Lap( that replaced the fraction, or later
    # macro-name substitution (below) merges it into one bad identifier
    # (\nu + D(...) -> nuD(...)). Mark the split while the backslash is
    # still there to disambiguate it from a field name.
    text = re.sub(r"(\\[A-Za-z]+)(?=(?:D|Lap)\()", r"\1*", text)
    coordinate_args = r"\s*,\s*".join(re.escape(axis) for axis in coordinates)
    for field in sorted(fields, key=len, reverse=True):
        text = re.sub(
            rf"\b{re.escape(field)}\s*\(\s*{coordinate_args}\s*\)",
            field,
            text,
        )
    for macro, name in _LATEX_FUNCTIONS.items():
        text = text.replace(macro, name)
    for macro, name in _GREEK.items():
        text = text.replace(macro, name)
    text = text.replace(r"\pi", "pi")
    text = text.replace(r"\cdot", "*").replace(r"\times", "*")
    while "sqrt{" in text:
        idx = text.index("sqrt{") + len("sqrt")
        group, end = _read_group(text, idx)
        text = text[:idx - len("sqrt")] + f"sqrt({group})" + text[end:]
    text = text.replace("^", "**").replace("{", "(").replace("}", ")")
    # A braced exponent (e.g. c^{2}) or other parenthesised group butted
    # directly against what follows it (e.g. c**(2)D(u, x, x), from
    # c^{2}\frac{...}) is also implicit multiplication, even with no
    # whitespace between the ")" and the next token.
    text = re.sub(r"(?<=\))(?=[A-Za-z_(])", "*", text)
    # Juxtaposition such as u u_x denotes multiplication in PDE notation.
    text = re.sub(r"(?<=[A-Za-z0-9_)])\s+(?=[A-Za-z_(])", "*", text)
    text = re.sub(r"(?<=\d)(?=[A-Za-z_(])", "*", text)
    for field in sorted(fields, key=len, reverse=True):
        text = re.sub(rf"\b({re.escape(field)})(?=(?:D|Lap)\()", r"\1*", text)
    return text.strip()


def _validate_ast(
    expression: str, allowed_names: set, source: str,
    fields: Sequence[str], coordinates: Sequence[str],
    field_shapes: Optional[Mapping[str, Tuple[int, ...]]] = None,
    custom_operators: Sequence[str] = (),
) -> ast.Expression:
    try:
        parsed = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError(
            f"Invalid LaTeX PDE syntax in {source!r}: {exc.msg} near column {exc.offset}. "
            f"Parsed expression: {expression!r}."
        ) from None
    for node in ast.walk(parsed):
        if not isinstance(node, _SAFE_NODES):
            raise ValueError(f"Unsupported syntax in PDE expression {source!r}: {type(node).__name__}.")
        if isinstance(node, ast.Name) and node.id not in allowed_names:
            raise ValueError(f"Unknown symbol {node.id!r} in PDE expression {source!r}.")
        if isinstance(node, ast.Subscript):
            field_name, indices = _component_selector(node)
            if field_name not in fields:
                raise ValueError("Tensor selectors must index a declared field.")
            shape = (field_shapes or {}).get(field_name, ())
            if not shape:
                raise ValueError(f"Field {field_name!r} is scalar; declare its field_shape before indexing it.")
            if len(indices) != len(shape):
                raise ValueError(f"Field {field_name!r} has rank {len(shape)}; provide exactly {len(shape)} indices.")
            if any(index < 0 or index >= size for index, size in zip(indices, shape)):
                raise ValueError(f"Component index for field {field_name!r} is outside shape {shape}.")
        if isinstance(node, ast.Name) and node.id in fields and (field_shapes or {}).get(node.id, ()):
            # A shaped field must be selected explicitly to keep every equation
            # a scalar residual and avoid accidental vector broadcasting.
            parent = next((p for p in ast.walk(parsed) if node in list(ast.iter_child_nodes(p))), None)
            if not isinstance(parent, (ast.Subscript, ast.Call)):
                raise ValueError(f"Tensor field {node.id!r} needs an explicit component selector, e.g. {node.id}[0].")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_FUNCTIONS | {"D", "Lap"} | set(custom_operators):
                raise ValueError(f"Unsupported function call in PDE expression {source!r}.")
            if node.keywords:
                raise ValueError("Keyword arguments are not allowed in a PDE expression.")
            if node.func.id == "D":
                if len(node.args) < 2:
                    raise ValueError("D requires a field component followed by one or more coordinate names.")
                try:
                    _field_reference(node.args[0], fields, field_shapes)
                except ValueError:
                    raise ValueError("D requires a declared field or explicitly indexed field component.") from None
                if any(not isinstance(arg, ast.Name) or arg.id not in coordinates for arg in node.args[1:]):
                    raise ValueError("D derivative variables must be declared coordinate names.")
            elif node.func.id == "Lap":
                if len(node.args) != 1:
                    raise ValueError("Lap takes one field component.")
                try:
                    _field_reference(node.args[0], fields, field_shapes)
                except ValueError:
                    raise ValueError("Lap takes a declared field or explicitly indexed field component.") from None
            elif node.func.id in custom_operators:
                continue
            elif len(node.args) != 1:
                raise ValueError(f"Function {node.func.id} takes one argument.")
    return parsed


def _component_selector(node: ast.Subscript) -> Tuple[str, Tuple[int, ...]]:
    """Read only constant integer selectors; reject slices and dynamic indices."""
    if not isinstance(node.value, ast.Name):
        raise ValueError("Only direct field component selectors such as T[0, 1] are supported.")
    raw = node.slice.elts if isinstance(node.slice, ast.Tuple) else (node.slice,)
    if not raw or any(not isinstance(item, ast.Constant) or not isinstance(item.value, int) for item in raw):
        raise ValueError("Tensor component indices must be integer constants.")
    return node.value.id, tuple(item.value for item in raw)


def _field_reference(node, fields, field_shapes=None) -> FieldComponent:
    if isinstance(node, ast.Name) and node.id in fields:
        if (field_shapes or {}).get(node.id, ()):
            raise ValueError(f"Tensor field {node.id!r} requires component indices.")
        return FieldComponent(node.id)
    if isinstance(node, ast.Subscript):
        name, indices = _component_selector(node)
        if name not in fields or not (field_shapes or {}).get(name, ()):
            raise ValueError("Indexed references must name a declared shaped field.")
        return FieldComponent(name, indices)
    raise ValueError("Expected a declared field component.")


def _has_nonlinear_product(node: ast.AST, fields: set) -> bool:
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCTIONS:
        if any({n.id for n in ast.walk(arg) if isinstance(n, ast.Name)} & fields for arg in node.args):
            return True
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Pow)):
        left = {n.id for n in ast.walk(node.left) if isinstance(n, ast.Name)} & fields
        right = {n.id for n in ast.walk(node.right) if isinstance(n, ast.Name)} & fields
        if (left and right) or (isinstance(node.op, ast.Pow) and left):
            return True
    return any(_has_nonlinear_product(child, fields) for child in ast.iter_child_nodes(node))


def _parse_equations(
    equations: str | Sequence[str],
    fields: Sequence[str],
    coordinates: Sequence[str],
    parameters: Mapping[str, Any],
    field_shapes: Optional[Mapping[str, Tuple[int, ...]]] = None,
    custom_operators: Sequence[str] = (),
    operator_orders: Optional[Mapping[str, int]] = None,
) -> Tuple[_ParsedEquation, ...]:
    sources = (equations,) if isinstance(equations, str) else tuple(equations)
    if not sources or any(not isinstance(eq, str) or not eq.strip() for eq in sources):
        raise ValueError("equations must be a non-empty LaTeX equation or sequence of equations.")
    fields = (fields,) if isinstance(fields, str) else tuple(fields)
    coordinates = (coordinates,) if isinstance(coordinates, str) else tuple(coordinates)
    for names, label in ((fields, "fields"), (coordinates, "coordinates")):
        if not names or len(set(names)) != len(names):
            raise ValueError(f"{label} must contain unique, non-empty names.")
        if any(
            not isinstance(name, str)
            or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name)
            or keyword.iskeyword(name)
            for name in names
        ):
            raise ValueError(f"{label} names must be Python-style identifiers.")
    if set(fields) & set(coordinates):
        raise ValueError("Field names and coordinate names must be distinct.")
    if set(parameters) & (set(fields) | set(coordinates)):
        raise ValueError("Parameter names cannot overlap fields or coordinates.")
    for name, value in parameters.items():
        if (not isinstance(name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name)
                or keyword.iskeyword(name)):
            raise ValueError(f"Invalid parameter name {name!r}.")
        if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"Parameter {name!r} must be a finite real number.")

    field_shapes = dict(field_shapes or {})
    if set(field_shapes) - set(fields):
        raise ValueError(f"field_shapes contains undeclared fields: {sorted(set(field_shapes) - set(fields))}.")
    normalized_shapes = {}
    for field in fields:
        shape = tuple(field_shapes.get(field, ()))
        if any(not isinstance(size, int) or isinstance(size, bool) or size <= 0 for size in shape):
            raise ValueError(f"Shape for field {field!r} must contain positive integer dimensions.")
        normalized_shapes[field] = shape
    if len(set(custom_operators)) != len(tuple(custom_operators)):
        raise ValueError("Custom operator names must be unique.")
    if any(not isinstance(name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name)
           or keyword.iskeyword(name) or name in _SAFE_FUNCTIONS | {"D", "Lap"}
           for name in custom_operators):
        raise ValueError("Custom operator names must be valid identifiers distinct from built-in operators.")
    operator_orders = dict(operator_orders or {})
    if set(operator_orders) - set(custom_operators):
        raise ValueError("operator_orders keys must name operators provided in operators=.")
    if any(not isinstance(order, int) or isinstance(order, bool) or order < 0
           for order in operator_orders.values()):
        raise ValueError("Custom operator derivative orders must be non-negative integers.")
    allowed = set(fields) | set(coordinates) | set(parameters) | {"pi", "e"}
    allowed |= _SAFE_FUNCTIONS | {"D", "Lap"} | set(custom_operators)
    parsed = []
    for source in sources:
        normalized = re.sub(
            r"\\begin\{(?:equation|aligned|split)\}|\\end\{(?:equation|aligned|split)\}",
            "", source,
        ).replace(r"\[", "").replace(r"\]", "")
        if normalized.count("=") != 1:
            raise ValueError(f"Each PDE equation must contain exactly one '=': {source!r}.")
        lhs_source, rhs_source = normalized.split("=", 1)
        lhs = _validate_ast(
            _latex_to_python(lhs_source, fields, coordinates, normalized_shapes), allowed,
            source, fields, coordinates, normalized_shapes, custom_operators,
        )
        rhs = _validate_ast(
            _latex_to_python(rhs_source, fields, coordinates, normalized_shapes), allowed,
            source, fields, coordinates, normalized_shapes, custom_operators,
        )
        order = max(1, max(
            (len(node.args) - 1 if node.func.id == "D" else 2
             if node.func.id == "Lap" else operator_orders.get(node.func.id, 0)
             for root in (lhs, rhs) for node in ast.walk(root)
             if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
             and node.func.id in {"D", "Lap", *custom_operators}),
            default=0,
        ))
        nonlinear = _has_nonlinear_product(lhs, set(fields)) or _has_nonlinear_product(rhs, set(fields))
        parsed.append(_ParsedEquation(source, lhs, rhs, order, nonlinear))
    return tuple(parsed)


def _check_units(sources, fields, coordinates, parameters, units, field_shapes, operators):
    """Dimension-check equations against ``units={"fields":..,"coordinates":..,"parameters":..}``.

    Symbols without a declared unit are inferred from the equations.  Raises :class:`DimensionError`
    (a ``ValueError``) when the equations are dimensionally inconsistent.
    """
    from physresearch.units.dimcheck import check_equation_dimensions

    allowed = {"fields", "coordinates", "parameters", "operators", "time_coordinate"}
    unknown = set(units) - allowed
    if unknown:
        raise ValueError(f"unknown keys in units=: {sorted(unknown)}; expected a subset of {sorted(allowed)}")
    declared = dict(units.get("parameters", {}))
    return check_equation_dimensions(
        sources, fields=fields, coordinates=coordinates,
        field_units=units.get("fields"), coordinate_units=units.get("coordinates"),
        parameters={name: declared.get(name) for name in {*parameters, *declared}},
        field_shapes=field_shapes, operator_dimensions=units.get("operators"),
        time_coordinate=units.get("time_coordinate", "t"),
    )


class LatexPDEResidual(PDEResidual):
    """Backend-differentiable residual compiled from LaTeX equations."""

    def __init__(
        self,
        backend,
        equations: str | Sequence[str],
        *,
        fields: Sequence[str] = ("u",),
        field_shapes: Optional[Mapping[str, Sequence[int]]] = None,
        coordinates: Sequence[str] = ("x", "t"),
        parameters: Optional[Mapping[str, Any]] = None,
        space: Any = None,
        operators: Optional[Mapping[str, Callable]] = None,
        operator_orders: Optional[Mapping[str, int]] = None,
        diff_mode: str = "reverse",
        units: Optional[Mapping[str, Any]] = None,
    ) -> None:
        super().__init__(backend, diff_mode=diff_mode)
        self.fields = (fields,) if isinstance(fields, str) else tuple(fields)
        self.coordinates = (coordinates,) if isinstance(coordinates, str) else tuple(coordinates)
        self.parameters = dict(parameters or {})
        self.field_shapes = {
            name: tuple(shape) for name, shape in (field_shapes or {}).items()
        }
        self.space = space
        self.operators = dict(operators or {})
        self.operator_orders = dict(operator_orders or {})
        if any(not callable(operator) for operator in self.operators.values()):
            raise TypeError("Every custom differential operator must be callable.")
        if any(not isinstance(v, (int, float)) or not math.isfinite(float(v))
               for v in self.parameters.values()):
            raise ValueError("LaTeX residual parameters must be finite real numbers.")
        self.equations = _parse_equations(
            equations, self.fields, self.coordinates, self.parameters,
            self.field_shapes, tuple(self.operators), self.operator_orders,
        )
        self.dimension_report = None
        if units is not None:
            # Raises DimensionError when the equations are dimensionally inconsistent.
            self.dimension_report = _check_units(
                equations, self.fields, self.coordinates, self.parameters, units, self.field_shapes, self.operators,
            )
        self._field_offsets = {}
        offset = 0
        for field in self.fields:
            shape = self.field_shapes.get(field, ())
            count = math.prod(shape) if shape else 1
            self._field_offsets[field] = (offset, shape, count)
            offset += count
        self.n_components = offset
        self.output_components = len(self.equations)
        self.order = max(eq.derivative_order for eq in self.equations)
        self.nonlinear = any(eq.nonlinear for eq in self.equations)

    def _component_offset(self, reference: FieldComponent) -> int:
        offset, shape, _ = self._field_offsets[reference.name]
        if not shape:
            if reference.indices:
                raise ValueError(f"Scalar field {reference.name!r} cannot be indexed.")
            return offset
        if len(reference.indices) != len(shape) or any(
            i < 0 or i >= size for i, size in zip(reference.indices, shape)
        ):
            raise ValueError(f"Invalid component {reference.indices} for field {reference.name!r} with shape {shape}.")
        flat = 0
        for index, size in zip(reference.indices, shape):
            flat = flat * size + index
        return offset + flat

    def _component_value(self, model_fn, points, reference: FieldComponent):
        prediction = model_fn(points)
        total = self.n_components
        if len(self.fields) == 1:
            shape = self.field_shapes.get(reference.name, ())
            if shape and prediction.ndim >= len(shape) + 1 and tuple(prediction.shape[-len(shape):]) == shape:
                return prediction[(...,) + reference.indices]
        if total == 1 and prediction.ndim == 1:
            return prediction
        if prediction.ndim < 2 or prediction.shape[-1] < total:
            raise ValueError(
                f"model_fn must return {total} flattened field channels in its last dimension; "
                f"received shape {prediction.shape}."
            )
        return prediction[..., self._component_offset(reference)]

    def _differentiate(self, model_fn, points, field: FieldComponent, axes: Sequence[str]):
        backend = self.backend

        def current(query):
            return self._component_value(model_fn, query, field)

        for axis in (self.coordinates.index(name) for name in axes):
            previous = current
            gradient = backend.grad(
                lambda query, prev=previous: backend.sum(prev(query)), mode=self.diff_mode
            )
            current = lambda query, grad=gradient, index=axis: grad(query)[..., index]
        return current(points)

    def _evaluate(self, node, model_fn, points):
        backend = self.backend
        if isinstance(node, ast.Expression):
            return self._evaluate(node.body, model_fn, points)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)):
                return node.value
            raise ValueError("Only numeric constants are supported.")
        if isinstance(node, ast.Name):
            if node.id in self.fields:
                return self._component_value(model_fn, points, FieldComponent(node.id))
            if node.id in self.coordinates:
                return points[..., self.coordinates.index(node.id)]
            if node.id in self.parameters:
                return self.parameters[node.id]
            if node.id == "pi": return math.pi
            if node.id == "e": return math.e
            raise ValueError(f"Unknown PDE symbol {node.id!r}.")
        if isinstance(node, ast.Subscript):
            return self._component_value(model_fn, points, FieldComponent(*_component_selector(node)))
        if isinstance(node, ast.UnaryOp):
            value = self._evaluate(node.operand, model_fn, points)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp):
            lhs = self._evaluate(node.left, model_fn, points)
            rhs = self._evaluate(node.right, model_fn, points)
            if isinstance(node.op, ast.Add): return lhs + rhs
            if isinstance(node.op, ast.Sub): return lhs - rhs
            if isinstance(node.op, ast.Mult): return lhs * rhs
            if isinstance(node.op, ast.Div): return lhs / rhs
            if isinstance(node.op, ast.Pow): return lhs ** rhs
            if isinstance(node.op, ast.Mod): return lhs % rhs
        if isinstance(node, ast.Call):
            name = node.func.id
            if name in {"D", "Lap"}:
                if not node.args:
                    raise ValueError(f"{name} expects a declared field component as its first argument.")
                field = _field_reference(node.args[0], self.fields, self.field_shapes)
                if name == "D":
                    if len(node.args) < 2 or any(
                        not isinstance(arg, ast.Name) or arg.id not in self.coordinates for arg in node.args[1:]
                    ):
                        raise ValueError("D(field, coordinate, ...) requires declared coordinate names.")
                    return self._differentiate(model_fn, points, field, [arg.id for arg in node.args[1:]])
                if len(node.args) != 1:
                    raise ValueError("Lap takes exactly one field argument.")
                spatial = [axis for axis in self.coordinates if axis != "t"]
                if not spatial:
                    raise ValueError("Lap requires at least one non-time coordinate.")
                terms = [self._differentiate(model_fn, points, field, (axis, axis)) for axis in spatial]
                result = terms[0]
                for term in terms[1:]:
                    result = result + term
                return result
            if name in self.operators:
                args = []
                for arg in node.args:
                    if isinstance(arg, (ast.Name, ast.Subscript)):
                        try:
                            args.append(_field_reference(arg, self.fields, self.field_shapes))
                            continue
                        except ValueError:
                            if isinstance(arg, ast.Name) and arg.id in self.coordinates:
                                args.append(arg.id)
                                continue
                            raise
                    args.append(self._evaluate(arg, model_fn, points))
                # Callback contract: operator(residual, model_fn, points, *args).
                # The residual exposes .space, .backend, and _differentiate so
                # custom geometry implementations can honor their own metric.
                return self.operators[name](self, model_fn, points, *args)
            args = [self._evaluate(arg, model_fn, points) for arg in node.args]
            if len(args) != 1:
                raise ValueError(f"Function {name} takes one argument.")
            return backend.abs(args[0]) if name == "abs" else getattr(backend, name)(args[0])
        raise ValueError(f"Unsupported PDE expression node {type(node).__name__}.")

    def __call__(self, model_fn, points):
        if points.shape[-1] != len(self.coordinates):
            raise ValueError(
                f"Equation declares {len(self.coordinates)} coordinates; received {points.shape[-1]} columns."
            )
        residuals = [
            self._evaluate(eq.lhs, model_fn, points) - self._evaluate(eq.rhs, model_fn, points)
            for eq in self.equations
        ]
        return residuals[0] if len(residuals) == 1 else self.backend.stack(residuals, axis=-1)


def build_latex_residual(
    equations: str | Sequence[str],
    backend,
    *,
    fields: Sequence[str] = ("u",),
    field_shapes: Optional[Mapping[str, Sequence[int]]] = None,
    coordinates: Sequence[str] = ("x", "t"),
    parameters: Optional[Mapping[str, Any]] = None,
    space: Any = None,
    operators: Optional[Mapping[str, Callable]] = None,
    operator_orders: Optional[Mapping[str, int]] = None,
    diff_mode: str = "reverse",
    units: Optional[Mapping[str, Any]] = None,
) -> LatexPDEResidual:
    """Compile scalar residual equations, including explicitly indexed fields.

    ``field_shapes`` maps each vector/tensor/spinor field to its component
    shape; multiple fields are returned as flattened channels in field order.
    A single shaped field may instead use its native trailing component shape.
    For example, ``fields=("A",), field_shapes={"A": (4,)}`` accepts
    ``A_{0}`` (or ``A[0]``) in an equation.
    Equations are scalar components, so provide one equation per residual
    component. Geometry-aware operators can be passed via ``operators``;
    each callback has signature ``operator(residual, model_fn, points, *args)``
    and receives ``residual.space`` as the caller-supplied geometry/context.
    Set ``operator_orders`` when a custom operator differentiates its field
    arguments so AutoOptimizer receives the correct derivative-order hint.

    Pass ``units={"fields": {"u": "K"}, "coordinates": {"x": "m", "t": "s"}, "parameters": {"k": "m/s"}}`` to
    dimension-check the equations: an inconsistent equation (``u_t + k u_x`` with ``k`` in kg) raises
    :class:`physresearch.units.DimensionError`, and unlisted parameters have their dimensions inferred; the result is
    kept on ``residual.dimension_report``.
    """
    return LatexPDEResidual(
        backend, equations, fields=fields, coordinates=coordinates,
        field_shapes=field_shapes, parameters=parameters, space=space,
        operators=operators, operator_orders=operator_orders, diff_mode=diff_mode, units=units,
    )


def register_latex_pde(
    name: str,
    equations: str | Sequence[str],
    *,
    fields: Sequence[str] = ("u",),
    field_shapes: Optional[Mapping[str, Sequence[int]]] = None,
    coordinates: Sequence[str] = ("x", "t"),
    parameters: Optional[Mapping[str, Any]] = None,
    space: Any = None,
    operators: Optional[Mapping[str, Callable]] = None,
    operator_orders: Optional[Mapping[str, int]] = None,
    meta: Any = None,
    aliases: Sequence[str] = (),
    overwrite: bool = False,
    units: Optional[Mapping[str, Any]] = None,
):
    """Validate, compile, and register equations for build_residual(name, backend).

    ``units`` (see :func:`build_latex_residual`) dimension-checks the equations once, at registration.
    """
    fields = (fields,) if isinstance(fields, str) else tuple(fields)
    coordinates = (coordinates,) if isinstance(coordinates, str) else tuple(coordinates)
    shapes = {name: tuple(shape) for name, shape in (field_shapes or {}).items()}
    operator_map = dict(operators or {})
    defaults = dict(parameters or {})
    sources = (equations,) if isinstance(equations, str) else tuple(equations)
    operator_order_map = dict(operator_orders or {})
    parsed = _parse_equations(
        sources, fields, coordinates, defaults, shapes, tuple(operator_map), operator_order_map,
    )
    if units is not None:
        _check_units(sources, fields, coordinates, defaults, units, shapes, operator_map)

    class RegisteredLatexResidual(LatexPDEResidual):
        def __init__(self, backend, *, diff_mode="reverse", **overrides):
            unknown = set(overrides) - set(defaults)
            if unknown:
                raise TypeError(f"Unknown PDE parameter(s): {sorted(unknown)}.")
            super().__init__(
                backend, sources, fields=fields, coordinates=coordinates,
                field_shapes=shapes, parameters={**defaults, **overrides},
                space=space, operators=operator_map, operator_orders=operator_order_map,
                diff_mode=diff_mode,
            )

    RegisteredLatexResidual.__name__ = "RegisteredLatexResidual"
    RegisteredLatexResidual.__qualname__ = f"{name}_LatexResidual"
    if meta is None:
        meta = {
            "order": max(eq.derivative_order for eq in parsed),
            "nonlinear": any(eq.nonlinear for eq in parsed),
            "n_components": sum(math.prod(shapes.get(field, ())) if shapes.get(field, ()) else 1 for field in fields),
        }
    return register_pde(
        name, RegisteredLatexResidual, meta=meta, aliases=aliases, overwrite=overwrite,
    )


from physresearch.core.tensor_calculus import (
    CadabraIndex,
    CadabraTensorContext,
    CadabraTensorResidual,
    TensorFieldSpec,
    TensorIndexSpaceSpec,
    build_tensor_latex_residual,
    cadabra_simplify,
    cadabra_geometry,
    parse_tensor_latex_equations,
    register_tensor_latex_pde,
)

__all__ = [
    "FieldComponent",
    "LatexPDEResidual",
    "build_latex_residual",
    "register_latex_pde",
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
