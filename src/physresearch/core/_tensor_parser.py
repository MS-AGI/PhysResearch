"""Parser for abstract-index tensor LaTeX.

The grammar is the subset of LaTeX that physicists write for tensor field
equations::

    sum      := term (('+' | '-') term)*
    term     := unary (('*' | '/' | juxtaposition) unary)*
    unary    := ('+' | '-') unary | power
    power    := atom ('^' exponent)?
    atom     := number | symbol | tensor_ref | '(' sum ')' | '{' sum '}'
              | \\frac{..}{..} | \\sqrt{..} | function operand
              | (\\partial | \\nabla) ('_' | '^') index operand | \\Box operand

A derivative operator acts on the single operand that follows it (a tensor, a
bracketed expression, a power, a function or another operator), so
``\\partial_x u v`` is ``(\\partial_x u) v`` and ``\\partial_x (u v)`` is the
product rule. ``\\frac{\\partial^2 u}{\\partial x \\partial y}`` is accepted too.
Everything is parsed into a small tree of nodes that carries the index
structure; :mod:`physresearch.core.tensor_calculus` binds index labels to index
spaces and evaluates the tree. The parser imports nothing heavy and never
evaluates its input.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Sequence, Tuple


class TensorParseError(ValueError):
    """Raised for malformed or unsupported tensor LaTeX."""


_GREEK_NAMES = frozenset(
    "alpha beta gamma delta epsilon varepsilon zeta eta theta vartheta iota kappa "
    "lambda mu nu xi pi varpi rho varrho sigma varsigma tau upsilon phi varphi chi "
    "psi omega Gamma Delta Theta Lambda Xi Pi Sigma Upsilon Phi Psi Omega".split()
)
_UNICODE_GREEK = {
    "α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ε": "epsilon",
    "ϵ": "varepsilon", "ζ": "zeta", "η": "eta", "θ": "theta", "ϑ": "vartheta",
    "ι": "iota", "κ": "kappa", "λ": "lambda", "μ": "mu", "ν": "nu", "ξ": "xi",
    "π": "pi", "ϖ": "varpi", "ρ": "rho", "ϱ": "varrho", "σ": "sigma",
    "ς": "varsigma", "τ": "tau", "υ": "upsilon", "φ": "phi", "ϕ": "varphi",
    "χ": "chi", "ψ": "psi", "ω": "omega", "Γ": "Gamma", "Δ": "Delta",
    "Θ": "Theta", "Λ": "Lambda", "Ξ": "Xi", "Π": "Pi", "Σ": "Sigma",
    "Υ": "Upsilon", "Φ": "Phi", "Ψ": "Psi", "Ω": "Omega",
}

#: scalar functions accepted in equations (spelling -> canonical name)
FUNCTION_ALIASES = {
    "sin": "sin", "cos": "cos", "tan": "tan", "sinh": "sinh", "cosh": "cosh",
    "tanh": "tanh", "exp": "exp", "log": "log", "ln": "log", "abs": "abs",
    "Abs": "abs", "atan": "atan", "arctan": "atan", "sqrt": "sqrt",
}

_SKIP_COMMANDS = ("left", "right", "displaystyle", "mathrm", "mathit", "text", "quad", "qquad")
_COMMAND = re.compile(r"\\([A-Za-z]+)")
_NUMBER = re.compile(r"(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_WORD = re.compile(r"[A-Za-z][A-Za-z0-9]*")


# --------------------------------------------------------------------------- nodes
@dataclass(eq=False)
class Index:
    """One written index: a label (``mu``, ``i``), a coordinate name or an integer."""

    label: str
    variance: str                    # 'up' | 'down'
    space: Optional[str] = None      # filled in by the binder
    pin: Optional[int] = None        # explicit component number, filled in by the binder


@dataclass(eq=False)
class Node:
    pass


@dataclass(eq=False)
class Num(Node):
    value: float


@dataclass(eq=False)
class Sym(Node):
    name: str


@dataclass(eq=False)
class Ref(Node):
    name: str
    indices: Tuple[Index, ...]


@dataclass(eq=False)
class Add(Node):
    terms: Tuple[Tuple[int, Node], ...]


@dataclass(eq=False)
class Mul(Node):
    factors: Tuple[Node, ...]


@dataclass(eq=False)
class Div(Node):
    num: Node
    den: Node


@dataclass(eq=False)
class Pow(Node):
    base: Node
    exp: Node


@dataclass(eq=False)
class Func(Node):
    name: str
    arg: Node


@dataclass(eq=False)
class Deriv(Node):
    kind: str                        # 'partial' | 'nabla'
    index: Index
    operand: Node


@dataclass(eq=False)
class Box(Node):
    operand: Node


@dataclass(eq=False)
class Equation:
    lhs: Node
    rhs: Node
    source: str = ""


# --------------------------------------------------------------------------- helpers
def normalize(text: str) -> str:
    """Replace unicode Greek by LaTeX commands and drop layout-only commands."""
    out = []
    for ch in text:
        out.append("\\" + _UNICODE_GREEK[ch] + " " if ch in _UNICODE_GREEK else ch)
    return "".join(out)


def split_equations(source: str) -> List[str]:
    """Split a block (``aligned`` environment, ``\\\\`` or newline separated)."""
    text = re.sub(r"\\begin\{(?:aligned|align\*?|equation\*?|gather\*?)\}", "", source)
    text = re.sub(r"\\end\{(?:aligned|align\*?|equation\*?|gather\*?)\}", "", text)
    text = text.replace("&", "")
    parts = []
    for chunk in re.split(r"\\\\|\n", text):
        chunk = chunk.strip()
        if chunk:
            parts.append(chunk)
    return parts


def _matching(text: str, start: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    for i in range(start, len(text)):
        if text[i] == open_ch:
            depth += 1
        elif text[i] == close_ch:
            depth -= 1
            if depth == 0:
                return i
    raise TensorParseError(f"Unclosed {open_ch!r} in {text!r}.")


def top_level_equals(text: str) -> List[int]:
    depth, found = 0, []
    for i, ch in enumerate(text):
        if ch in "({[":
            depth += 1
        elif ch in ")}]":
            depth -= 1
        elif ch == "=" and depth == 0 and text[i - 1:i] not in ("<", ">", "!"):
            found.append(i)
    return found


# --------------------------------------------------------------------------- parser
class TensorParser:
    """Recursive-descent parser; see the module docstring for the grammar.

    ``tensors`` maps declared tensor names to their rank, ``coordinates`` and
    ``parameters`` are the bare scalar names that may appear in equations.
    """

    def __init__(
        self,
        tensors: "dict[str, int]",
        coordinates: Iterable[str] = (),
        parameters: Iterable[str] = (),
    ):
        self.tensors = dict(tensors)
        self.coordinates = frozenset(coordinates)
        self.parameters = frozenset(parameters)
        self.s = ""
        self.i = 0
        self._fresh = 0

    # -- public ---------------------------------------------------------------
    def parse_equation(self, source: str) -> Equation:
        text = normalize(source).strip()
        cuts = top_level_equals(text)
        if len(cuts) != 1:
            raise TensorParseError(
                f"Each tensor equation needs exactly one '=': {source!r}."
            )
        left, right = text[:cuts[0]], text[cuts[0] + 1:]
        return Equation(self.parse_expression(left), self.parse_expression(right), source)

    def parse_expression(self, text: str) -> Node:
        saved = self.s, self.i
        self.s, self.i = normalize(text), 0
        try:
            node = self._sum()
            self._ws()
            if self.i != len(self.s):
                raise TensorParseError(
                    f"Unexpected {self.s[self.i:self.i + 12]!r} in {text!r}."
                )
            return node
        finally:
            self.s, self.i = saved

    # -- lexical --------------------------------------------------------------
    def _ws(self):
        s = self.s
        while self.i < len(s):
            if s[self.i].isspace():
                self.i += 1
                continue
            if s.startswith("\\,", self.i) or s.startswith("\\;", self.i) \
                    or s.startswith("\\!", self.i) or s.startswith("\\ ", self.i):
                self.i += 2
                continue
            m = _COMMAND.match(s, self.i)
            if m and m.group(1) in _SKIP_COMMANDS:
                self.i = m.end()
                continue
            break

    def _peek(self) -> str:
        self._ws()
        return self.s[self.i] if self.i < len(self.s) else ""

    def _eat(self, token: str) -> bool:
        self._ws()
        if self.s.startswith(token, self.i):
            self.i += len(token)
            return True
        return False

    def _expect(self, token: str):
        if not self._eat(token):
            raise TensorParseError(f"Expected {token!r} at {self.s[self.i:self.i + 12]!r}.")

    def _group_text(self) -> str:
        """Return the text inside a ``{...}`` group starting at the cursor."""
        self._ws()
        if self.i >= len(self.s) or self.s[self.i] != "{":
            raise TensorParseError(f"Expected '{{' at {self.s[self.i:self.i + 12]!r}.")
        end = _matching(self.s, self.i, "{", "}")
        inner = self.s[self.i + 1:end]
        self.i = end + 1
        return inner

    def _sub(self, text: str) -> Node:
        return self.parse_expression(text)

    # -- expression levels ----------------------------------------------------
    def _sum(self) -> Node:
        terms = []
        sign = 1
        self._ws()
        if self._eat("-"):
            sign = -1
        elif self._eat("+"):
            pass
        terms.append((sign, self._term()))
        while True:
            ch = self._peek()
            if ch == "+":
                self.i += 1
                terms.append((1, self._term()))
            elif ch == "-":
                self.i += 1
                terms.append((-1, self._term()))
            else:
                break
        if len(terms) == 1 and terms[0][0] == 1:
            return terms[0][1]
        return Add(tuple(terms))

    def _starts_atom(self) -> bool:
        self._ws()
        if self.i >= len(self.s):
            return False
        c = self.s[self.i]
        if c.isalnum() or c in "({.":
            return True
        if c == "\\":
            m = _COMMAND.match(self.s, self.i)
            return bool(m) and m.group(1) not in ("cdot", "times", "div", "right")
        return False

    def _term(self) -> Node:
        factors: List[Node] = [self._unary()]
        result: Optional[Node] = None
        while True:
            self._ws()
            if self._eat("*") or self._eat("\\cdot") or self._eat("\\times"):
                factors.append(self._unary())
            elif self._peek() == "/" or self.s.startswith("\\div", self.i):
                self.i += 1 if self.s[self.i] == "/" else 4
                den = self._unary()
                num = factors[0] if len(factors) == 1 else Mul(tuple(factors))
                result = Div(num, den) if result is None else Div(result, den)
                factors, result = [result], None  # a/b c  ->  (a/b) c
            elif self._starts_atom():
                factors.append(self._unary())
            else:
                break
        return factors[0] if len(factors) == 1 else Mul(tuple(factors))

    def _unary(self) -> Node:
        ch = self._peek()
        if ch == "-":
            self.i += 1
            return Mul((Num(-1.0), self._unary()))
        if ch == "+":
            self.i += 1
            return self._unary()
        return self._power()

    def _power(self) -> Node:
        base = self._atom()
        while True:
            self._ws()
            if self.s.startswith("**", self.i):
                self.i += 2
            elif self._peek() == "^":
                self.i += 1
            else:
                break
            base = Pow(base, self._exponent())
        return base

    def _exponent(self) -> Node:
        self._ws()
        if self.i < len(self.s) and self.s[self.i] == "{":
            return self._sub(self._group_text())
        if self.i < len(self.s) and self.s[self.i] == "(":
            end = _matching(self.s, self.i, "(", ")")
            inner = self.s[self.i + 1:end]
            self.i = end + 1
            return self._sub(inner)
        sign = 1
        if self._eat("-"):
            sign = -1
        elif self._eat("+"):
            pass
        m = _NUMBER.match(self.s, self.i)
        if m:
            self.i = m.end()
            return Num(sign * float(m.group()))
        atom = self._atom_no_postfix()
        return atom if sign == 1 else Mul((Num(-1.0), atom))

    # -- atoms ----------------------------------------------------------------
    def _atom_no_postfix(self) -> Node:
        return self._atom()

    def _atom(self) -> Node:
        self._ws()
        if self.i >= len(self.s):
            raise TensorParseError(f"Unexpected end of expression in {self.s!r}.")
        s, c = self.s, self.s[self.i]
        if c == "(":
            end = _matching(s, self.i, "(", ")")
            inner = s[self.i + 1:end]
            self.i = end + 1
            return self._sub(inner)
        if c == "{":
            return self._sub(self._group_text())
        m = _NUMBER.match(s, self.i)
        if m:
            self.i = m.end()
            return Num(float(m.group()))
        if c == "\\":
            return self._command()
        if c.isalpha():
            return self._word()
        raise TensorParseError(f"Unexpected {s[self.i:self.i + 12]!r} in {s!r}.")

    def _command(self) -> Node:
        m = _COMMAND.match(self.s, self.i)
        if not m:
            raise TensorParseError(f"Unsupported token {self.s[self.i:self.i + 6]!r}.")
        name = m.group(1)
        self.i = m.end()
        if name == "frac":
            return self._frac()
        if name == "sqrt":
            self._ws()
            if self.i < len(self.s) and self.s[self.i] == "[":
                raise TensorParseError(r"\sqrt[n]{..} is not supported; use a power.")
            return Func("sqrt", self._operand_arg())
        if name in ("partial", "nabla"):
            return self._derivative(name)
        if name in ("Box", "square"):
            return Box(self._power())
        if name in FUNCTION_ALIASES:
            return self._function(FUNCTION_ALIASES[name])
        if name in _GREEK_NAMES:
            return self._named(name)
        raise TensorParseError(f"Unsupported LaTeX command \\{name}.")

    def _word(self) -> Node:
        m = _WORD.match(self.s, self.i)
        word = m.group()
        known = set(self.tensors) | self.coordinates | self.parameters
        if word in FUNCTION_ALIASES and word not in known:
            self.i = m.end()
            return self._function(FUNCTION_ALIASES[word])
        if word in ("pi", "E") and word not in known:
            self.i = m.end()
            return Sym(word)
        if word in known:
            self.i = m.end()
            return self._named(word)
        # Implicit product of single-symbol names (``uv``, ``xy``): longest known prefix.
        pieces, rest = [], word
        while rest:
            for cut in range(len(rest), 0, -1):
                if rest[:cut] in known:
                    pieces.append(rest[:cut])
                    rest = rest[cut:]
                    break
            else:
                raise TensorParseError(
                    f"Unknown symbol {word!r}: declare it as a tensor, coordinate or parameter."
                )
        self.i = m.end()
        nodes = []
        for k, piece in enumerate(pieces):
            nodes.append(self._named(piece, allow_indices=(k == len(pieces) - 1)))
        return Mul(tuple(nodes))

    def _named(self, name: str, allow_indices: bool = True) -> Node:
        if name in self.tensors:
            rank = self.tensors[name]
            ups, downs = self._index_groups(rank) if allow_indices else ([], [])
            if len(ups) + len(downs) not in (0, rank):
                raise TensorParseError(
                    f"Tensor {name!r} has rank {rank} but {len(ups) + len(downs)} indices were written."
                )
            if rank and not (ups or downs):
                raise TensorParseError(f"Tensor {name!r} needs {rank} indices.")
            return Ref(name, tuple(ups + downs) if not rank else self._order(ups, downs, name))
        if name in self.coordinates or name in self.parameters or name in ("pi", "E"):
            return Sym(name)
        raise TensorParseError(f"Unknown symbol {name!r}.")

    @staticmethod
    def _order(ups, downs, name):
        # Keep a stable order marker: ups and downs are re-assigned to slots by the binder.
        return tuple(ups) + tuple(downs)

    def _index_groups(self, rank: int):
        ups: List[Index] = []
        downs: List[Index] = []
        written = 0
        while written < rank:
            self._ws()
            if self.i >= len(self.s) or self.s[self.i] not in "_^":
                break
            marker = self.s[self.i]
            self.i += 1
            tokens = self._index_tokens()
            variance = "up" if marker == "^" else "down"
            target = ups if variance == "up" else downs
            target.extend(Index(tok, variance) for tok in tokens)
            written += len(tokens)
        return ups, downs

    def _index_tokens(self) -> List[str]:
        self._ws()
        s = self.s
        if self.i < len(s) and s[self.i] == "{":
            inner = self._group_text()
            return self._split_index_group(inner)
        m = _COMMAND.match(s, self.i)
        if m and m.group(1) in _GREEK_NAMES:
            self.i = m.end()
            return [m.group(1)]
        if self.i < len(s) and (s[self.i].isalnum()):
            tok = s[self.i]
            self.i += 1
            return [tok]
        raise TensorParseError(f"Bad index at {s[self.i:self.i + 8]!r}.")

    def _split_index_group(self, inner: str) -> List[str]:
        tokens: List[str] = []
        pos = 0
        while pos < len(inner):
            ch = inner[pos]
            if ch.isspace() or ch in ",;":
                pos += 1
                continue
            if ch == "\\":
                m = _COMMAND.match(inner, pos)
                if not m or m.group(1) not in _GREEK_NAMES:
                    raise TensorParseError(f"Unsupported index token {inner[pos:pos + 6]!r}.")
                tokens.append(m.group(1))
                pos = m.end()
                continue
            m = _WORD.match(inner, pos)
            if m:
                word = m.group()
                if word in self.coordinates:
                    tokens.append(word)
                else:  # LaTeX semantics: ``_{ab}`` is two indices
                    tokens.extend(re.findall(r"[A-Za-z]\d*", word))
                pos = m.end()
                continue
            m = re.compile(r"\d+").match(inner, pos)
            if m:
                tokens.append(m.group())
                pos = m.end()
                continue
            raise TensorParseError(f"Unsupported index token {inner[pos:pos + 6]!r}.")
        if not tokens:
            raise TensorParseError("Empty index group.")
        return tokens

    # -- functions / fractions / derivatives ----------------------------------
    def _operand_arg(self) -> Node:
        self._ws()
        if self.i < len(self.s) and self.s[self.i] == "{":
            return self._sub(self._group_text())
        if self.i < len(self.s) and self.s[self.i] == "(":
            end = _matching(self.s, self.i, "(", ")")
            inner = self.s[self.i + 1:end]
            self.i = end + 1
            return self._sub(inner)
        return self._power()

    def _function(self, name: str) -> Node:
        exponent = None
        self._ws()
        if self.i < len(self.s) and self.s[self.i] == "^":
            self.i += 1
            exponent = self._exponent()
        node: Node = Func(name, self._operand_arg())
        return Pow(node, exponent) if exponent is not None else node

    def _frac(self) -> Node:
        numerator = self._group_text()
        denominator = self._group_text()
        derivative = self._frac_derivative(numerator, denominator)
        if derivative is not None:
            return derivative
        return Div(self._sub(numerator), self._sub(denominator))

    def _frac_derivative(self, numerator: str, denominator: str) -> Optional[Node]:
        num = numerator.strip()
        m = re.match(r"\\partial\s*(?:\^\s*(?:\{(\d+)\}|(\d)))?\s*(.*)$", num, re.S)
        if not m:
            return None
        order = int(m.group(1) or m.group(2) or 1)
        rest = m.group(3).strip()
        axes: List[str] = []
        for part in re.finditer(
            r"\\partial\s*([A-Za-z][A-Za-z0-9]*|\\[A-Za-z]+)\s*(?:\^\s*(?:\{(\d+)\}|(\d)))?",
            denominator,
        ):
            power = int(part.group(2) or part.group(3) or 1)
            axes.extend([part.group(1)] * power)
        leftover = re.sub(
            r"\\partial\s*([A-Za-z][A-Za-z0-9]*|\\[A-Za-z]+)\s*(?:\^\s*(?:\{\d+\}|\d))?", "", denominator
        ).strip()
        if not axes or leftover or len(axes) != order:
            raise TensorParseError(
                f"Cannot read the derivative \\frac{{{numerator}}}{{{denominator}}}."
            )
        if rest:
            operand = self._sub(rest)
        else:
            operand = self._power()
        for axis in reversed(axes):
            axis = axis.lstrip("\\")
            operand = Deriv("partial", Index(axis, "down"), operand)
        return operand

    def _derivative(self, command: str) -> Node:
        kind = "partial" if command == "partial" else "nabla"
        self._ws()
        indices: List[Index] = []
        while self.i < len(self.s) and self.s[self.i] in "_^":
            marker = self.s[self.i]
            self.i += 1
            self._ws()
            tokens = self._index_tokens()
            repeat = 1
            if marker == "_":
                self._ws()
                if self.i < len(self.s) and self.s[self.i] == "^" and len(tokens) == 1:
                    save = self.i
                    self.i += 1
                    self._ws()
                    m = re.match(r"\{(\d+)\}|(\d)", self.s[self.i:])
                    if m:
                        repeat = int(m.group(1) or m.group(2))
                        self.i += m.end()
                    else:
                        self.i = save
            variance = "up" if marker == "^" else "down"
            for tok in tokens:
                indices.extend([Index(tok, variance) for _ in range(repeat)])
            self._ws()
        if not indices:
            raise TensorParseError(f"\\{command} needs an index, e.g. \\{command}_{{\\mu}}.")
        operand = self._power()
        for index in reversed(indices):
            operand = Deriv(kind, Index(index.label, index.variance), operand)
        return operand