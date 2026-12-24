"""Dependency API source scanners used by the deprecation tests."""

import ast
from functools import lru_cache
import importlib
import importlib.util
import inspect
import re
import sysconfig
from pathlib import Path

try:
    import torch  # Load PyTorch first when present, before optional frameworks.
except ImportError:
    torch = None

SOURCE_ROOT = Path(__file__).resolve().parents[1] / "src" / "physresearch"
_MISSING = object()
_DEPRECATED_DOC = re.compile(
    r"(?is)^\s*(?:\[\*deprecated\*\]|\.\.\s+deprecated::|"
    r"deprecated(?:\s+(?:since|in|function|class)\b|[:.]|\s*$))"
)
_DEPRECATED_PARAMETER = re.compile(
    r"`{1,2}\(?([A-Za-z_]\w*)\)?`{1,2}"
)
_DEPRECATED_TEXT = re.compile(
    r"\b(?:deprecated|deprecation|will be removed|scheduled for removal)\b",
    re.IGNORECASE,
)
_PARAMETER_WORD = re.compile(r"\b(?:arguments?|parameters?)\b", re.IGNORECASE)
_PARAMETER_DECLARATION = re.compile(r"^\s{0,8}([A-Za-z_]\w*)\s*:\s*")


class _DeprecatedAPI:
    def __init__(self, reason):
        self.reason = reason


def _is_physresearch_module(name):
    return name == "physresearch" or name.startswith("physresearch.")


def _module_name(source_path):
    relative = source_path.relative_to(SOURCE_ROOT.parent)
    parts = list(relative.with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _package_name(source_path):
    module = _module_name(source_path)
    return module if source_path.name == "__init__.py" else module.rpartition(".")[0]


def _import_module(name):
    try:
        return importlib.import_module(name)
    except (ImportError, ModuleNotFoundError, ValueError):
        return None


def _is_standard_library_module(name):
    try:
        spec = importlib.util.find_spec(name.partition(".")[0])
    except (ImportError, ModuleNotFoundError, ValueError):
        return False
    if spec is None:
        return False
    if spec.origin in {"built-in", "frozen"}:
        return True
    if not spec.origin:
        return False

    origin = Path(spec.origin).resolve()
    stdlib = Path(sysconfig.get_paths()["stdlib"]).resolve()
    if not origin.is_relative_to(stdlib):
        return False
    return not any(
        origin.is_relative_to(Path(sysconfig.get_paths()[key]).resolve())
        for key in ("purelib", "platlib")
        if sysconfig.get_paths().get(key)
    )


def _imported_member(module, name):
    value = inspect.getattr_static(module, name, _MISSING)
    if value is not _MISSING:
        return value
    deprecated_attrs = vars(module).get("_deprecated_attrs", {})
    if name in deprecated_attrs:
        replacement = deprecated_attrs[name]
        return _DeprecatedAPI(
            "Deprecated PyTorch alias; use "
            f"{replacement.__module__}.{replacement.__name__}()"
        )
    if isinstance(module, type(importlib)):
        return _import_module(f"{module.__name__}.{name}") or _MISSING
    return _MISSING


@lru_cache(maxsize=1)
def _tensorflow_deprecation_map():
    try:
        from tensorflow.tools.compatibility import module_deprecations_v2
    except ImportError:
        return {}
    return module_deprecations_v2.MODULE_DEPRECATIONS


@lru_cache(maxsize=1)
def tensorflow_rewrite_spec():
    try:
        from tensorflow.tools.compatibility import tf_upgrade_v2
    except ImportError:
        return None
    return tf_upgrade_v2.TFAPIChangeSpec()


@lru_cache(maxsize=1)
def _tensorflow_module():
    return _import_module("tensorflow")


def _dotted_name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _dotted_name(node.value)
        return f"{parent}.{node.attr}" if parent else ""
    return ""


def _tensorflow_import_aliases(tree):
    aliases = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "tensorflow":
                    aliases[alias.asname or "tensorflow"] = "tf"
                elif alias.name.startswith("tensorflow."):
                    if alias.asname:
                        aliases[alias.asname] = "tf." + alias.name[len("tensorflow."):]
                    else:
                        aliases["tensorflow"] = "tf"
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module == "tensorflow":
                prefix = "tf"
            elif node.module.startswith("tensorflow."):
                prefix = "tf." + node.module[len("tensorflow."):]
            else:
                continue
            for alias in node.names:
                if alias.name != "*":
                    aliases[alias.asname or alias.name] = f"{prefix}.{alias.name}"
    return aliases


def _tensorflow_deprecation_findings(tree):
    deprecations = _tensorflow_deprecation_map()
    if not deprecations:
        return []

    aliases = _tensorflow_import_aliases(tree)
    findings = set()
    deprecated_modules = sorted(deprecations, key=len, reverse=True)

    def check_canonical_reference(canonical_name, lineno):
        for deprecated_module in deprecated_modules:
            if (
                canonical_name == deprecated_module
                or canonical_name.startswith(deprecated_module + ".")
            ):
                findings.add((
                    lineno,
                    canonical_name,
                    deprecations[deprecated_module][1],
                ))
                break

    def check_reference(name, lineno):
        root, separator, suffix = name.partition(".")
        if root in aliases:
            canonical_name = aliases[root] + (f".{suffix}" if separator else "")
            check_canonical_reference(canonical_name, lineno)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("tensorflow."):
                    name = alias.asname or alias.name
                    check_reference(name, node.lineno)
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.startswith("tensorflow."):
                canonical_module = "tf." + node.module[len("tensorflow."):]
                check_canonical_reference(canonical_module, node.lineno)
            elif node.module == "tensorflow":
                for alias in node.names:
                    if alias.name != "*":
                        check_canonical_reference(f"tf.{alias.name}", node.lineno)
        elif isinstance(node, ast.Attribute):
            check_reference(_dotted_name(node), node.lineno)
    return sorted(findings)


def _tensorflow_rewrite_findings(tree):
    spec = tensorflow_rewrite_spec()
    tensorflow = _tensorflow_module()
    if spec is None or tensorflow is None:
        return []

    aliases = _tensorflow_import_aliases(tree)
    findings = set()

    def resolve_api(name):
        if not name.startswith("tf."):
            return _MISSING
        value = tensorflow
        for component in name[3:].split("."):
            resolved = inspect.getattr_static(value, component, _MISSING)
            if resolved is _MISSING:
                try:
                    resolved = getattr(value, component)
                except (AttributeError, ImportError):
                    return _MISSING
            value = resolved
        return value

    def symbol_needs_rewrite(old_name, new_name):
        return (
            resolve_api(old_name) is _MISSING
            and resolve_api(new_name) is not _MISSING
        )

    def keyword_needs_rewrite(function_name, old_name, new_name):
        function = resolve_api(function_name)
        if function is _MISSING:
            return False
        try:
            parameters = inspect.signature(function).parameters
        except (TypeError, ValueError):
            return False
        return old_name not in parameters and new_name in parameters

    def canonical_name(node):
        name = _dotted_name(node)
        root, separator, suffix = name.partition(".")
        if root not in aliases:
            return ""
        return aliases[root] + (f".{suffix}" if separator else "")

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            name = canonical_name(node)
            replacement = spec.symbol_renames.get(name)
            if replacement and symbol_needs_rewrite(name, replacement):
                findings.add((
                    node.lineno,
                    name,
                    f"rewrite to {replacement}",
                ))
        elif isinstance(node, ast.Call):
            function_name = canonical_name(node.func)
            renamed_keywords = spec.function_keyword_renames.get(function_name, {})
            for keyword in node.keywords:
                replacement = renamed_keywords.get(keyword.arg)
                if replacement and keyword_needs_rewrite(
                    function_name, keyword.arg, replacement,
                ):
                    findings.add((
                        node.lineno,
                        f"{function_name}({keyword.arg}=...)",
                        f"rewrite keyword to {replacement}",
                    ))

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("tensorflow."):
                    root = alias.asname or "tensorflow"
                    name = canonical_name(ast.parse(root, mode="eval").body)
                    if not alias.asname:
                        name += "." + alias.name[len("tensorflow."):]
                    replacement = spec.symbol_renames.get(name)
                    if replacement and symbol_needs_rewrite(name, replacement):
                        findings.add((
                            node.lineno,
                            name,
                            f"rewrite to {replacement}",
                        ))
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module == "tensorflow":
                prefix = "tf"
            elif node.module.startswith("tensorflow."):
                prefix = "tf." + node.module[len("tensorflow."):]
            else:
                continue
            for alias in node.names:
                name = f"{prefix}.{alias.name}"
                replacement = spec.symbol_renames.get(name)
                if (
                    alias.name != "*"
                    and replacement
                    and symbol_needs_rewrite(name, replacement)
                ):
                    findings.add((
                        node.lineno,
                        name,
                        f"rewrite to {replacement}",
                    ))

    return sorted(findings)


def _external_imports(tree, current_module):
    modules = {}
    members = []
    imported_symbols = {}

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                _import_module(alias.name)
                imported_name = alias.name if alias.asname else alias.name.split(".", 1)[0]
                if _is_physresearch_module(imported_name) or _is_standard_library_module(imported_name):
                    continue
                module = _import_module(imported_name)
                if module is not None:
                    modules[alias.asname or imported_name.split(".", 1)[0]] = module
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                try:
                    imported_name = importlib.util.resolve_name(
                        "." * node.level + (node.module or ""), current_module,
                    )
                except (ImportError, ValueError):
                    continue
            else:
                imported_name = node.module or ""
            if (
                not imported_name
                or _is_physresearch_module(imported_name)
                or _is_standard_library_module(imported_name)
            ):
                continue
            module = _import_module(imported_name)
            if module is None:
                continue
            for alias in node.names:
                if alias.name == "*":
                    try:
                        namespace = vars(module)
                    except TypeError:
                        continue
                    names = namespace.get("__all__", namespace.keys())
                    for name in names:
                        if name in namespace and not name.startswith("_"):
                            value = namespace[name]
                            members.append((node.lineno, f"{imported_name}.{name}", value))
                            imported_symbols[name] = value
                    continue
                value = _imported_member(module, alias.name)
                if value is not _MISSING:
                    imported_symbols[alias.asname or alias.name] = value
                    members.append((
                        node.lineno,
                        f"{imported_name}.{alias.name}",
                        value,
                    ))
                if isinstance(value, type(importlib)):
                    modules[alias.asname or alias.name] = value
    return modules, members, imported_symbols


def _resolve_reference(node, modules, imported_symbols=None):
    if isinstance(node, ast.Name):
        return modules.get(
            node.id,
            (imported_symbols or {}).get(node.id, _MISSING),
        )
    if isinstance(node, ast.Attribute):
        parent = _resolve_reference(node.value, modules, imported_symbols)
        if parent is _MISSING:
            return _MISSING
        deprecated_attrs = (
            vars(parent).get("_deprecated_attrs", {})
            if isinstance(parent, type(importlib)) and parent.__name__ == "torch"
            else {}
        )
        if node.attr in deprecated_attrs:
            replacement = deprecated_attrs[node.attr]
            return _DeprecatedAPI(
                "Deprecated PyTorch alias; use "
                f"{replacement.__module__}.{replacement.__name__}()"
            )
        return inspect.getattr_static(parent, node.attr, _MISSING)
    return _MISSING


def _deprecated_parameter_names(value):
    try:
        doc = inspect.getdoc(value) or ""
    except (TypeError, ValueError):
        return set()

    deprecated_names = set()
    lines = doc.splitlines()
    for index, line in enumerate(lines):
        if _DEPRECATED_TEXT.search(line) and _PARAMETER_WORD.search(line):
            deprecated_names.update(_DEPRECATED_PARAMETER.findall(line))
        parameter = _PARAMETER_DECLARATION.match(line)
        if not parameter:
            continue
        block = [line]
        for following in lines[index + 1:]:
            if _PARAMETER_DECLARATION.match(following):
                break
            if following.strip() and not following.startswith((" ", "\t")):
                break
            block.append(following)
        if _DEPRECATED_TEXT.search("\n".join(block)):
            deprecated_names.add(parameter.group(1))
    return deprecated_names


def _deprecation_reason(value):
    if isinstance(value, _DeprecatedAPI):
        return value.reason
    marker = inspect.getattr_static(value, "__deprecated__", None)
    if marker:
        return str(marker)
    if isinstance(value, (staticmethod, classmethod)):
        value = value.__func__
    try:
        doc = inspect.getdoc(value) or ""
    except (TypeError, ValueError):
        return None
    match = _DEPRECATED_DOC.search(doc)
    if match:
        return match.group(0).strip()

    match = re.search(
        r"(?im)^\s*(?:this|the)\s+(?:function|class|method|API)\b"
        r"[^\n]*\bis deprecated\b",
        doc,
    )
    if match:
        return match.group(0).strip()

    name = getattr(value, "__name__", None)
    if name:
        match = re.search(
            rf"(?im)^\s*`{{0,2}}(?:[\w.]+\.)?{re.escape(name)}"
            r"(?:\([^)]*\))?`{0,2}\s+is deprecated\b",
            doc,
        )
        if match:
            return match.group(0).strip()
    return None


def find_future_deprecation_references(source_path):
    source = source_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(source_path))
    modules, _, imported_symbols = _external_imports(
        tree, _package_name(source_path),
    )
    findings = set()

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        value = _resolve_reference(node.func, modules, imported_symbols)
        if value is _MISSING:
            continue
        deprecated_names = _deprecated_parameter_names(value)
        if not deprecated_names:
            continue
        for keyword in node.keywords:
            if keyword.arg in deprecated_names:
                findings.add((
                    keyword.lineno,
                    ast.unparse(node.func),
                    f"deprecated parameter {keyword.arg}",
                ))
        try:
            parameters = list(inspect.signature(value).parameters)
        except (TypeError, ValueError):
            continue
        for index, argument in enumerate(node.args):
            if index < len(parameters) and parameters[index] in deprecated_names:
                findings.add((
                    argument.lineno,
                    ast.unparse(node.func),
                    f"deprecated parameter {parameters[index]}",
                ))
    return sorted(findings)


def _scan_deprecated_references(source, current_module):
    tree = ast.parse(source)
    modules, imported_members, imported_symbols = _external_imports(
        tree, current_module,
    )
    findings = _tensorflow_deprecation_findings(tree)

    for lineno, name, value in imported_members:
        reason = _deprecation_reason(value)
        if reason:
            findings.append((lineno, name, reason))

    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute):
            continue
        value = _resolve_reference(node, modules, imported_symbols)
        if value is _MISSING:
            continue
        reason = _deprecation_reason(value)
        if reason:
            findings.append((
                node.lineno,
                ast.unparse(node),
                reason,
            ))
    return findings


def find_deprecated_references(source_path):
    source = source_path.read_text(encoding="utf-8")
    return _scan_deprecated_references(source, _package_name(source_path))


def scan_deprecated_references(source, current_module="physresearch.probe"):
    return _scan_deprecated_references(source, current_module)
