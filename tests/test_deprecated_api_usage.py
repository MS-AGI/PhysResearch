"""Fail when PhysResearch references currently deprecated dependency APIs."""

import ast
import inspect
import json
import os
import subprocess
import sys
import textwrap

import pytest

from deprecated_api_finder import (
    SOURCE_ROOT,
    _deprecation_reason,
    _resolve_reference,
    scan_deprecated_references,
    _tensorflow_deprecation_findings,
    _tensorflow_deprecation_map,
    find_deprecated_references,
)


_SOURCE_FILES = tuple(sorted(SOURCE_ROOT.rglob("*.py")))


def _find_deprecated_references_isolated(source_path):
    """Scan a native-backend-heavy module without risking pytest's process."""
    code = textwrap.dedent("""
        import json
        import sys
        from pathlib import Path

        sys.path.insert(0, sys.argv[1])
        sys.path.insert(0, sys.argv[2])
        from deprecated_api_finder import find_deprecated_references

        result = find_deprecated_references(Path(sys.argv[3]))
        print("PHYSRESEARCH_DEPRECATION_SCAN=" + json.dumps(result), flush=True)
    """)
    tests_dir = str(SOURCE_ROOT.parents[1] / "tests")
    source_dir = str(SOURCE_ROOT.parent)
    child_env = os.environ.copy()
    for key in tuple(child_env):
        if key.startswith(("PMI_", "PMIX_", "OMPI_")):
            child_env.pop(key)
    try:
        result = subprocess.run(
            [sys.executable, "-c", code, tests_dir, source_dir, str(source_path)],
            capture_output=True,
            text=True,
            timeout=180,
            env=child_env,
        )
    except subprocess.TimeoutExpired as exc:
        pytest.fail(f"Deprecated API scan timed out for {source_path}: {exc}")

    if result.returncode != 0:
        pytest.fail(
            f"Isolated deprecated API scan failed for {source_path} "
            f"(exit code {result.returncode}):\n"
            f"{result.stdout[-2000:]}\n{result.stderr[-2000:]}"
        )
    marker = "PHYSRESEARCH_DEPRECATION_SCAN="
    output = next(
        (line[len(marker):] for line in reversed(result.stdout.splitlines())
         if line.startswith(marker)),
        None,
    )
    assert output is not None, (
        f"Isolated deprecated API scan produced no result for {source_path}:\n"
        f"{result.stdout[-2000:]}\n{result.stderr[-2000:]}"
    )
    return json.loads(output)


@pytest.mark.parametrize(
    "source_path",
    _SOURCE_FILES,
    ids=[str(path.relative_to(SOURCE_ROOT.parent)) for path in _SOURCE_FILES],
)
def test_library_does_not_reference_deprecated_dependency_apis(source_path):
    # solver.py references multiple optional native backends. Keep their API
    # introspection from taking down pytest if a backend's native import aborts.
    if source_path == SOURCE_ROOT / "solvers" / "solver.py":
        source_findings = _find_deprecated_references_isolated(source_path)
    else:
        source_findings = find_deprecated_references(source_path)
    findings = [
        f"{source_path.relative_to(SOURCE_ROOT.parent)}:{lineno}: "
        f"{reference} ({reason})"
        for lineno, reference, reason in source_findings
    ]
    assert not findings, (
        "PhysResearch source references deprecated dependency APIs:\n"
        + "\n".join(findings)
    )


def test_deprecation_reason_recognizes_explicit_object_markers():
    class DeprecatedApi:
        """[*Deprecated*] Use the replacement API instead."""

    assert _deprecation_reason(DeprecatedApi) == "[*Deprecated*]"


def test_deprecation_reason_ignores_deprecated_argument_notes():
    def api():
        """Runs an operation. Deprecated: SOME ARGUMENTS ARE DEPRECATED."""

    assert _deprecation_reason(api) is None


def test_torch_deprecated_alias_registry_is_consulted():
    torch = pytest.importorskip("torch", reason="PyTorch-specific check")
    deprecated_attrs = vars(torch).get("_deprecated_attrs", {})
    if not deprecated_attrs:
        pytest.skip("This PyTorch version exposes no deprecated top-level aliases.")

    name = next(iter(deprecated_attrs))
    reference = ast.parse(f"torch.{name}", mode="eval").body
    value = _resolve_reference(reference, {"torch": torch})

    assert _deprecation_reason(value)


def test_tensorflow_deprecation_registry_is_consulted():
    deprecations = _tensorflow_deprecation_map()
    if not deprecations:
        pytest.skip("TensorFlow is not installed.")
    if "tf.contrib" not in deprecations:
        pytest.skip("This TensorFlow version no longer tracks tf.contrib.")

    tree = ast.parse("import tensorflow as tf\ntf.contrib.example()\n")
    assert _tensorflow_deprecation_findings(tree)


def test_matplotlib_cm_get_cmap_deprecation_is_detected_through_pyplot_alias():
    import matplotlib.cm as cm

    api = inspect.getattr_static(cm, "get_cmap", None)
    if api is None or not _deprecation_reason(api):
        pytest.skip("This Matplotlib version no longer marks cm.get_cmap deprecated.")

    findings = scan_deprecated_references(
        'import matplotlib.pyplot as plt\nplt.cm.get_cmap("viridis")\n'
    )
    assert any("get_cmap" in reference for _, reference, _ in findings)


def test_torch_api_deprecation_docstrings_are_detected():
    pytest.importorskip("torch", reason="PyTorch-specific check")
    import torch.cuda.amp as amp

    api = inspect.getattr_static(amp, "GradScaler", None)
    if api is None or not _deprecation_reason(api):
        pytest.skip("This PyTorch version no longer marks cuda.amp.GradScaler deprecated.")

    findings = scan_deprecated_references(
        "import torch.cuda.amp as amp\namp.GradScaler\n"
    )
    assert any("GradScaler" in reference for _, reference, _ in findings)
