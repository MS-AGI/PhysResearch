"""Fail when PhysResearch uses removed APIs with available dependency replacements."""

import ast

import pytest

from deprecated_api_finder import (
    SOURCE_ROOT,
    _tensorflow_rewrite_findings,
    tensorflow_rewrite_spec,
)


def test_library_does_not_use_removed_tensorflow_apis_with_replacements():
    if tensorflow_rewrite_spec() is None:
        pytest.skip("TensorFlow's API rewrite mappings are unavailable.")

    findings = []
    for source_path in sorted(SOURCE_ROOT.rglob("*.py")):
        tree = ast.parse(
            source_path.read_text(encoding="utf-8"),
            filename=str(source_path),
        )
        for lineno, reference, rewrite in _tensorflow_rewrite_findings(tree):
            findings.append(
                f"{source_path.relative_to(SOURCE_ROOT.parent)}:{lineno}: "
                f"{reference} ({rewrite})"
            )

    assert not findings, (
        "PhysResearch source uses TensorFlow APIs requiring rewrites:\n"
        + "\n".join(findings)
    )


def test_removed_tensorflow_api_rewrite_is_recognized():
    spec = tensorflow_rewrite_spec()
    if spec is None:
        pytest.skip("TensorFlow's API rewrite mappings are unavailable.")

    old_name = "tf.AUTO_REUSE"
    if old_name not in spec.symbol_renames:
        pytest.skip("This TensorFlow version no longer tracks tf.AUTO_REUSE.")

    tree = ast.parse(f"import tensorflow as tf\n{old_name}\n")
    findings = _tensorflow_rewrite_findings(tree)
    if not findings:
        pytest.skip("This TensorFlow version still exposes tf.AUTO_REUSE.")

    assert any(reference == old_name for _, reference, _ in findings)
