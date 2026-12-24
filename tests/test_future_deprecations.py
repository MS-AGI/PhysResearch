"""Fail on future-deprecation warnings and explicitly deprecated call arguments."""

import json
import os
from pathlib import Path
import subprocess
import sys

from deprecated_api_finder import (
    SOURCE_ROOT,
    _deprecated_parameter_names,
    find_future_deprecation_references,
)


def test_library_does_not_pass_deprecated_dependency_parameters():
    findings = []
    for source_path in sorted(SOURCE_ROOT.rglob("*.py")):
        for lineno, reference, reason in find_future_deprecation_references(source_path):
            findings.append(
                f"{source_path.relative_to(SOURCE_ROOT.parent)}:{lineno}: "
                f"{reference} ({reason})"
            )

    assert not findings, (
        "PhysResearch source passes deprecated dependency parameters:\n"
        + "\n".join(findings)
    )


def test_importing_physresearch_emits_no_future_deprecation_warnings():
    source_root = str(SOURCE_ROOT)
    script = f"""
import json
from pathlib import Path
import warnings

source_root = Path({source_root!r}).resolve()
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always", FutureWarning)
    warnings.simplefilter("always", PendingDeprecationWarning)
    import physresearch

findings = []
for warning in caught:
    if not issubclass(warning.category, (FutureWarning, PendingDeprecationWarning)):
        continue
    filename = Path(warning.filename).resolve()
    try:
        filename.relative_to(source_root)
    except ValueError:
        continue
    findings.append(
        f"{{filename}}:{{warning.lineno}}: "
        f"{{warning.category.__name__}}: {{warning.message}}"
    )
print(json.dumps(findings))
"""
    environment = os.environ.copy()
    source_directory = str(SOURCE_ROOT.parent)
    environment["PYTHONPATH"] = os.pathsep.join(
        filter(None, (source_directory, environment.get("PYTHONPATH")))
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=SOURCE_ROOT.parent.parent,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    findings = json.loads(result.stdout.splitlines()[-1])

    assert not findings, (
        "Importing PhysResearch emitted future-deprecation warnings from its source:\n"
        + "\n".join(findings)
    )


def test_future_deprecation_parameter_docs_are_recognized():
    def dependency_api(value, interpolation=None):
        """Parameters
        ----------
        interpolation : str
            Deprecated name; use ``method`` instead.
        """

    assert _deprecated_parameter_names(dependency_api) == {"interpolation"}
