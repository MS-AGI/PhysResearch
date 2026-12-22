"""The code shown in each tutorial must be exactly the code in its example script."""
import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def code_lines(text):
    return [line.rstrip() for line in text.splitlines() if line.strip() and not line.startswith("# --- ")]


@pytest.mark.parametrize("doc,script", [
    ("docs/tutorial1.md", "examples/tutorial_heat_equation.py"),
    ("docs/tutorial2.md", "examples/tutorial_custom_pde.py"),
])
def test_tutorial_matches_script(doc, script):
    blocks = re.findall(r"^```python\n(.*?)^```", (ROOT / doc).read_text(encoding="utf-8"), re.M | re.S)
    source = (ROOT / script).read_text(encoding="utf-8")
    body = source.splitlines()[ast.parse(source).body[0].end_lineno:]  # skip the module docstring
    assert code_lines("".join(blocks)) == code_lines("\n".join(body))