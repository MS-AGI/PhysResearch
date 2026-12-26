"""Build the homepage + MkDocs docs and push them to the gh-pages branch.

Run from the repository root:  python publish_pages.py
"""
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

with tempfile.TemporaryDirectory() as tmp:
    out = Path(tmp)
    subprocess.run([sys.executable, "-m", "mkdocs", "build", "-d", str(out / "docs")], check=True)

    # MkDocs turns docs/name.md into docs/name/, so fix those links in the published copy only.
    html = Path("index.html").read_text(encoding="utf-8")
    html = re.sub(r'href="docs/([\w-]+)\.md(#[^"]*)?"', r'href="docs/\1/\2"', html)
    (out / "index.html").write_text(html, encoding="utf-8")

    shutil.copytree("examples", out / "examples", ignore=shutil.ignore_patterns("__pycache__"))

    # -n: add .nojekyll, -o: keep no history, -p -f: force-push gh-pages
    subprocess.run([sys.executable, "-m", "ghp_import", "-n", "-o", "-p", "-f",
                    "-m", "Publish site", str(out)], check=True)
