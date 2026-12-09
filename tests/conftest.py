"""
tests/conftest.py

Makes `physai` importable directly from the repo's `src/` layout without
requiring `pip install -e .` first. Place this `tests/` directory as a
sibling of `src/` at the repo root (i.e. `<repo_root>/tests/conftest.py`,
`<repo_root>/src/physai/...`), or adjust SRC_DIR below to match your
layout.
"""

import os
import sys

# ---------------------------------------------------------------------------
# Windows console encoding safety net.
#
# On Windows, Python's stdout/stderr default to the console's active
# codepage (often cp1252 or similar, not UTF-8) unless overridden. If
# *anything* printed during a test run -- an assertion message, a
# traceback, an error string from torch/jax/tensorflow/paddle or any
# other dependency -- contains a character outside that codepage (a
# smart quote, an arrow, a non-ASCII minus sign, etc.), the print itself
# raises UnicodeEncodeError ("'charmap' codec can't encode..."), which
# can abort the run independent of whether the underlying test passed.
#
# This isn't something we can fix by only cleaning our own source text
# (see test_pde_everything.py's docstrings/comments, which were already
# made pure ASCII) -- the offending text can come from anywhere in the
# dependency stack at runtime. The general fix is to make the streams
# themselves tolerant: reconfigure stdout/stderr to UTF-8 with a
# non-raising error handler, once, before pytest starts collecting or
# printing anything. `errors="backslashreplace"` means an unprintable
# character shows up as an escape sequence (e.g. \u2014) instead of
# crashing the write -- you lose nothing you need to debug a failure,
# you just never lose the whole run to an encoding error.
#
# `.reconfigure()` is a plain method on Python's standard text streams
# (available since 3.7) and also works on pytest's own capture-replaced
# stdout/stderr objects; wrapped in try/except in case some other tool
# in the plugin chain has already swapped in a stream that doesn't
# support it, so this can never itself become a new failure mode.
# ---------------------------------------------------------------------------

if sys.platform == "win32":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="backslashreplace")
        except (AttributeError, ValueError):
            pass

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
_SRC_DIR = os.path.join(_REPO_ROOT, "src")

if os.path.isdir(_SRC_DIR) and _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

# Keep TensorFlow's startup logs readable without changing its device policy.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
