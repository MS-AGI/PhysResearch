"""
First-run notice for an install with no backend, solver or Workbench runtime.

pip cannot run code or ask questions while installing a wheel, so this runs on
the first ``import physresearch``. It never installs anything without a typed yes.
"""
from __future__ import annotations

import importlib.util
import shlex
import subprocess
import sys

from .solver_setup import (
    _SOLVER_IMPORTS, _env_bool, _load_config, _save_config,
    install_solver_dependencies, is_noninteractive_environment, should_notify,
)

_NOTICE_ENV = "PHYSRESEARCH_NO_SETUP_NOTICE"
_CONFIG_KEY = "setup_notice_enabled"

# choice -> (import names, pip requirements; keep in step with pyproject.toml)
_BACKENDS = {
    "torch": (("torch",), ["torch>=2.8.0"]),
    "jax": (("jax",), ["jax>=0.4.0", "flax>=0.6.0", "optax>=0.2.0"]),
    "tensorflow": (("tensorflow",), ["tensorflow>=2.15.0", "tensorflow-probability>=0.23.0"]),
    "paddle": (("paddle",), ["paddlepaddle>=2.6.0"]),
}
_WORKBENCH = (("jupyter_server", "ipykernel"), ["jupyter_server>=2.0", "ipykernel>=6.0"])


def _has(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def _nothing_installed() -> bool:
    backend = any(_has(mods[0]) for mods, _ in _BACKENDS.values())
    solver = any(_has(m) for m in _SOLVER_IMPORTS.values())
    workbench = all(_has(m) for m in _WORKBENCH[0])
    return not (backend or solver or workbench)


_MESSAGE = (
    "[PhysResearch] No backend, solver or Workbench runtime is installed. "
    "Choose at least one:\n"
    '    backend   : pip install "physresearch[torch]"   (or jax / tensorflow / paddle)\n'
    "    solver    : python -m physresearch.solver_setup\n"
    '    workbench : pip install "physresearch[workbench-local]"\n'
    f"    (silence with {_NOTICE_ENV}=1)"
)


def _pip_install(requirements: list) -> None:
    command = [sys.executable, "-m", "pip", "install", *requirements]
    print("[PhysResearch] Command: " + shlex.join(command))
    if input("Run it now? [y/n]: ").strip().lower() not in ("y", "yes"):
        print("[PhysResearch] Skipped.")
        return
    if subprocess.run(command).returncode != 0:
        print("[PhysResearch] pip reported an error; nothing else was changed.")
    else:
        print("[PhysResearch] Installed. Restart Python before using it.")


def _prompt() -> None:
    print(_MESSAGE)
    choice = input(
        "Set up now? 1=backend 2=solver 3=workbench "
        "(e.g. 1,3; Enter=later; never=stop asking): "
    ).strip().lower()
    if choice == "never":
        cfg = _load_config()
        cfg[_CONFIG_KEY] = False
        _save_config(cfg)
        return
    picks = {c.strip() for c in choice.split(",")}
    if "1" in picks:
        name = input(f"Which backend? {'/'.join(_BACKENDS)}: ").strip().lower()
        if name in _BACKENDS:
            _pip_install(_BACKENDS[name][1])
        else:
            print("[PhysResearch] Unknown backend; skipped.")
    if "3" in picks:
        _pip_install(_WORKBENCH[1])
    if "2" in picks:
        install_solver_dependencies()  # asks for its own confirmation


def notify_setup_status() -> bool:
    """Return True if this notice applied (so other import notices can wait)."""
    try:
        if _env_bool(_NOTICE_ENV) or not _nothing_installed():
            return False
        if _load_config().get(_CONFIG_KEY) is False or not should_notify():
            return False
        if is_noninteractive_environment():  # notebook or verbose: print only
            print(_MESSAGE, file=sys.stderr)
        else:
            _prompt()
        return True
    except (Exception, KeyboardInterrupt):
        return True  # must never break `import physresearch`