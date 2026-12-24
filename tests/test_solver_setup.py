"""Tests for the optional solver dependency notice and explicit installer."""

from pathlib import Path

import pytest

from physresearch import solver_setup


def test_notice_config_preserves_other_preferences(monkeypatch, tmp_path):
    monkeypatch.setattr(solver_setup, "_CONFIG_DIR", tmp_path)
    monkeypatch.setattr(solver_setup, "_CONFIG_PATH", tmp_path / "config.json")
    solver_setup._save_config({"chat_enabled": True})

    solver_setup.set_solver_notice_enabled(False)
    config = solver_setup._load_config()
    assert config["chat_enabled"] is True
    assert config["solver_notice_enabled"] is False
    assert config["dedalus_notice_enabled"] is False

    solver_setup.reset_solver_notice()
    config = solver_setup._load_config()
    assert config == {"chat_enabled": True}


def test_environment_detection_and_real_optional_dependency_scan(monkeypatch):
    monkeypatch.setenv("CI", "1")
    assert solver_setup.is_noninteractive_environment()
    monkeypatch.delenv("CI")
    monkeypatch.setenv("PHYSRESEARCH_NO_PROMPT", "yes")
    assert solver_setup.is_noninteractive_environment()

    missing = solver_setup.missing_solver_dependencies()
    assert set(missing) <= {"Dedalus", "FiPy", "classic FEniCS", "FEniCSx", "Meep", "CuPy"}
    assert isinstance(solver_setup.is_dedalus_installed(), bool)


def test_notice_is_silent_when_disabled_or_quiet(monkeypatch, capsys):
    monkeypatch.setattr(solver_setup, "missing_solver_dependencies", lambda: ["FiPy"])
    monkeypatch.setattr(solver_setup, "_load_config", lambda: {"solver_notice_enabled": False})
    solver_setup.notify_solver_status()
    assert capsys.readouterr().err == ""

    monkeypatch.setattr(solver_setup, "_load_config", lambda: {})
    monkeypatch.setattr(solver_setup, "is_noninteractive_environment", lambda: True)
    solver_setup.notify_solver_status(quiet=True)
    assert capsys.readouterr().err == ""


def test_installer_requires_confirmation_and_runs_only_after_yes(monkeypatch, tmp_path):
    installer = tmp_path / "installer.cmd"
    installer.write_text("exit 0")
    monkeypatch.setattr(solver_setup, "_INSTALLER_PATH", installer)
    monkeypatch.setattr(solver_setup, "is_noninteractive_environment", lambda: True)
    assert solver_setup.install_solver_dependencies(confirm=True) == -1

    calls = []
    monkeypatch.setattr(solver_setup, "is_noninteractive_environment", lambda: False)
    monkeypatch.setattr("builtins.input", lambda _prompt: "yes")
    monkeypatch.setattr(solver_setup.subprocess, "run", lambda command, **kwargs: calls.append(command) or type("Result", (), {"returncode": 7})())
    monkeypatch.setattr(solver_setup.os, "name", "posix")
    assert solver_setup.install_solver_dependencies(confirm=True) == 7
    assert calls == [["bash", str(installer)]]


def test_missing_installer_returns_minus_one(monkeypatch, tmp_path):
    monkeypatch.setattr(solver_setup, "_INSTALLER_PATH", Path(tmp_path) / "missing.cmd")
    assert solver_setup.install_solver_dependencies(confirm=False) == -1
