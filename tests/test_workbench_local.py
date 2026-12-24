"""Tests for the local Jupyter runtime command."""

import os
import socket
import subprocess
import sys

import pytest

from physresearch import workbench_local


def test_origin_pattern_escapes_and_combines_origins():
    pattern = workbench_local._origin_pattern(["https://example.org", "http://localhost:3000"])
    assert "https://example\\.org" in pattern
    assert "|" in pattern


def test_free_port_uses_requested_port_when_available():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    assert workbench_local._free_port(port) == port


def test_workbench_app_initializes_real_jupyter_server(tmp_path):
    pytest.importorskip("jupyter_server")
    env = os.environ.copy()
    env["JUPYTER_RUNTIME_DIR"] = str(tmp_path)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from physresearch.workbench_local import build_app; "
            "app = build_app(port=0, origins=['https://example.org'], "
            "token='test-token', open_browser=False); "
            "assert app is not None; print('JUPYTER_APP_READY')",
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "JUPYTER_APP_READY" in result.stdout


def test_main_reports_missing_optional_dependencies(monkeypatch, capsys):
    monkeypatch.setattr(workbench_local, "_missing_deps", lambda: ["ipykernel"])
    with pytest.raises(SystemExit) as exc:
        workbench_local.main([])
    assert "Missing dependency: ipykernel" in str(exc.value)
    assert "workbench-local" in str(exc.value)
    assert capsys.readouterr().err == ""
