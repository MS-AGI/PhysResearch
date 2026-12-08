"""Run one workload and persist its status and log, including on timeout."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: Path, value: dict[str, Any]) -> None:
    temporary_path = path.with_suffix(".tmp")
    temporary_path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary_path, path)


def _stop_process(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def run_workload(
    workload_id: str,
    name: str,
    command: list[str],
    result_dir: Path,
    timeout_seconds: int,
) -> int:
    result_dir.mkdir(parents=True, exist_ok=True)
    result_path = result_dir / f"{workload_id}.json"
    log_path = result_dir / f"{workload_id}.log"
    started_at = _timestamp()
    started = time.monotonic()
    record: dict[str, Any] = {
        "id": workload_id,
        "name": name,
        "status": "running",
        "command": command,
        "started_at": started_at,
        "log": log_path.name,
    }
    _write_json(result_path, record)

    status = "failed"
    return_code: Optional[int] = None
    error: Optional[str] = None
    try:
        with log_path.open("w", encoding="utf-8") as log_file:
            environment = os.environ.copy()
            environment["PYTHONUNBUFFERED"] = "1"
            process = subprocess.Popen(
                command,
                cwd=Path(__file__).resolve().parents[1],
                env=environment,
                stdout=log_file,
                stderr=subprocess.STDOUT,
            )
            try:
                return_code = process.wait(timeout=timeout_seconds)
                status = "passed" if return_code == 0 else "failed"
            except subprocess.TimeoutExpired:
                _stop_process(process)
                return_code = process.returncode
                status = "timed_out"
                log_file.write(
                    f"\nWorkload exceeded its {timeout_seconds}-second time limit.\n"
                )
            except KeyboardInterrupt:
                _stop_process(process)
                return_code = process.returncode
                status = "interrupted"
                log_file.write("\nWorkload was interrupted.\n")
    except OSError as exc:
        error = str(exc)
        status = "failed"

    record.update(
        {
            "status": status,
            "return_code": return_code,
            "error": error,
            "duration_seconds": round(time.monotonic() - started, 3),
            "finished_at": _timestamp(),
        }
    )
    _write_json(result_path, record)
    print(
        f"{workload_id}: {status}; "
        f"duration={record['duration_seconds']}s; log={log_path}"
    )
    return 130 if status == "interrupted" else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id", required=True, dest="workload_id")
    parser.add_argument("--name", required=True)
    parser.add_argument("--result-dir", type=Path, default=Path("benchmark-results"))
    parser.add_argument("--timeout-seconds", type=int, default=18000)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("provide a command to run after --")
    if args.timeout_seconds < 1:
        parser.error("--timeout-seconds must be positive")

    result_dir = args.result_dir
    if not result_dir.is_absolute():
        result_dir = Path(__file__).resolve().parents[1] / result_dir
    return run_workload(
        args.workload_id,
        args.name,
        command,
        result_dir,
        args.timeout_seconds,
    )


if __name__ == "__main__":
    raise SystemExit(main())
