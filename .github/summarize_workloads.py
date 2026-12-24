"""Write a workflow summary from the per-workload result artifacts."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any


RESULT_PREFIX = "PHYSRESEARCH_RESULT "


def read_metrics(result_dir: Path, record: dict[str, Any]) -> dict[str, Any] | None:
    """Last ``PHYSRESEARCH_RESULT {...}`` line in the workload log, if the workload printed one."""
    log_name = record.get("log")
    if not isinstance(log_name, str):
        return None
    log_path = result_dir / log_name
    if not log_path.exists():
        return None
    found = None
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith(RESULT_PREFIX):
            try:
                found = json.loads(line[len(RESULT_PREFIX):])
            except json.JSONDecodeError:
                continue
    return found


def fmt(value: Any) -> str:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
        return "—"
    return f"{value:.3e}"


def fmt_extra(metrics: dict[str, Any]) -> str:
    extras = [f"{key}={fmt(value)}" for key, value in metrics.items() if key not in ("loss", "rel_err")]
    return ", ".join(extras) if extras else "—"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--title", required=True)
    parser.add_argument("--expected", required=True)
    parser.add_argument("--result-dir", type=Path, default=Path("run-results"))
    args = parser.parse_args()

    expected_ids = [item for item in args.expected.split(",") if item]
    results: dict[str, dict[str, Any]] = {}
    if args.result_dir.exists():
        for result_path in args.result_dir.glob("*.json"):
            record = json.loads(result_path.read_text(encoding="utf-8"))
            if isinstance(record, dict) and isinstance(record.get("id"), str):
                results[record["id"]] = record

    lines = [
        f"## {args.title}",
        "",
        "| Workload | Status | Runtime | Final loss | Rel. error | Other |",
        "| --- | --- | ---: | ---: | ---: | --- |",
    ]
    for workload_id in expected_ids:
        record = results.get(workload_id)
        if record is None:
            lines.append(
                f"| `{workload_id}` | missing result artifact (setup failure or runner interruption) | — | — | — | — |"
            )
            continue
        name = str(record.get("name", workload_id)).replace("|", "\\|")
        status = str(record.get("status", "unknown"))
        if status == "running":
            status = "incomplete (left running; likely hard cancellation)"
        elif status == "failed" and record.get("return_code") is not None:
            status = f"failed (exit {record['return_code']})"
        if record.get("error"):
            status = f"{status}: {record['error']}"
        duration = record.get("duration_seconds")
        runtime = f"{duration}s" if isinstance(duration, (int, float)) else "—"
        metrics = read_metrics(args.result_dir, record) or {}
        lines.append(
            f"| {name} | {status} | {runtime} | {fmt(metrics.get('loss'))} | "
            f"{fmt(metrics.get('rel_err'))} | {fmt_extra(metrics)} |"
        )

    run_url = os.environ.get("RUN_URL")
    lines.extend(
        [
            "",
            "Final loss is the last total training loss; Rel. error is the relative L2 error against an "
            "exact or reference solution (— where the example has none). Targets: loss <= 1e-6, "
            "error <= 1e-3.",
            "",
            "Logs and per-workload result records are attached as workflow artifacts.",
        ]
    )
    if run_url:
        lines.append(f"[Open this workflow run]({run_url})")
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    text = "\n".join(lines) + "\n"
    if summary_path:
        with Path(summary_path).open("a", encoding="utf-8") as summary_file:
            summary_file.write(text)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())