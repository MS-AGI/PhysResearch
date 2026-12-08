"""Write a workflow summary from the per-workload result artifacts."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any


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
        "| Workload | Status | Runtime |",
        "| --- | --- | ---: |",
    ]
    for workload_id in expected_ids:
        record = results.get(workload_id)
        if record is None:
            lines.append(
                f"| `{workload_id}` | missing result artifact (setup failure or runner interruption) | — |"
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
        lines.append(f"| {name} | {status} | {runtime} |")

    run_url = os.environ.get("RUN_URL")
    lines.extend(
        [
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
