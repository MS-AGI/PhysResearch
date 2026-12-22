#!/usr/bin/env python3
"""Split test files into balanced shards (greedy longest-first by line count).

Usage: python .github/shard.py <partial|full> <num_shards>
Prints a GitHub Actions matrix as JSON on stdout and shard loads on stderr.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def build_matrix(mode: str, shard_count: int) -> tuple[dict[str, list[dict]], list[dict]]:
    if mode not in {"partial", "full"}:
        raise ValueError("mode must be 'partial' or 'full'")
    if shard_count < 1:
        raise ValueError("num_shards must be a positive integer")

    # These have dedicated jobs in scheduled_tests.yml (isolated solver stacks,
    # one PDE sweep per backend), so they never go into the general shards.
    excluded = {
        "test_pde_everything.py",
        "test_solver_adapters.py",
        "test_solver_setup.py",
    }
    files = sorted(
        path
        for path in Path("tests").rglob("*.py")
        if (path.name.startswith("test_") or path.name.endswith("_test.py"))
        and path.name not in excluded
        and "__pycache__" not in path.parts
        and path.stat().st_size > 0
    )
    if not files:
        raise ValueError("no nonempty pytest test files found under tests/")

    weights = {
        path: sum(1 for _ in path.open(encoding="utf-8", errors="ignore"))
        for path in files
    }
    shards = [{"files": [], "load": 0} for _ in range(min(shard_count, len(files)))]
    for path in sorted(files, key=lambda file: -weights[file]):
        shard = min(shards, key=lambda item: item["load"])
        shard["files"].append(path.as_posix())
        shard["load"] += weights[path]

    matrix = {
        "include": [
            {"shard": index + 1, "files": " ".join(sorted(shard["files"]))}
            for index, shard in enumerate(shards)
            if shard["files"]
        ]
    }
    return matrix, shards


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(f"usage: {Path(argv[0]).name} <partial|full> <num_shards>", file=sys.stderr)
        return 2
    try:
        matrix, shards = build_matrix(argv[1], int(argv[2]))
    except ValueError as exc:
        print(f"shard planning error: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(matrix))
    for index, shard in enumerate(shards, start=1):
        print(
            f"shard {index}: {shard['load']} lines, {len(shard['files'])} files",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))