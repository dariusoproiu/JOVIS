#!/usr/bin/env python3
"""Recover terminal Phase 4 pairs created before product retention was enabled.

The script is dry-run by default and refuses to execute while the primary
Phase 4A queue contains pending/running pairs.  With ``--execute`` it invokes
the existing single-pair processor with ``--force`` only for pass/review
records whose compact four-band GeoTIFF is missing.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="allow execution before Phase 4A is terminal (normally unsafe)",
    )
    return parser.parse_args()


def pair_key(row: dict[str, str]) -> str:
    return f"{row['methane_rdr_pid']}__{row['rgb_rdr_pid']}"


def read_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    args = parse_args()
    project = args.project.resolve()
    summary_path = project / "phase4_summary.json"
    summary = read_json(summary_path)
    counts = dict(summary.get("counts", {}))
    nonterminal = int(counts.get("pending", 0)) + int(counts.get("running", 0))

    with (project / "phase3b_training_candidates.csv").open(
        newline="", encoding="utf-8-sig"
    ) as handle:
        rows = list(csv.DictReader(handle))
    rows.sort(key=lambda row: (int(row["orbit"]), row["methane_rdr_pid"]))

    status_dir = project / "data" / "phase4" / "status"
    products_dir = project / "data" / "phase4" / "products"
    missing: list[dict[str, str]] = []
    for row in rows:
        key = pair_key(row)
        status_path = status_dir / f"{key}.json"
        if not status_path.exists():
            continue
        status = read_json(status_path)
        if status.get("status") not in {"pass", "review"}:
            continue
        product = products_dir / key / "observed_rgb_methane.tif"
        if not product.is_file() or product.stat().st_size == 0:
            missing.append(row)

    if args.limit is not None:
        missing = missing[: args.limit]
    inventory = {
        "schema": "jovis-phase4b-missing-products/1",
        "phase4a_nonterminal": nonterminal,
        "missing_terminal_products": len(missing),
        "pairs": [pair_key(row) for row in missing],
        "execute": args.execute,
    }
    print(json.dumps(inventory, indent=2), flush=True)
    if not args.execute:
        return 0
    if nonterminal and not args.allow_incomplete:
        raise RuntimeError(
            f"Phase 4A still has {nonterminal} nonterminal pairs; refusing recovery"
        )

    failures = 0
    for index, row in enumerate(missing, start=1):
        key = pair_key(row)
        print(f"[{index}/{len(missing)}] recover {key}", flush=True)
        command = [
            sys.executable,
            str(project / "scripts" / "process_phase4_pair.py"),
            "--project",
            str(project),
            "--pair",
            row["methane_rdr_pid"],
            "--workers",
            str(args.workers),
            "--force",
        ]
        completed = subprocess.run(command)
        if completed.returncode != 0:
            failures += 1
    print(
        json.dumps(
            {
                "attempted": len(missing),
                "succeeded": len(missing) - failures,
                "failed": failures,
            },
            indent=2,
        )
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
