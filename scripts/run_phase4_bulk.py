#!/usr/bin/env python3
"""Run the resumable Phase 4 projector over the approved pair queue."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--orbits", help="comma-separated orbit numbers")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--keep-work", action="store_true")
    return parser.parse_args()


def key(row: dict[str, str]) -> str:
    return f"{row['methane_rdr_pid']}__{row['rgb_rdr_pid']}"


def load_statuses(status_dir: Path) -> dict[str, dict[str, object]]:
    statuses: dict[str, dict[str, object]] = {}
    if status_dir.exists():
        for path in status_dir.glob("*.json"):
            try:
                value = json.loads(path.read_text(encoding="utf-8"))
                statuses[str(value["pair"])] = value
            except (OSError, ValueError, KeyError):
                continue
    return statuses


def write_summary(project: Path, rows: list[dict[str, str]]) -> dict[str, object]:
    statuses = load_statuses(project / "data" / "phase4" / "status")
    counts: dict[str, int] = {}
    completed: list[dict[str, object]] = []
    for row in rows:
        pair = key(row)
        state = statuses.get(pair, {"status": "pending"})
        status = str(state.get("status", "unknown"))
        counts[status] = counts.get(status, 0) + 1
        if pair in statuses:
            completed.append(statuses[pair])
    summary = {
        "schema": "jovis-phase4-summary/1",
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "queue_size": len(rows),
        "counts": counts,
        "terminal_pairs": len(completed),
    }
    output = project / "phase4_summary.json"
    output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    csv_output = project / "phase4_projection_qc.csv"
    fields = [
        "pair",
        "orbit",
        "status",
        "duration_seconds",
        "overlap_pixels",
        "overlap_fraction_of_methane",
        "overlap_fraction_of_rgb",
        "estimated_shift_magnitude_pixels",
        "ecc_shift_magnitude_pixels",
        "overlap_product",
        "error",
    ]
    with csv_output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            pair = key(row)
            state = statuses.get(pair, {"pair": pair, "status": "pending"})
            geometry = state.get("geometry", {})
            writer.writerow(
                {
                    "pair": pair,
                    "orbit": row["orbit"],
                    "status": state.get("status", "pending"),
                    "duration_seconds": state.get("duration_seconds", ""),
                    "overlap_pixels": geometry.get("overlap_pixels", ""),
                    "overlap_fraction_of_methane": geometry.get(
                        "overlap_fraction_of_methane", ""
                    ),
                    "overlap_fraction_of_rgb": geometry.get(
                        "overlap_fraction_of_rgb", ""
                    ),
                    "estimated_shift_magnitude_pixels": geometry.get(
                        "estimated_shift_magnitude_pixels", ""
                    ),
                    "ecc_shift_magnitude_pixels": geometry.get(
                        "ecc_shift_magnitude_pixels", ""
                    ),
                    "overlap_product": geometry.get("overlap_product", ""),
                    "error": state.get("error", ""),
                }
            )
    print(json.dumps(summary, indent=2))
    return summary


def main() -> int:
    args = parse_args()
    project = args.project.resolve()
    with (project / "phase3b_training_candidates.csv").open(
        newline="", encoding="utf-8-sig"
    ) as handle:
        rows = list(csv.DictReader(handle))
    rows.sort(key=lambda row: (int(row["orbit"]), row["methane_rdr_pid"]))
    allowed_orbits = None
    if args.orbits:
        allowed_orbits = {int(value) for value in args.orbits.split(",")}
        rows = [row for row in rows if int(row["orbit"]) in allowed_orbits]

    all_queue_rows: list[dict[str, str]]
    with (project / "phase3b_training_candidates.csv").open(
        newline="", encoding="utf-8-sig"
    ) as handle:
        all_queue_rows = list(csv.DictReader(handle))
    statuses = load_statuses(project / "data" / "phase4" / "status")
    selected: list[dict[str, str]] = []
    for row in rows:
        state = statuses.get(key(row), {}).get("status")
        if state in {"pass", "review"}:
            continue
        if state == "failed" and not args.retry_failed:
            continue
        selected.append(row)
    if args.limit is not None:
        selected = selected[: args.limit]

    print(f"selected={len(selected)} queue={len(rows)}")
    failures = 0
    for index, row in enumerate(selected, start=1):
        print(
            f"[{index}/{len(selected)}] orbit={row['orbit']} "
            f"methane={row['methane_rdr_pid']} rgb={row['rgb_rdr_pid']}",
            flush=True,
        )
        command = [
            sys.executable,
            str(project / "scripts" / "process_phase4_pair.py"),
            "--project",
            str(project),
            "--pair",
            row["methane_rdr_pid"],
            "--workers",
            str(args.workers),
        ]
        if args.keep_work:
            command.append("--keep-work")
        completed = subprocess.run(command)
        if completed.returncode != 0:
            failures += 1
        write_summary(project, all_queue_rows)

    write_summary(project, all_queue_rows)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
