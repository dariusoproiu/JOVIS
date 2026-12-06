#!/usr/bin/env python3
"""Process one staged non-primary RGB/methane pair with the Phase 4 pipeline."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--methane", required=True)
    parser.add_argument("--rgb", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--keep-work", action="store_true")
    return parser.parse_args()


def md5_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_processor(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("jovis_phase4_processor", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load processor from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_candidate(project: Path, methane: str, rgb: str) -> dict[str, str]:
    path = project / "phase4_alternate_rgb_candidates.csv"
    with path.open(newline="", encoding="utf-8-sig") as handle:
        matches = [
            row
            for row in csv.DictReader(handle)
            if row["methane_rdr_pid"] == methane and row["rgb_rdr_pid"] == rgb
        ]
    if len(matches) != 1:
        raise RuntimeError(f"expected one official candidate, found {len(matches)}")
    candidate = matches[0]
    if candidate["is_current_nearest_primary"].lower() == "true":
        raise RuntimeError("alternate wrapper cannot be used for the primary RGB pair")
    return candidate


def validate_stage(project: Path, methane: str, rgb: str) -> dict[str, object]:
    root = project / "data" / "phase4b" / "alternate_sources"
    path = root / f"{methane}__{rgb}.json"
    if not path.is_file():
        raise RuntimeError(f"alternate source has not been staged: {path}")
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("status") != "raw_qc_pass":
        raise RuntimeError(f"alternate source QC is {record.get('status')}")
    if record.get("methane_rdr_pid") != methane or record.get("rgb_rdr_pid") != rgb:
        raise RuntimeError("staging record identity mismatch")
    image = project / str(record["image_path"])
    label = project / str(record["label_path"])
    if not image.is_file() or not label.is_file():
        raise RuntimeError("staged label or image is missing")
    if image.stat().st_size != int(record["expected_image_bytes"]):
        raise RuntimeError("staged image byte size changed")
    if md5_file(image) != record["expected_image_md5"]:
        raise RuntimeError("staged image MD5 changed")
    if md5_file(label) != record["expected_label_md5"]:
        raise RuntimeError("staged label MD5 changed")
    return record


def main() -> int:
    args = parse_args()
    project = args.project.resolve()
    candidate = validate_candidate(project, args.methane, args.rgb)
    stage = validate_stage(project, args.methane, args.rgb)
    processor = load_processor(project / "scripts" / "process_phase4_pair.py")
    original_read_pair = processor.read_pair

    def read_alternate(project_path: Path, methane_pid: str) -> dict[str, str]:
        row = original_read_pair(project_path, methane_pid)
        row["rgb_rdr_pid"] = args.rgb
        row["rgb_rdr_label_url"] = str(stage["rgb_label_url"])
        row["rgb_path"] = str(stage["image_path"])
        row["computed_gap_s"] = candidate["gap_s"]
        row["raw_qc_status"] = "raw_qc_pass"
        return row

    processor.read_pair = read_alternate
    delegated = [
        str(project / "scripts" / "process_phase4_pair.py"),
        "--project",
        str(project),
        "--pair",
        args.methane,
        "--workers",
        str(args.workers),
    ]
    if args.force:
        delegated.append("--force")
    if args.keep_work:
        delegated.append("--keep-work")
    previous = sys.argv
    try:
        sys.argv = delegated
        return int(processor.main())
    finally:
        sys.argv = previous


if __name__ == "__main__":
    raise SystemExit(main())
