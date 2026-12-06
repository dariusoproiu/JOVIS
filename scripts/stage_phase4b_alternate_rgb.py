#!/usr/bin/env python3
"""Download and validate one official alternate RGB product for Phase 4B."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import time
import urllib.request

import numpy as np


NUMBER_RE = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--methane", required=True)
    parser.add_argument("--rgb", required=True)
    parser.add_argument("--metadata-only", action="store_true")
    return parser.parse_args()


def md5_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_label(text: str) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in text.splitlines():
        match = re.match(r"^\s*([A-Z0-9_:^]+)\s*=\s*(.*?)\s*$", line)
        if match and match.group(1) not in values:
            values[match.group(1)] = match.group(2)
    return values


def scalar(value: str | None) -> str:
    return (value or "").strip().strip('"').strip()


def integer(value: str | None) -> int | None:
    match = NUMBER_RE.search(value or "")
    return int(float(match.group(0))) if match else None


def download(url: str, destination: Path, *, expected_bytes: int | None = None) -> None:
    if destination.exists() and (
        expected_bytes is None or destination.stat().st_size == expected_bytes
    ):
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    last_error: Exception | None = None
    for attempt in range(4):
        try:
            request = urllib.request.Request(
                url, headers={"User-Agent": "JOVIS-phase4b/1"}
            )
            with urllib.request.urlopen(request, timeout=120) as response, partial.open(
                "wb"
            ) as handle:
                while block := response.read(4 * 1024 * 1024):
                    handle.write(block)
            if expected_bytes is not None and partial.stat().st_size != expected_bytes:
                raise IOError(
                    f"size mismatch {partial.stat().st_size} != {expected_bytes}"
                )
            os.replace(partial, destination)
            return
        except Exception as exc:
            last_error = exc
            partial.unlink(missing_ok=True)
            if attempt < 3:
                time.sleep(2**attempt)
    raise RuntimeError(f"download failed for {url}: {last_error}")


def find_candidate(project: Path, methane: str, rgb: str) -> dict[str, str]:
    path = project / "phase4_alternate_rgb_candidates.csv"
    with path.open(newline="", encoding="utf-8-sig") as handle:
        matches = [
            row
            for row in csv.DictReader(handle)
            if row["methane_rdr_pid"] == methane and row["rgb_rdr_pid"] == rgb
        ]
    if len(matches) != 1:
        raise ValueError(f"expected one official candidate, found {len(matches)}")
    return matches[0]


def pixel_metrics(path: Path, lines: int, samples: int) -> dict[str, object]:
    image = np.memmap(path, dtype=">u2", mode="r", shape=(lines, samples))
    flat = image.reshape(-1)
    percentiles = np.percentile(flat, [0.1, 1, 50, 99, 99.9])
    saturated_fraction = float(np.count_nonzero(flat == 32767) / flat.size)
    above_fraction = float(np.count_nonzero(flat > 32767) / flat.size)
    zero_fraction = float(np.count_nonzero(flat == 0) / flat.size)
    reasons: list[str] = []
    if above_fraction > 0:
        reasons.append("values_above_32767")
    if saturated_fraction > 0.10:
        reasons.append("rgb_saturation_gt_10pct")
    if zero_fraction > 0.99:
        reasons.append("rgb_zero_fraction_gt_99pct")
    return {
        "pixels": int(flat.size),
        "minimum": int(flat.min()),
        "maximum": int(flat.max()),
        "mean": float(flat.mean()),
        "std": float(flat.std()),
        "p001": float(percentiles[0]),
        "p01": float(percentiles[1]),
        "p50": float(percentiles[2]),
        "p99": float(percentiles[3]),
        "p999": float(percentiles[4]),
        "zero_fraction": zero_fraction,
        "saturated_fraction": saturated_fraction,
        "above_valid_range_fraction": above_fraction,
        "qc_status": "raw_qc_pass" if not reasons else "raw_qc_fail",
        "qc_reasons": reasons,
    }


def main() -> int:
    args = parse_args()
    project = args.project.resolve()
    candidate = find_candidate(project, args.methane, args.rgb)
    root = project / "data" / "phase4b" / "alternate_sources"
    label_path = root / f"{args.rgb}.LBL"
    image_path = root / f"{args.rgb}.IMG"
    record_path = root / f"{args.methane}__{args.rgb}.json"

    if args.metadata_only:
        print(json.dumps(candidate, indent=2))
        return 0

    download(candidate["rgb_label_url"], label_path)
    actual_label_md5 = md5_file(label_path)
    expected_label_md5 = candidate["rgb_label_md5_index"].lower()
    if actual_label_md5 != expected_label_md5:
        raise RuntimeError(
            f"label MD5 mismatch {actual_label_md5} != {expected_label_md5}"
        )
    label = parse_label(label_path.read_text(encoding="ascii", errors="replace"))
    records = integer(label.get("FILE_RECORDS"))
    record_bytes = integer(label.get("RECORD_BYTES"))
    lines = integer(label.get("LINES"))
    samples = integer(label.get("LINE_SAMPLES"))
    sample_bits = integer(label.get("SAMPLE_BITS"))
    expected_image_md5 = scalar(label.get("MD5_CHECKSUM")).lower()
    if None in {records, record_bytes, lines, samples, sample_bits}:
        raise RuntimeError("label lacks required image dimensions")
    if sample_bits != 16:
        raise RuntimeError(f"unexpected SAMPLE_BITS={sample_bits}")
    assert records is not None and record_bytes is not None
    assert lines is not None and samples is not None
    expected_bytes = records * record_bytes
    if expected_bytes != lines * samples * 2:
        raise RuntimeError("label record size disagrees with image dimensions")
    if not expected_image_md5:
        raise RuntimeError("label lacks MD5_CHECKSUM")

    download(candidate["rgb_image_url"], image_path, expected_bytes=expected_bytes)
    actual_image_md5 = md5_file(image_path)
    if actual_image_md5 != expected_image_md5:
        raise RuntimeError(
            f"image MD5 mismatch {actual_image_md5} != {expected_image_md5}"
        )
    metrics = pixel_metrics(image_path, lines, samples)
    record = {
        "schema": "jovis-phase4b-alternate-source/1",
        "methane_rdr_pid": args.methane,
        "rgb_rdr_pid": args.rgb,
        "is_current_nearest_primary": candidate["is_current_nearest_primary"],
        "gap_s": float(candidate["gap_s"]),
        "rgb_label_url": candidate["rgb_label_url"],
        "rgb_image_url": candidate["rgb_image_url"],
        "label_path": str(label_path.relative_to(project)),
        "image_path": str(image_path.relative_to(project)),
        "expected_label_md5": expected_label_md5,
        "actual_label_md5": actual_label_md5,
        "expected_image_md5": expected_image_md5,
        "actual_image_md5": actual_image_md5,
        "expected_image_bytes": expected_bytes,
        "actual_image_bytes": image_path.stat().st_size,
        "lines": lines,
        "line_samples": samples,
        "sample_bits": sample_bits,
        "pixel_metrics": metrics,
        "status": metrics["qc_status"],
    }
    record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))
    return 0 if metrics["qc_status"] == "raw_qc_pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
