#!/usr/bin/env python3
"""Render every Phase 4B review product and build inspection contact sheets."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--class-name", default="visual_review")
    parser.add_argument("--columns", type=int, default=2)
    parser.add_argument("--rows", type=int, default=3)
    parser.add_argument("--cell-width", type=int, default=1200)
    parser.add_argument("--cell-height", type=int, default=470)
    return parser.parse_args()


def fit_to_cell(image: np.ndarray, width: int, height: int) -> np.ndarray:
    scale = min(width / image.shape[1], height / image.shape[0])
    resized = cv2.resize(
        image,
        (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale))),
        interpolation=cv2.INTER_AREA,
    )
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    row = (height - resized.shape[0]) // 2
    column = (width - resized.shape[1]) // 2
    canvas[row : row + resized.shape[0], column : column + resized.shape[1]] = resized
    return canvas


def main() -> int:
    args = parse_args()
    project = args.project.resolve()
    sys.path.insert(0, str(project / "scripts"))
    from audit_phase4b_registration import read_product, write_inspection_panel

    with (project / "phase4b_registration_audit.csv").open(
        newline="", encoding="utf-8-sig"
    ) as handle:
        rows = [
            row
            for row in csv.DictReader(handle)
            if row["phase4b_class"] == args.class_name
        ]
    rows.sort(key=lambda row: float(row["phase_shift_magnitude_pixels"]))

    panel_dir = project / "data" / "phase4b" / "inspection_all" / args.class_name
    sheet_dir = project / "data" / "phase4b" / "review_sheets"
    panel_dir.mkdir(parents=True, exist_ok=True)
    sheet_dir.mkdir(parents=True, exist_ok=True)
    panel_paths: list[Path] = []
    for index, row in enumerate(rows, start=1):
        product = Path(row["product"])
        methane, luminance, rgb, _valid = read_product(product)
        panel = panel_dir / f"{index:03d}_{row['pair']}.png"
        title = (
            f"review {index:02d}/{len(rows)} | phase={float(row['phase_shift_magnitude_pixels']):.2f}px "
            f"local={row.get('local_median_shift_magnitude_pixels') or 'NA'} | {row['pair']}"
        )
        write_inspection_panel(panel, methane, luminance, rgb, title)
        panel_paths.append(panel)

    per_sheet = args.columns * args.rows
    manifest: list[dict[str, str | int]] = []
    for offset in range(0, len(panel_paths), per_sheet):
        selected = panel_paths[offset : offset + per_sheet]
        cells: list[np.ndarray] = []
        for path in selected:
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise OSError(f"failed to read {path}")
            cells.append(fit_to_cell(image, args.cell_width, args.cell_height))
        while len(cells) < per_sheet:
            cells.append(np.zeros((args.cell_height, args.cell_width, 3), dtype=np.uint8))
        sheet_rows = [
            cv2.hconcat(cells[row * args.columns : (row + 1) * args.columns])
            for row in range(args.rows)
        ]
        sheet = cv2.vconcat(sheet_rows)
        sheet_number = offset // per_sheet + 1
        sheet_path = sheet_dir / f"{args.class_name}_{sheet_number:02d}.png"
        if not cv2.imwrite(str(sheet_path), sheet):
            raise OSError(f"failed to write {sheet_path}")
        for panel in selected:
            manifest.append(
                {
                    "sheet": sheet_number,
                    "sheet_path": str(sheet_path),
                    "panel_path": str(panel),
                }
            )

    manifest_path = sheet_dir / f"{args.class_name}_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["sheet", "sheet_path", "panel_path"]
        )
        writer.writeheader()
        writer.writerows(manifest)
    print(
        f"class={args.class_name} panels={len(panel_paths)} "
        f"sheets={(len(panel_paths) + per_sheet - 1) // per_sheet} "
        f"manifest={manifest_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
