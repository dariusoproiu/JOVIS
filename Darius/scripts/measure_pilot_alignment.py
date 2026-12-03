#!/usr/bin/env python3
"""Measure map-grid identity, overlap, and residual RGB/methane shift."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import cv2
import rasterio
from scipy import ndimage
from skimage.registration import phase_cross_correlation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--pilot", required=True)
    parser.add_argument("--pair", required=True)
    return parser.parse_args()


def robust_standardize(array: np.ndarray, mask: np.ndarray) -> np.ndarray:
    values = array[mask]
    low, high = np.percentile(values, [2, 98])
    scaled = np.clip((array - low) / max(high - low, 1e-9), 0, 1)
    median = float(np.median(scaled[mask]))
    scaled[~mask] = median
    return scaled


def edge_image(array: np.ndarray, mask: np.ndarray) -> np.ndarray:
    smooth = ndimage.gaussian_filter(robust_standardize(array, mask), 1.2)
    gx = ndimage.sobel(smooth, axis=1)
    gy = ndimage.sobel(smooth, axis=0)
    edge = np.hypot(gx, gy)
    edge[~mask] = 0
    return edge


def main() -> int:
    args = parse_args()
    project = args.project.resolve()
    base = project / "data" / "phase3b" / args.pilot / "projected"
    names = ["methane", "red", "green", "blue"]
    arrays: dict[str, np.ndarray] = {}
    masks: dict[str, np.ndarray] = {}
    metadata: dict[str, dict[str, object]] = {}

    for name in names:
        path = base / f"{name}_map.cub"
        with rasterio.open(path) as dataset:
            band = dataset.read(1).astype(np.float32)
            mask = dataset.read_masks(1) > 0
            mask &= np.isfinite(band) & (band > -1e30)
            arrays[name] = band
            masks[name] = mask
            metadata[name] = {
                "shape": list(dataset.shape),
                "transform": list(dataset.transform)[:6],
                "crs": str(dataset.crs),
                "valid_pixels": int(mask.sum()),
            }

    grid_identical = all(
        metadata[name]["shape"] == metadata["methane"]["shape"]
        and metadata[name]["transform"] == metadata["methane"]["transform"]
        and metadata[name]["crs"] == metadata["methane"]["crs"]
        for name in names[1:]
    )

    rgb_mask = masks["red"] & masks["green"] & masks["blue"]
    overlap = rgb_mask & masks["methane"]
    overlap_pixels = int(overlap.sum())
    methane_valid = int(masks["methane"].sum())
    rgb_valid = int(rgb_mask.sum())
    overlap_fraction_methane = overlap_pixels / methane_valid
    overlap_fraction_rgb = overlap_pixels / rgb_valid

    # Ignore swath edges so footprint boundaries cannot dominate registration.
    analysis_mask = ndimage.binary_erosion(overlap, iterations=8)
    luminance = (
        0.2126 * arrays["red"]
        + 0.7152 * arrays["green"]
        + 0.0722 * arrays["blue"]
    )
    methane_edge = edge_image(arrays["methane"], analysis_mask)
    rgb_edge = edge_image(luminance, analysis_mask)

    rows, cols = np.nonzero(analysis_mask)
    row_slice = slice(int(rows.min()), int(rows.max()) + 1)
    col_slice = slice(int(cols.min()), int(cols.max()) + 1)
    reference = rgb_edge[row_slice, col_slice]
    moving = methane_edge[row_slice, col_slice]
    local_mask = analysis_mask[row_slice, col_slice]
    reference *= local_mask
    moving *= local_mask
    shift, error, phase = phase_cross_correlation(
        reference,
        moving,
        upsample_factor=10,
        normalization=None,
    )

    # Independent bounded translation search. Sampling an eroded interior
    # prevents the irregular image footprint from creating a false match.
    search_mask = ndimage.binary_erosion(overlap, iterations=16)
    search_rows, search_cols = np.nonzero(search_mask)
    selector = np.arange(search_rows.size) % 5 == 0
    search_rows = search_rows[selector]
    search_cols = search_cols[selector]
    reference_values = rgb_edge[search_rows, search_cols]
    scores: list[tuple[float, int, int]] = []
    for row_shift in range(-6, 7):
        for column_shift in range(-6, 7):
            moving_values = methane_edge[
                search_rows + row_shift,
                search_cols + column_shift,
            ]
            score = float(np.corrcoef(reference_values, moving_values)[0, 1])
            scores.append((score, row_shift, column_shift))
    scores.sort(reverse=True)
    best_score, best_row_shift, best_column_shift = scores[0]
    zero_score = next(score for score, row, col in scores if row == 0 and col == 0)

    # OpenCV's enhanced-correlation-coefficient optimizer gives a subpixel
    # translation estimate that does not depend on Fourier wraparound.
    warp = np.array(
        [[1.0, 0.0, float(shift[1])], [0.0, 1.0, float(shift[0])]],
        dtype=np.float32,
    )
    try:
        ecc, warp = cv2.findTransformECC(
            reference.astype(np.float32),
            moving.astype(np.float32),
            warp,
            cv2.MOTION_TRANSLATION,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-6),
            inputMask=(local_mask.astype(np.uint8) * 255),
            gaussFiltSize=5,
        )
        ecc_shift_rows = float(warp[1, 2])
        ecc_shift_columns = float(warp[0, 2])
        ecc_shift_magnitude = float(np.hypot(ecc_shift_rows, ecc_shift_columns))
    except cv2.error:
        ecc = float("nan")
        ecc_shift_rows = float("nan")
        ecc_shift_columns = float("nan")
        ecc_shift_magnitude = float("nan")

    # A geometric pass means identical grids, substantial usable overlap, and
    # less than two pixels of residual global displacement.
    shift_magnitude = float(np.hypot(*shift))
    result = {
        "pair": args.pair,
        "grid_identical": bool(grid_identical),
        "channels": metadata,
        "rgb_valid_pixels": rgb_valid,
        "methane_valid_pixels": methane_valid,
        "overlap_pixels": overlap_pixels,
        "overlap_fraction_of_methane": overlap_fraction_methane,
        "overlap_fraction_of_rgb": overlap_fraction_rgb,
        "analysis_pixels_after_erosion": int(analysis_mask.sum()),
        "estimated_shift_rows": float(shift[0]),
        "estimated_shift_columns": float(shift[1]),
        "estimated_shift_magnitude_pixels": shift_magnitude,
        "registration_error": float(error),
        "phase_difference": float(phase),
        "bounded_search_shift_rows": best_row_shift,
        "bounded_search_shift_columns": best_column_shift,
        "bounded_search_shift_magnitude_pixels": float(
            np.hypot(best_row_shift, best_column_shift)
        ),
        "bounded_search_best_edge_correlation": best_score,
        "bounded_search_zero_shift_edge_correlation": zero_score,
        "ecc_shift_rows": ecc_shift_rows,
        "ecc_shift_columns": ecc_shift_columns,
        "ecc_shift_magnitude_pixels": ecc_shift_magnitude,
        "ecc_correlation": float(ecc),
        "geometric_qc": (
            "pass"
            if grid_identical
            and overlap_pixels >= 10000
            and overlap_fraction_methane >= 0.25
            and shift_magnitude <= 2.0
            else "review"
        ),
    }
    output = project / f"phase3b_{args.pilot}_alignment.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"output={output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
