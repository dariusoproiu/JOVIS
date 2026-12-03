#!/usr/bin/env python3
"""Measure four-channel geometry and export a compact overlap product."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import rasterio
from rasterio.windows import Window
from scipy import ndimage
from skimage.registration import phase_cross_correlation


CHANNELS = ("methane", "red", "green", "blue")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mosaic-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pair", required=True)
    parser.add_argument("--minimum-overlap-pixels", type=int, default=10_000)
    parser.add_argument("--minimum-methane-overlap", type=float, default=0.25)
    parser.add_argument("--maximum-shift-pixels", type=float, default=2.0)
    parser.add_argument("--maximum-ecc-shift-pixels", type=float, default=2.0)
    parser.add_argument("--minimum-ecc-correlation", type=float, default=0.10)
    return parser.parse_args()


def robust_standardize(array: np.ndarray, mask: np.ndarray) -> np.ndarray:
    values = array[mask]
    low, high = np.percentile(values, [2, 98])
    scaled = np.clip((array - low) / max(float(high - low), 1e-9), 0, 1)
    scaled[~mask] = float(np.median(scaled[mask]))
    return scaled


def edge_image(array: np.ndarray, mask: np.ndarray) -> np.ndarray:
    smooth = ndimage.gaussian_filter(robust_standardize(array, mask), 1.2)
    edge = np.hypot(ndimage.sobel(smooth, axis=1), ndimage.sobel(smooth, axis=0))
    edge[~mask] = 0
    return edge


def bounded_edge_search(
    reference: np.ndarray,
    moving: np.ndarray,
    overlap: np.ndarray,
) -> dict[str, float | int]:
    search_mask = ndimage.binary_erosion(overlap, iterations=16)
    rows, cols = np.nonzero(search_mask)
    if rows.size < 1000:
        raise ValueError("insufficient eroded overlap for bounded registration")
    selector = np.arange(rows.size) % 5 == 0
    rows, cols = rows[selector], cols[selector]
    reference_values = reference[rows, cols]
    scores: list[tuple[float, int, int]] = []
    for row_shift in range(-6, 7):
        for column_shift in range(-6, 7):
            moving_values = moving[rows + row_shift, cols + column_shift]
            score = float(np.corrcoef(reference_values, moving_values)[0, 1])
            if np.isfinite(score):
                scores.append((score, row_shift, column_shift))
    if not scores:
        raise ValueError("bounded registration produced no finite correlations")
    scores.sort(reverse=True)
    best_score, best_row, best_column = scores[0]
    zero_score = next(score for score, row, col in scores if row == 0 and col == 0)
    return {
        "bounded_search_shift_rows": best_row,
        "bounded_search_shift_columns": best_column,
        "bounded_search_shift_magnitude_pixels": float(np.hypot(best_row, best_column)),
        "bounded_search_best_edge_correlation": best_score,
        "bounded_search_zero_shift_edge_correlation": zero_score,
    }


def export_overlap(
    output: Path,
    arrays: dict[str, np.ndarray],
    masks: dict[str, np.ndarray],
    overlap: np.ndarray,
    profile: dict[str, object],
) -> dict[str, object]:
    rows, cols = np.nonzero(overlap)
    row_min, row_max = int(rows.min()), int(rows.max()) + 1
    col_min, col_max = int(cols.min()), int(cols.max()) + 1
    window = Window(col_min, row_min, col_max - col_min, row_max - row_min)
    cropped_overlap = overlap[row_min:row_max, col_min:col_max]
    nodata = -32768
    output_profile = profile.copy()
    output_profile.update(
        driver="GTiff",
        count=4,
        dtype="int16",
        nodata=nodata,
        height=row_max - row_min,
        width=col_max - col_min,
        transform=rasterio.windows.transform(window, profile["transform"]),
        compress="DEFLATE",
        predictor=2,
        tiled=True,
        blockxsize=256,
        blockysize=256,
        BIGTIFF="IF_SAFER",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(output, "w", **output_profile) as dataset:
        for index, channel in enumerate(CHANNELS, start=1):
            band = arrays[channel][row_min:row_max, col_min:col_max].copy()
            valid = masks[channel][row_min:row_max, col_min:col_max] & cropped_overlap
            band[~valid] = nodata
            dataset.write(band.astype(np.int16), index)
            dataset.set_band_description(index, channel)
        dataset.write_mask(cropped_overlap.astype(np.uint8) * 255)
        dataset.update_tags(
            pair=output.parent.name,
            band_order="methane,red,green,blue",
            methane_semantics="physically observed JunoCam 889 nm band",
        )
    return {
        "overlap_product": str(output),
        "overlap_product_bytes": output.stat().st_size,
        "overlap_crop_window": [row_min, row_max, col_min, col_max],
        "overlap_crop_shape": [row_max - row_min, col_max - col_min],
    }


def main() -> int:
    args = parse_args()
    mosaic_dir = args.mosaic_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    arrays: dict[str, np.ndarray] = {}
    masks: dict[str, np.ndarray] = {}
    metadata: dict[str, dict[str, object]] = {}
    base_profile: dict[str, object] | None = None
    for channel in CHANNELS:
        path = mosaic_dir / f"{channel}_map.cub"
        with rasterio.open(path) as dataset:
            band = dataset.read(1).astype(np.float32)
            mask = dataset.read_masks(1) > 0
            mask &= np.isfinite(band) & (band > -1e30)
            arrays[channel], masks[channel] = band, mask
            metadata[channel] = {
                "shape": list(dataset.shape),
                "transform": list(dataset.transform)[:6],
                "crs": str(dataset.crs),
                "valid_pixels": int(mask.sum()),
            }
            if base_profile is None:
                base_profile = dataset.profile.copy()

    grid_identical = all(
        metadata[channel]["shape"] == metadata["methane"]["shape"]
        and metadata[channel]["transform"] == metadata["methane"]["transform"]
        and metadata[channel]["crs"] == metadata["methane"]["crs"]
        for channel in CHANNELS[1:]
    )
    if not grid_identical:
        raise ValueError("channel mosaics do not share an identical grid")

    rgb_mask = masks["red"] & masks["green"] & masks["blue"]
    overlap = rgb_mask & masks["methane"]
    overlap_pixels = int(overlap.sum())
    methane_valid = int(masks["methane"].sum())
    rgb_valid = int(rgb_mask.sum())
    if overlap_pixels == 0 or methane_valid == 0 or rgb_valid == 0:
        raise ValueError("empty methane/RGB overlap")

    analysis_mask = ndimage.binary_erosion(overlap, iterations=8)
    if int(analysis_mask.sum()) < 1000:
        raise ValueError("insufficient eroded overlap for registration")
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
    local_mask = analysis_mask[row_slice, col_slice]
    reference = rgb_edge[row_slice, col_slice] * local_mask
    moving = methane_edge[row_slice, col_slice] * local_mask
    shift, error, phase = phase_cross_correlation(
        reference, moving, upsample_factor=10, normalization=None
    )
    shift_magnitude = float(np.hypot(*shift))

    bounded = bounded_edge_search(rgb_edge, methane_edge, overlap)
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
        ecc_rows, ecc_columns = float(warp[1, 2]), float(warp[0, 2])
        ecc_magnitude, ecc_value = float(np.hypot(ecc_rows, ecc_columns)), float(ecc)
    except cv2.error:
        ecc_rows = ecc_columns = ecc_magnitude = ecc_value = None

    methane_overlap = overlap_pixels / methane_valid
    rgb_overlap = overlap_pixels / rgb_valid
    geometric_qc = (
        "pass"
        if overlap_pixels >= args.minimum_overlap_pixels
        and methane_overlap >= args.minimum_methane_overlap
        and shift_magnitude <= args.maximum_shift_pixels
        and ecc_magnitude is not None
        and ecc_magnitude <= args.maximum_ecc_shift_pixels
        and ecc_value is not None
        and ecc_value >= args.minimum_ecc_correlation
        else "review"
    )
    result: dict[str, object] = {
        "pair": args.pair,
        "grid_identical": grid_identical,
        "channels": metadata,
        "rgb_valid_pixels": rgb_valid,
        "methane_valid_pixels": methane_valid,
        "overlap_pixels": overlap_pixels,
        "overlap_fraction_of_methane": methane_overlap,
        "overlap_fraction_of_rgb": rgb_overlap,
        "analysis_pixels_after_erosion": int(analysis_mask.sum()),
        "estimated_shift_rows": float(shift[0]),
        "estimated_shift_columns": float(shift[1]),
        "estimated_shift_magnitude_pixels": shift_magnitude,
        "registration_error": float(error),
        "phase_difference": float(phase),
        **bounded,
        "ecc_shift_rows": ecc_rows,
        "ecc_shift_columns": ecc_columns,
        "ecc_shift_magnitude_pixels": ecc_magnitude,
        "ecc_correlation": ecc_value,
        "geometric_qc": geometric_qc,
        "thresholds": {
            "minimum_overlap_pixels": args.minimum_overlap_pixels,
            "minimum_methane_overlap": args.minimum_methane_overlap,
            "maximum_shift_pixels": args.maximum_shift_pixels,
            "maximum_ecc_shift_pixels": args.maximum_ecc_shift_pixels,
            "minimum_ecc_correlation": args.minimum_ecc_correlation,
        },
    }
    # Preserve the compact overlap product for both pass and review outcomes.
    # Cross-spectral registration estimators can disagree even when ISIS
    # projection succeeds; keeping this product makes that disagreement
    # re-auditable without repeating expensive framelet/SPICE processing.
    assert base_profile is not None
    result.update(
        export_overlap(
            output_dir / "observed_rgb_methane.tif",
            arrays,
            masks,
            overlap,
            base_profile,
        )
    )

    metrics_path = output_dir / "geometry.json"
    metrics_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if geometric_qc == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
