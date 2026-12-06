#!/usr/bin/env python3
"""Re-audit Phase 4 RGB/methane registration without using ECC as a gate.

The Phase 4 projector retains a compact four-band GeoTIFF with band order
``methane, red, green, blue``.  This script reads those products, performs a
bounded translation search using normalized mutual information (NMI) and
gradient-magnitude correlation, and writes diagnostics plus visual controls.

It is intentionally read-only with respect to Phase 4 status files.  Final
accept/review decisions are made only after representative visual controls
have been inspected and the complete Phase 4A queue is terminal.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
import rasterio
from scipy import ndimage
from skimage.registration import phase_cross_correlation


NODATA_FALLBACK = -32768


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--search-radius", type=int, default=6)
    parser.add_argument("--maximum-samples", type=int, default=200_000)
    parser.add_argument("--inspection-per-class", type=int, default=3)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--pairs", help="comma-separated exact pair keys to audit"
    )
    parser.add_argument("--output-csv", type=Path)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--inspection-dir", type=Path)
    return parser.parse_args()


def robust_scale(array: np.ndarray, mask: np.ndarray) -> np.ndarray:
    values = array[mask]
    if values.size == 0:
        raise ValueError("cannot scale an empty valid region")
    low, high = np.percentile(values, [2.0, 98.0])
    result = np.clip((array.astype(np.float32) - low) / max(high - low, 1e-6), 0, 1)
    result[~mask] = 0
    return result


def gradient_magnitude(array: np.ndarray, mask: np.ndarray) -> np.ndarray:
    filled = array.copy()
    median = float(np.median(filled[mask]))
    filled[~mask] = median
    smooth = ndimage.gaussian_filter(filled, sigma=1.2)
    gradient = np.hypot(
        ndimage.sobel(smooth, axis=0), ndimage.sobel(smooth, axis=1)
    ).astype(np.float32)
    gradient[~mask] = 0
    return robust_scale(gradient, mask)


def shifted_slices(length: int, shift: int) -> tuple[slice, slice]:
    """Return reference and moving slices when moving is shifted by ``shift``."""
    start = max(0, shift)
    stop = min(length, length + shift)
    return slice(start, stop), slice(start - shift, stop - shift)


def normalized_mutual_information(
    first: np.ndarray, second: np.ndarray, bins: int = 32
) -> float:
    histogram, _, _ = np.histogram2d(
        first, second, bins=bins, range=((0.0, 1.0), (0.0, 1.0))
    )
    total = float(histogram.sum())
    if total <= 0:
        return float("nan")
    joint = histogram / total
    first_probability = joint.sum(axis=1)
    second_probability = joint.sum(axis=0)
    joint_nonzero = joint > 0
    first_entropy = -float(
        np.sum(first_probability[first_probability > 0] * np.log(first_probability[first_probability > 0]))
    )
    second_entropy = -float(
        np.sum(second_probability[second_probability > 0] * np.log(second_probability[second_probability > 0]))
    )
    product = first_probability[:, None] * second_probability[None, :]
    mutual_information = float(
        np.sum(joint[joint_nonzero] * np.log(joint[joint_nonzero] / product[joint_nonzero]))
    )
    denominator = math.sqrt(max(first_entropy * second_entropy, 1e-12))
    return mutual_information / denominator


def correlation(first: np.ndarray, second: np.ndarray) -> float:
    first = first - first.mean()
    second = second - second.mean()
    denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
    if denominator <= 1e-12:
        return float("nan")
    return float(np.dot(first, second) / denominator)


def candidate_values(
    reference: np.ndarray,
    moving: np.ndarray,
    reference_edges: np.ndarray,
    moving_edges: np.ndarray,
    valid: np.ndarray,
    row_shift: int,
    column_shift: int,
    maximum_samples: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    reference_rows, moving_rows = shifted_slices(reference.shape[0], row_shift)
    reference_columns, moving_columns = shifted_slices(reference.shape[1], column_shift)
    candidate_mask = (
        valid[reference_rows, reference_columns]
        & valid[moving_rows, moving_columns]
    )
    rows, columns = np.nonzero(candidate_mask)
    if rows.size < 1000:
        raise ValueError("insufficient valid pixels for bounded registration")
    stride = max(1, int(math.ceil(rows.size / maximum_samples)))
    rows, columns = rows[::stride], columns[::stride]
    moving_candidate_rows = rows + moving_rows.start
    moving_candidate_columns = columns + moving_columns.start
    reference_candidate_rows = rows + reference_rows.start
    reference_candidate_columns = columns + reference_columns.start
    return (
        reference[reference_candidate_rows, reference_candidate_columns],
        moving[moving_candidate_rows, moving_candidate_columns],
        reference_edges[reference_candidate_rows, reference_candidate_columns],
        moving_edges[moving_candidate_rows, moving_candidate_columns],
    )


def bounded_search(
    reference: np.ndarray,
    moving: np.ndarray,
    valid: np.ndarray,
    radius: int,
    maximum_samples: int,
) -> dict[str, object]:
    eroded = ndimage.binary_erosion(valid, iterations=max(radius + 2, 8))
    reference_edges = gradient_magnitude(reference, eroded)
    moving_edges = gradient_magnitude(moving, eroded)
    candidates: list[dict[str, float | int]] = []
    for row_shift in range(-radius, radius + 1):
        for column_shift in range(-radius, radius + 1):
            first, second, first_edges, second_edges = candidate_values(
                reference,
                moving,
                reference_edges,
                moving_edges,
                eroded,
                row_shift,
                column_shift,
                maximum_samples,
            )
            nmi = normalized_mutual_information(first, second)
            edge_correlation = correlation(first_edges, second_edges)
            candidates.append(
                {
                    "row_shift": row_shift,
                    "column_shift": column_shift,
                    "nmi": nmi,
                    "edge_correlation": edge_correlation,
                }
            )

    nmi_values = np.array([float(value["nmi"]) for value in candidates])
    edge_values = np.array(
        [float(value["edge_correlation"]) for value in candidates]
    )

    def normalize(values: np.ndarray) -> np.ndarray:
        finite = np.isfinite(values)
        if not finite.any():
            return np.zeros_like(values)
        low, high = np.min(values[finite]), np.max(values[finite])
        result = np.zeros_like(values)
        result[finite] = (values[finite] - low) / max(float(high - low), 1e-12)
        return result

    fused = 0.70 * normalize(nmi_values) + 0.30 * normalize(edge_values)
    for candidate, score in zip(candidates, fused, strict=True):
        candidate["fused_score"] = float(score)
    ranked = sorted(candidates, key=lambda value: float(value["fused_score"]), reverse=True)
    best = ranked[0]
    separated = [
        value
        for value in ranked[1:]
        if max(
            abs(int(value["row_shift"]) - int(best["row_shift"])),
            abs(int(value["column_shift"]) - int(best["column_shift"])),
        )
        > 1
    ]
    runner_up = separated[0] if separated else ranked[1]
    zero = next(
        value
        for value in candidates
        if value["row_shift"] == 0 and value["column_shift"] == 0
    )
    row_shift = int(best["row_shift"])
    column_shift = int(best["column_shift"])
    return {
        "bounded_shift_rows": row_shift,
        "bounded_shift_columns": column_shift,
        "bounded_shift_magnitude_pixels": float(np.hypot(row_shift, column_shift)),
        "bounded_nmi": float(best["nmi"]),
        "bounded_edge_correlation": float(best["edge_correlation"]),
        "bounded_fused_score": float(best["fused_score"]),
        "zero_nmi": float(zero["nmi"]),
        "zero_edge_correlation": float(zero["edge_correlation"]),
        "zero_fused_score": float(zero["fused_score"]),
        "bounded_peak_prominence": float(best["fused_score"])
        - float(runner_up["fused_score"]),
        "bounded_zero_gain": float(best["fused_score"])
        - float(zero["fused_score"]),
        "bounded_peak_on_boundary": abs(row_shift) == radius
        or abs(column_shift) == radius,
    }


def local_phase_consensus(
    reference: np.ndarray,
    moving: np.ndarray,
    valid: np.ndarray,
    radius: int,
    grid_size: int = 5,
) -> dict[str, object]:
    """Estimate whether interior tiles support one coherent residual shift."""
    eroded = ndimage.binary_erosion(valid, iterations=max(radius + 2, 8))
    reference_edges = gradient_magnitude(reference, eroded)
    moving_edges = gradient_magnitude(moving, eroded)
    rows, columns = np.nonzero(eroded)
    if rows.size < 10_000:
        return {
            "local_tiles": 0,
            "local_consensus_available": False,
        }
    row_edges = np.linspace(rows.min(), rows.max() + 1, grid_size + 1, dtype=int)
    column_edges = np.linspace(
        columns.min(), columns.max() + 1, grid_size + 1, dtype=int
    )
    shifts: list[tuple[float, float]] = []
    for row_index in range(grid_size):
        for column_index in range(grid_size):
            row_slice = slice(row_edges[row_index], row_edges[row_index + 1])
            column_slice = slice(
                column_edges[column_index], column_edges[column_index + 1]
            )
            tile_mask = eroded[row_slice, column_slice]
            if tile_mask.size < 2_000 or float(tile_mask.mean()) < 0.70:
                continue
            first = reference_edges[row_slice, column_slice].copy()
            second = moving_edges[row_slice, column_slice].copy()
            if (
                float(first[tile_mask].std()) < 0.015
                or float(second[tile_mask].std()) < 0.015
            ):
                continue
            first[~tile_mask] = 0
            second[~tile_mask] = 0
            window = np.outer(
                np.hanning(first.shape[0]), np.hanning(first.shape[1])
            ).astype(np.float32)
            first *= window
            second *= window
            shift, _error, _phase = phase_cross_correlation(
                first,
                second,
                upsample_factor=10,
                normalization=None,
            )
            row_shift, column_shift = float(shift[0]), float(shift[1])
            if not np.isfinite(row_shift + column_shift):
                continue
            if abs(row_shift) > radius or abs(column_shift) > radius:
                continue
            shifts.append((row_shift, column_shift))
    if len(shifts) < 4:
        return {
            "local_tiles": len(shifts),
            "local_consensus_available": False,
        }
    values = np.asarray(shifts, dtype=np.float32)
    median = np.median(values, axis=0)
    distances = np.linalg.norm(values - median, axis=1)
    consensus = distances <= 1.5
    return {
        "local_tiles": len(shifts),
        "local_consensus_available": True,
        "local_median_shift_rows": float(median[0]),
        "local_median_shift_columns": float(median[1]),
        "local_median_shift_magnitude_pixels": float(np.linalg.norm(median)),
        "local_shift_mad_pixels": float(np.median(distances)),
        "local_consensus_fraction": float(consensus.mean()),
        "local_shift_rows": [float(value) for value in values[:, 0]],
        "local_shift_columns": [float(value) for value in values[:, 1]],
    }


def read_product(
    path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with rasterio.open(path) as dataset:
        if dataset.count != 4:
            raise ValueError(f"expected four bands, found {dataset.count}")
        bands = dataset.read().astype(np.float32)
        masks = dataset.read_masks() > 0
        nodata = dataset.nodata if dataset.nodata is not None else NODATA_FALLBACK
    valid = np.all(masks & np.isfinite(bands) & (bands != nodata), axis=0)
    methane = robust_scale(bands[0], valid)
    luminance_raw = 0.2126 * bands[1] + 0.7152 * bands[2] + 0.0722 * bands[3]
    luminance = robust_scale(luminance_raw, valid)
    rgb = np.stack(
        [robust_scale(bands[index], valid) for index in (1, 2, 3)], axis=-1
    )
    return methane, luminance, rgb, valid


def provisional_classification(
    geometry: dict[str, object], bounded: dict[str, object]
) -> tuple[str, str]:
    phase_shift = float(geometry.get("estimated_shift_magnitude_pixels", math.inf))
    if phase_shift <= 2.0:
        return (
            "candidate_accept",
            "primary phase gate passes; ECC is retained only as a diagnostic",
        )
    local_available = bool(bounded.get("local_consensus_available", False))
    local_shift = float(
        bounded.get("local_median_shift_magnitude_pixels", math.inf)
    )
    local_fraction = float(bounded.get("local_consensus_fraction", 0.0))
    if local_available and local_shift <= 2.0 and local_fraction >= 0.50:
        return (
            "visual_review",
            "global phase gate fails but local tiles support nominal alignment",
        )
    if local_available and local_shift > 2.0 and local_fraction >= 0.50:
        return (
            "alternate_or_reprocess",
            "global and local diagnostics support a coherent residual translation",
        )
    return (
        "visual_review",
        "global phase gate fails and local cross-modal evidence is inconclusive",
    )


def uint8_image(array: np.ndarray) -> np.ndarray:
    return np.clip(array * 255.0, 0, 255).astype(np.uint8)


def resize_for_panel(image: np.ndarray, maximum: int = 800) -> np.ndarray:
    height, width = image.shape[:2]
    scale = min(1.0, maximum / max(height, width))
    if scale == 1.0:
        return image
    return cv2.resize(
        image,
        (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )


def write_inspection_panel(
    path: Path,
    methane: np.ndarray,
    luminance: np.ndarray,
    rgb: np.ndarray,
    title: str,
) -> None:
    methane_u8 = uint8_image(methane)
    luminance_u8 = uint8_image(luminance)
    rgb_u8 = cv2.cvtColor(uint8_image(rgb), cv2.COLOR_RGB2BGR)
    methane_color = cv2.applyColorMap(methane_u8, cv2.COLORMAP_MAGMA)
    edges_rgb = cv2.Canny(luminance_u8, 40, 120)
    edges_methane = cv2.Canny(methane_u8, 40, 120)
    overlay = np.zeros((*methane_u8.shape, 3), dtype=np.uint8)
    overlay[..., 1] = edges_rgb
    overlay[..., 2] = edges_methane
    panels = [resize_for_panel(value) for value in (rgb_u8, methane_color, overlay)]
    common_height = min(value.shape[0] for value in panels)
    panels = [
        cv2.resize(
            value,
            (round(value.shape[1] * common_height / value.shape[0]), common_height),
            interpolation=cv2.INTER_AREA,
        )
        for value in panels
    ]
    canvas = cv2.hconcat(panels)
    header = np.zeros((60, canvas.shape[1], 3), dtype=np.uint8)
    cv2.putText(
        header,
        title[:180],
        (10, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), cv2.vconcat([header, canvas])):
        raise OSError(f"failed to write {path}")


def load_geometry(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def audit_products(
    project: Path,
    radius: int,
    maximum_samples: int,
    limit: int | None,
    selected_pairs: set[str] | None,
) -> Iterator[
    tuple[dict[str, object], np.ndarray, np.ndarray, np.ndarray, np.ndarray]
]:
    products = project / "data" / "phase4" / "products"
    product_paths = sorted(products.glob("*/observed_rgb_methane.tif"))
    if selected_pairs is not None:
        product_paths = [
            path for path in product_paths if path.parent.name in selected_pairs
        ]
    if limit is not None:
        product_paths = product_paths[:limit]
    for product_path in product_paths:
        pair = product_path.parent.name
        geometry_path = product_path.parent / "geometry.json"
        if not geometry_path.exists():
            yield (
                {
                    "pair": pair,
                    "phase4b_class": "error",
                    "phase4b_reason": "geometry.json is missing",
                    "product": str(product_path),
                },
                np.empty(0),
                np.empty(0),
                np.empty(0),
                np.empty(0, dtype=bool),
            )
            continue
        try:
            geometry = load_geometry(geometry_path)
            methane, luminance, rgb, valid = read_product(product_path)
            bounded = bounded_search(
                luminance, methane, valid, radius, maximum_samples
            )
            bounded.update(
                local_phase_consensus(luminance, methane, valid, radius)
            )
            classification, reason = provisional_classification(geometry, bounded)
            row: dict[str, object] = {
                "pair": pair,
                "phase4a_qc": geometry.get("geometric_qc", ""),
                "phase4b_class": classification,
                "phase4b_reason": reason,
                "overlap_fraction_of_methane": geometry.get(
                    "overlap_fraction_of_methane", ""
                ),
                "phase_shift_rows": geometry.get("estimated_shift_rows", ""),
                "phase_shift_columns": geometry.get("estimated_shift_columns", ""),
                "phase_shift_magnitude_pixels": geometry.get(
                    "estimated_shift_magnitude_pixels", ""
                ),
                "ecc_shift_magnitude_pixels": geometry.get(
                    "ecc_shift_magnitude_pixels", ""
                ),
                "ecc_correlation": geometry.get("ecc_correlation", ""),
                **bounded,
                "product": str(product_path),
            }
            yield row, methane, luminance, rgb, valid
        except Exception as exc:  # keep the full audit moving and record the pair
            yield (
                {
                    "pair": pair,
                    "phase4b_class": "error",
                    "phase4b_reason": f"{type(exc).__name__}: {exc}",
                    "product": str(product_path),
                },
                np.empty(0),
                np.empty(0),
                np.empty(0),
                np.empty(0, dtype=bool),
            )


def main() -> int:
    args = parse_args()
    project = args.project.resolve()
    output_csv = args.output_csv or project / "phase4b_registration_audit.csv"
    output_json = args.output_json or project / "phase4b_registration_audit.json"
    inspection_dir = args.inspection_dir or project / "data" / "phase4b" / "inspection"

    rows: list[dict[str, object]] = []
    inspection_counts: dict[str, int] = {}
    selected_pairs = None
    if args.pairs:
        selected_pairs = {
            value.strip() for value in args.pairs.split(",") if value.strip()
        }
    for row, methane, luminance, rgb, _valid in audit_products(
        project,
        args.search_radius,
        args.maximum_samples,
        args.limit,
        selected_pairs,
    ):
        rows.append(row)
        classification = str(row["phase4b_class"])
        count = inspection_counts.get(classification, 0)
        if methane.size and count < args.inspection_per_class:
            title = (
                f"{classification} | phase={row.get('phase_shift_magnitude_pixels', '')} "
                f"bounded={row.get('bounded_shift_magnitude_pixels', '')} | {row['pair']}"
            )
            write_inspection_panel(
                inspection_dir / classification / f"{row['pair']}.png",
                methane,
                luminance,
                rgb,
                title,
            )
            inspection_counts[classification] = count + 1

    fields = sorted({key for row in rows for key in row})
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    counts: dict[str, int] = {}
    for row in rows:
        classification = str(row["phase4b_class"])
        counts[classification] = counts.get(classification, 0) + 1
    summary = {
        "schema": "jovis-phase4b-registration-audit/1",
        "complete_phase4a_required_for_final_decisions": True,
        "products_audited": len(rows),
        "counts": counts,
        "search_radius_pixels": args.search_radius,
        "maximum_samples_per_shift": args.maximum_samples,
        "output_csv": str(output_csv),
        "inspection_dir": str(inspection_dir),
    }
    output_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 1 if counts.get("error", 0) else 0


if __name__ == "__main__":
    raise SystemExit(main())
