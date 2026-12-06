from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "phase5_public_filter_full_ellipse_candidates.csv"
OUTPUT_ROOT = ROOT / "data" / "phase5" / "patches"
RECORDS = OUTPUT_ROOT / "records"
PATCH_AUDIT = ROOT / "phase5_patch_qc.csv"
DATASET_MANIFEST = ROOT / "phase5_dataset_manifest.csv"
SPLIT_SUMMARY = ROOT / "phase5_split_summary.json"
NORMALIZATION = ROOT / "phase5_train_normalization.json"
REPORT = ROOT / "PHASE5B_DATASET_REPORT.md"

PATCH_SIZE = 256
CONTEXT_METERS = 7_000_000.0
MINIMUM_VALID_FRACTION = 0.80
MINIMUM_ELLIPSE_RADIUS_PIXELS = 2.0
SPLIT_SEED = 20261125


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def ellipse_mask(radius_columns: float, radius_rows: float) -> np.ndarray:
    yy, xx = np.mgrid[:PATCH_SIZE, :PATCH_SIZE]
    center = (PATCH_SIZE - 1) / 2.0
    distance = (
        ((xx - center) / max(radius_columns, 1e-6)) ** 2
        + ((yy - center) / max(radius_rows, 1e-6)) ** 2
    )
    return distance <= 1.0


def extract_product(
    product: Path, candidates: list[dict[str, str]]
) -> list[dict[str, object]]:
    results: list[dict[str, object]] = []
    with rasterio.open(product) as dataset:
        pixel_size_x = abs(float(dataset.transform.a))
        pixel_size_y = abs(float(dataset.transform.e))
        window_width = CONTEXT_METERS / pixel_size_x
        window_height = CONTEXT_METERS / pixel_size_y
        for candidate in candidates:
            center_row = float(candidate["row"]) + 0.5
            center_column = float(candidate["column"]) + 0.5
            window = Window(
                center_column - window_width / 2.0,
                center_row - window_height / 2.0,
                window_width,
                window_height,
            )
            data = dataset.read(
                window=window,
                out_shape=(dataset.count, PATCH_SIZE, PATCH_SIZE),
                out_dtype="float32",
                boundless=True,
                fill_value=dataset.nodata,
                resampling=Resampling.bilinear,
            )
            masks = dataset.read_masks(
                window=window,
                out_shape=(dataset.count, PATCH_SIZE, PATCH_SIZE),
                boundless=True,
                resampling=Resampling.nearest,
            )
            valid = np.all(masks > 0, axis=0) & np.all(np.isfinite(data), axis=0)
            if dataset.nodata is not None:
                valid &= np.all(data != dataset.nodata, axis=0)
            valid_fraction = float(valid.mean())

            scale_x = PATCH_SIZE / window_width
            scale_y = PATCH_SIZE / window_height
            radius_columns = float(candidate["ellipse_radius_columns"]) * scale_x
            radius_rows = float(candidate["ellipse_radius_rows"]) * scale_y
            reason = ""
            if valid_fraction < MINIMUM_VALID_FRACTION:
                reason = "valid_fraction_below_0.80"
            elif min(radius_columns, radius_rows) < MINIMUM_ELLIPSE_RADIUS_PIXELS:
                reason = "ellipse_below_two_pixel_radius"
            elif not np.all(np.std(data[:, valid], axis=1) > 0.0):
                reason = "zero_variance_channel"

            status = "accepted" if not reason else "rejected"
            patch_path = RECORDS / f"vortex_{int(candidate['catalog_index']):05d}.npz"
            if status == "accepted":
                data[:, ~valid] = 0.0
                target_mask = ellipse_mask(radius_columns, radius_rows) & valid
                np.savez_compressed(
                    patch_path,
                    observed=data,
                    valid_mask=valid.astype(np.uint8),
                    vortex_mask=target_mask.astype(np.uint8),
                )
            results.append(
                {
                    **candidate,
                    "patch_status": status,
                    "patch_rejection_reason": reason,
                    "patch_path": str(patch_path) if status == "accepted" else "",
                    "patch_size": PATCH_SIZE,
                    "context_meters": int(CONTEXT_METERS),
                    "source_pixel_size_x_m": f"{pixel_size_x:.6f}",
                    "source_pixel_size_y_m": f"{pixel_size_y:.6f}",
                    "valid_fraction": f"{valid_fraction:.9f}",
                    "patch_ellipse_radius_columns": f"{radius_columns:.6f}",
                    "patch_ellipse_radius_rows": f"{radius_rows:.6f}",
                }
            )
    return results


def split_score(
    rows: list[dict[str, object]], assignment: dict[int, str]
) -> float:
    targets = {"train": 0.70, "validation": 0.15, "test": 0.15}
    total = len(rows)
    colors = sorted({str(row["color"]) for row in rows})
    global_color = Counter(str(row["color"]) for row in rows)
    score = 0.0
    for split, target in targets.items():
        selected = [row for row in rows if assignment[int(row["orbit"])] == split]
        fraction = len(selected) / total
        score += 8.0 * (fraction - target) ** 2
        selected_color = Counter(str(row["color"]) for row in selected)
        for color in colors:
            expected = global_color[color] / total
            observed = selected_color[color] / max(len(selected), 1)
            score += (observed - expected) ** 2
    return score


def choose_split(rows: list[dict[str, object]]) -> dict[int, str]:
    orbits = sorted({int(row["orbit"]) for row in rows})
    if len(orbits) != 23:
        raise ValueError(f"expected 23 perijoves, found {len(orbits)}")
    rng = np.random.default_rng(SPLIT_SEED)
    best_score = math.inf
    best: dict[int, str] | None = None
    for _ in range(50_000):
        shuffled = list(rng.permutation(orbits))
        assignment = {
            orbit: (
                "train" if index < 16 else "validation" if index < 19 else "test"
            )
            for index, orbit in enumerate(shuffled)
        }
        score = split_score(rows, assignment)
        if score < best_score:
            best_score = score
            best = assignment
    assert best is not None
    return best


def training_statistics(rows: list[dict[str, object]]) -> dict[str, object]:
    count = np.zeros(4, dtype=np.int64)
    total = np.zeros(4, dtype=np.float64)
    total_square = np.zeros(4, dtype=np.float64)
    for row in rows:
        if row["split"] != "train":
            continue
        with np.load(str(row["patch_path"])) as patch:
            observed = patch["observed"].astype(np.float64)
            valid = patch["valid_mask"].astype(bool)
        values = observed[:, valid]
        count += values.shape[1]
        total += values.sum(axis=1)
        total_square += np.square(values).sum(axis=1)
    mean = total / count
    variance = np.maximum(total_square / count - np.square(mean), 0.0)
    return {
        "band_order": ["methane", "red", "green", "blue"],
        "valid_pixel_count": count.tolist(),
        "mean": mean.tolist(),
        "std": np.sqrt(variance).tolist(),
        "scope": "training split valid pixels only",
    }


def main() -> None:
    candidates = read_csv(INPUT)
    if len(candidates) != 2665:
        raise ValueError(f"expected 2665 candidates, found {len(candidates)}")
    RECORDS.mkdir(parents=True, exist_ok=True)

    by_product: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in candidates:
        by_product[row["product"]].append(row)

    audit_rows: list[dict[str, object]] = []
    total_products = len(by_product)
    for index, (product, rows) in enumerate(sorted(by_product.items()), 1):
        audit_rows.extend(extract_product(Path(product), rows))
        if index % 10 == 0 or index == total_products:
            print(f"products {index}/{total_products}; patches audited {len(audit_rows)}", flush=True)

    audit_fields = list(audit_rows[0])
    write_csv(PATCH_AUDIT, audit_rows, audit_fields)
    accepted = [row for row in audit_rows if row["patch_status"] == "accepted"]
    assignment = choose_split(accepted)
    dataset_rows: list[dict[str, object]] = []
    for row in accepted:
        dataset_rows.append({**row, "split": assignment[int(row["orbit"])]})
    dataset_rows.sort(
        key=lambda row: (str(row["split"]), int(row["orbit"]), int(row["catalog_index"]))
    )
    dataset_fields = list(dataset_rows[0])
    write_csv(DATASET_MANIFEST, dataset_rows, dataset_fields)

    split_counts = Counter(str(row["split"]) for row in dataset_rows)
    split_orbits = {
        split: sorted(
            {int(row["orbit"]) for row in dataset_rows if row["split"] == split}
        )
        for split in ("train", "validation", "test")
    }
    split_colors = {
        split: dict(
            sorted(
                Counter(
                    str(row["color"])
                    for row in dataset_rows
                    if row["split"] == split
                ).items()
            )
        )
        for split in ("train", "validation", "test")
    }
    summary = {
        "input_candidates": len(candidates),
        "accepted_patches": len(accepted),
        "rejected_patches": len(audit_rows) - len(accepted),
        "rejection_reasons": dict(
            sorted(
                Counter(
                    str(row["patch_rejection_reason"])
                    for row in audit_rows
                    if row["patch_status"] == "rejected"
                ).items()
            )
        ),
        "patch_size": PATCH_SIZE,
        "context_meters": int(CONTEXT_METERS),
        "minimum_valid_fraction": MINIMUM_VALID_FRACTION,
        "split_seed": SPLIT_SEED,
        "split_counts": dict(split_counts),
        "split_orbits": split_orbits,
        "split_colors": split_colors,
        "orbit_overlap_between_splits": False,
    }
    SPLIT_SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    normalization = training_statistics(dataset_rows)
    NORMALIZATION.write_text(json.dumps(normalization, indent=2), encoding="utf-8")

    REPORT.write_text(
        f"""# Phase 5B Model-Ready Dataset Report

## Outcome

Phase 5B converted the conservative public-filter ledger into fixed-scale model-ready patches.

| Measure | Result |
|---|---:|
| Input vortex candidates | {len(candidates):,} |
| Accepted patches | {len(accepted):,} |
| Rejected by patch QC | {len(audit_rows) - len(accepted):,} |
| Patch tensor shape | 4 x {PATCH_SIZE} x {PATCH_SIZE} |
| Physical context | {CONTEXT_METERS / 1e6:.1f} x {CONTEXT_METERS / 1e6:.1f} thousand km |
| Minimum valid four-band coverage | {100 * MINIMUM_VALID_FRACTION:.0f}% |

Each compressed NPZ stores `observed` in band order methane, red, green, blue, a four-band `valid_mask`, and a `vortex_mask`. Invalid samples are zero-filled but excluded by the mask.

## Leakage-safe split

| Split | Patches | Perijoves |
|---|---:|---|
| Train | {split_counts['train']:,} | {', '.join(map(str, split_orbits['train']))} |
| Validation | {split_counts['validation']:,} | {', '.join(map(str, split_orbits['validation']))} |
| Test | {split_counts['test']:,} | {', '.join(map(str, split_orbits['test']))} |

No perijove appears in more than one split. This prevents adjacent or overlapping observations from the same encounter leaking across evaluation boundaries. Normalization statistics were computed from valid pixels in the training split only.

## Files

- `phase5_patch_qc.csv`: every candidate and its patch-level disposition.
- `phase5_dataset_manifest.csv`: accepted model-ready examples with split assignment.
- `phase5_split_summary.json`: split counts, perijoves, and color distributions.
- `phase5_train_normalization.json`: train-only band means and standard deviations.
- `data/phase5/patches/records/`: compressed patch tensors.
""",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
