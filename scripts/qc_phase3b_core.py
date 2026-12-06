#!/usr/bin/env python3
"""Compute raw RDR pixel-quality metrics for the pre-damage JOVIS core."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    return parser.parse_args()


def metrics_for_product(row: pd.Series, project: Path) -> dict[str, Any]:
    path = project / "data" / "phase3b" / "rdr" / str(row["role"]) / Path(str(row["image_url"])).name
    lines = int(row["lines"])
    samples = int(row["line_samples"])
    expected_bytes = lines * samples * 2
    if not path.exists() or path.stat().st_size != expected_bytes:
        return {
            "pid": row["pid_expected"],
            "role": row["role"],
            "path": str(path.relative_to(project)),
            "qc_status": "missing_or_wrong_size",
        }

    # PDS3 UNSIGNED_INTEGER is most-significant-byte first.
    image = np.memmap(path, dtype=">u2", mode="r", shape=(lines, samples))
    flat = image.reshape(-1)
    percentiles = np.percentile(flat, [0.1, 1, 50, 99, 99.9])
    saturated = flat == 32767
    near_saturated = flat >= 30000
    above_valid_range = flat > 32767

    result: dict[str, Any] = {
        "pid": row["pid_expected"],
        "role": row["role"],
        "path": str(path.relative_to(project)),
        "qc_status": "measured",
        "pixels": flat.size,
        "minimum": int(flat.min()),
        "maximum": int(flat.max()),
        "mean": float(flat.mean()),
        "std": float(flat.std()),
        "p001": float(percentiles[0]),
        "p01": float(percentiles[1]),
        "p50": float(percentiles[2]),
        "p99": float(percentiles[3]),
        "p999": float(percentiles[4]),
        "zero_fraction": float(np.count_nonzero(flat == 0) / flat.size),
        "saturated_fraction": float(np.count_nonzero(saturated) / flat.size),
        "near_saturated_fraction": float(np.count_nonzero(near_saturated) / flat.size),
        "above_valid_range_fraction": float(np.count_nonzero(above_valid_range) / flat.size),
    }

    if row["role"] == "methane" and lines % 128 == 0:
        framelets = image.reshape(lines // 128, 128, samples)
        bottom = framelets[:, -20:, :].reshape(-1)
        interior = framelets[:, :-20, :].reshape(-1)
        result.update(
            {
                "framelets": framelets.shape[0],
                "bottom20_saturated_fraction": float(np.count_nonzero(bottom == 32767) / bottom.size),
                "interior_saturated_fraction": float(np.count_nonzero(interior == 32767) / interior.size),
                "bottom20_near_saturated_fraction": float(np.count_nonzero(bottom >= 30000) / bottom.size),
                "interior_near_saturated_fraction": float(np.count_nonzero(interior >= 30000) / interior.size),
            }
        )
    else:
        result.update(
            {
                "framelets": "",
                "bottom20_saturated_fraction": "",
                "interior_saturated_fraction": "",
                "bottom20_near_saturated_fraction": "",
                "interior_near_saturated_fraction": "",
            }
        )
    return result


def classify_pair(row: pd.Series) -> tuple[str, str]:
    reasons: list[str] = []
    if row.get("methane_qc_status") != "measured" or row.get("rgb_qc_status") != "measured":
        return "incomplete", "missing_product_metrics"

    methane_p99 = float(row["methane_p99"])
    methane_sat = float(row["methane_saturated_fraction"])
    methane_near = float(row["methane_near_saturated_fraction"])
    methane_above = float(row["methane_above_valid_range_fraction"])
    rgb_sat = float(row["rgb_saturated_fraction"])
    rgb_above = float(row["rgb_above_valid_range_fraction"])

    if methane_above > 0 or rgb_above > 0:
        reasons.append("values_above_32767")
    if methane_p99 < 25:
        reasons.append("very_low_methane_signal")
    if methane_sat > 0.10:
        reasons.append("methane_saturation_gt_10pct")
    elif methane_sat > 0.02:
        reasons.append("methane_saturation_gt_2pct")
    if methane_near > 0.15:
        reasons.append("methane_near_saturation_gt_15pct")
    if rgb_sat > 0.10:
        reasons.append("rgb_saturation_gt_10pct")

    hard_fail = {
        "values_above_32767",
        "very_low_methane_signal",
        "methane_saturation_gt_10pct",
        "methane_near_saturation_gt_15pct",
        "rgb_saturation_gt_10pct",
    }
    if any(reason in hard_fail for reason in reasons):
        status = "raw_qc_fail"
    elif reasons:
        status = "raw_qc_conditional"
    else:
        status = "raw_qc_pass"
    return status, ";".join(reasons)


def main() -> int:
    args = parse_args()
    project = args.project.resolve()
    inventory = pd.read_csv(project / "phase3b_core_product_inventory.csv")
    rdr = inventory.loc[inventory["level"] == "rdr"].copy()

    product_metrics = pd.DataFrame(
        [metrics_for_product(row, project) for _, row in rdr.iterrows()]
    )
    metrics_path = project / "phase3b_core_pixel_metrics.csv"
    product_metrics.to_csv(metrics_path, index=False)

    pairs = pd.read_csv(project / "phase3b_core_catalog_audit.csv")
    methane_metrics = product_metrics.add_prefix("methane_")
    rgb_metrics = product_metrics.add_prefix("rgb_")
    merged = pairs.merge(
        methane_metrics,
        left_on="methane_rdr_pid",
        right_on="methane_pid",
        how="left",
    ).merge(
        rgb_metrics,
        left_on="rgb_rdr_pid",
        right_on="rgb_pid",
        how="left",
    )
    classifications = merged.apply(classify_pair, axis=1, result_type="expand")
    merged["raw_qc_status"] = classifications[0]
    merged["raw_qc_reasons"] = classifications[1]
    merged["dataset_status"] = np.where(
        merged["raw_qc_status"] == "raw_qc_pass",
        "raw_valid_awaiting_projection_qc",
        "quarantine_saturation_review",
    )
    pj03 = merged["methane_rdr_pid"] == "JNCR_2016346_03M00115_V03"
    pj27 = merged["methane_rdr_pid"] == "JNCR_2020154_27M00022_V01"
    merged.loc[pj03, "dataset_status"] = "pilot_geometry_review"
    merged.loc[pj27, "dataset_status"] = "pilot_geometry_pass"
    pair_path = project / "phase3b_core_pair_qc.csv"
    merged.to_csv(pair_path, index=False)

    candidates_path = project / "phase3b_training_candidates.csv"
    quarantine_path = project / "phase3b_quarantine.csv"
    merged.loc[merged["raw_qc_status"] == "raw_qc_pass"].to_csv(
        candidates_path, index=False
    )
    merged.loc[merged["raw_qc_status"] != "raw_qc_pass"].to_csv(
        quarantine_path, index=False
    )

    print(product_metrics.groupby("qc_status").size().to_string())
    print(merged.groupby("raw_qc_status").size().to_string())
    print(f"metrics={metrics_path}")
    print(f"pairs={pair_path}")
    print(f"candidates={candidates_path}")
    print(f"quarantine={quarantine_path}")
    return 0 if (product_metrics["qc_status"] == "measured").all() else 2


if __name__ == "__main__":
    raise SystemExit(main())

