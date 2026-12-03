#!/usr/bin/env python3
"""Audit JOVIS pair correctness and sensitivity to catalogue thresholds."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import pandas as pd

from build_phase3b_mission_catalog import camera_era, read_rows


PDS_ROOT = "https://planetarydata.jpl.nasa.gov/img/data/juno"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    return parser.parse_args()


def deduplicate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    selected: dict[str, dict[str, Any]] = {}
    for row in rows:
        current = selected.get(row["logical_id"])
        rank = (row["version"], row["volume_number"])
        if current is None or rank > (current["version"], current["volume_number"]):
            selected[row["logical_id"]] = row
    return list(selected.values())


def eligible_methane(
    products: list[dict[str, Any]],
    *,
    maximum_altitude: float | None,
    maximum_orbit: int | None,
) -> list[dict[str, Any]]:
    return [
        row
        for row in products
        if row["filter_code"] == "M"
        and row["target_name"] == "JUPITER"
        and row["altitude_km"] is not None
        and (maximum_altitude is None or row["altitude_km"] < maximum_altitude)
        and (maximum_orbit is None or row["orbit"] <= maximum_orbit)
        and "content free" not in row["rationale_desc"].lower()
    ]


def nearest_pairs(
    methane: list[dict[str, Any]],
    colors_by_orbit: dict[int, list[dict[str, Any]]],
    maximum_gap: float,
) -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = []
    for methane_row in methane:
        colors = colors_by_orbit.get(methane_row["orbit"], [])
        if not colors:
            continue
        rgb = min(
            colors,
            key=lambda row: abs(
                (row["start_dt"] - methane_row["start_dt"]).total_seconds()
            ),
        )
        gap = abs((rgb["start_dt"] - methane_row["start_dt"]).total_seconds())
        if gap <= maximum_gap:
            pairs.append(
                {
                    "methane": methane_row["product_id"],
                    "rgb": rgb["product_id"],
                    "orbit": methane_row["orbit"],
                    "gap_s": gap,
                    "altitude_km": methane_row["altitude_km"],
                    "approx_nadir_km_per_pixel": methane_row["altitude_km"] * 0.0006727,
                    "description": methane_row["rationale_desc"],
                }
            )
    return pairs


def all_combinations(
    methane: list[dict[str, Any]],
    colors_by_orbit: dict[int, list[dict[str, Any]]],
    maximum_gap: float,
) -> list[tuple[str, str, float]]:
    output: list[tuple[str, str, float]] = []
    for methane_row in methane:
        for rgb in colors_by_orbit.get(methane_row["orbit"], []):
            gap = abs((rgb["start_dt"] - methane_row["start_dt"]).total_seconds())
            if gap <= maximum_gap:
                output.append((methane_row["product_id"], rgb["product_id"], gap))
    return output


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    args = parse_args()
    project = args.project.resolve()
    index_dir = project / "data" / "phase3b" / "indexes"
    index_paths = [index_dir / f"JNOJNC_{number:04d}_INDEX.TAB" for number in range(1, 37)]
    missing = [str(path) for path in index_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing cached official indexes: {missing}")

    raw_rows: list[dict[str, Any]] = []
    for path in index_paths:
        raw_rows.extend(read_rows(path))
    products = deduplicate(raw_rows)
    products_by_pid = {row["product_id"]: row for row in products}
    colors_by_orbit: dict[int, list[dict[str, Any]]] = {}
    for row in products:
        if row["filter_code"] == "C" and row["target_name"] == "JUPITER":
            colors_by_orbit.setdefault(row["orbit"], []).append(row)

    thresholds: list[dict[str, object]] = []
    altitude_limits: list[float | None] = [20_000, 40_000, 60_000, 100_000, 200_000, None]
    gap_limits = [30, 60, 120, 180, 300, 600]
    for altitude in altitude_limits:
        methane = eligible_methane(products, maximum_altitude=altitude, maximum_orbit=46)
        for gap in gap_limits:
            pairs = nearest_pairs(methane, colors_by_orbit, gap)
            combinations = all_combinations(methane, colors_by_orbit, gap)
            thresholds.append(
                {
                    "maximum_orbit": 46,
                    "maximum_altitude_km": altitude,
                    "maximum_gap_seconds": gap,
                    "eligible_methane": len(methane),
                    "nearest_one_to_one_pairs": len(pairs),
                    "unique_rgb_partners": len({pair["rgb"] for pair in pairs}),
                    "all_time_eligible_combinations": len(combinations),
                    "methane_with_multiple_rgb_options": len(
                        {
                            methane_pid
                            for methane_pid, _, _ in combinations
                            if sum(1 for item in combinations if item[0] == methane_pid) > 1
                        }
                    ),
                }
            )

    strict_methane = eligible_methane(
        products, maximum_altitude=60_000, maximum_orbit=46
    )
    strict_pairs = nearest_pairs(strict_methane, colors_by_orbit, 180)
    strict_keys = {(pair["methane"], pair["rgb"]) for pair in strict_pairs}
    released = read_csv(project / "phase3b_core_pre_damage_candidates.csv")
    released_keys = {(row["methane_rdr_pid"], row["rgb_rdr_pid"]) for row in released}

    pair_qc = read_csv(project / "phase3b_core_pair_qc.csv")
    training = read_csv(project / "phase3b_training_candidates.csv")
    quarantine = read_csv(project / "phase3b_quarantine.csv")
    mission = read_csv(project / "phase3b_mission_candidates.csv")

    filter_counts: dict[str, int] = {}
    for row in products:
        if row["target_name"] == "JUPITER":
            filter_counts[row["filter_code"]] = filter_counts.get(row["filter_code"], 0) + 1

    # H/P products are derived global maps. Count their temporal pairability,
    # but keep them separate from independent observed M/C source pairs.
    h_rows = [
        row
        for row in products
        if row["filter_code"] == "H"
        and row["target_name"] == "JUPITER"
        and row["orbit"] <= 46
    ]
    p_by_orbit: dict[int, list[dict[str, Any]]] = {}
    for row in products:
        if (
            row["filter_code"] == "P"
            and row["target_name"] == "JUPITER"
            and row["orbit"] <= 46
        ):
            p_by_orbit.setdefault(row["orbit"], []).append(row)
    hp_pairs = nearest_pairs(h_rows, p_by_orbit, 180)

    strict_combinations = all_combinations(strict_methane, colors_by_orbit, 180)
    strict_primary = {(pair["methane"], pair["rgb"]) for pair in strict_pairs}
    option_counts: dict[str, int] = {}
    for methane_pid, _, _ in strict_combinations:
        option_counts[methane_pid] = option_counts.get(methane_pid, 0) + 1
    alternates_frame = pd.DataFrame(
        [
            {
                "methane_rdr_pid": methane_pid,
                "rgb_rdr_pid": rgb_pid,
                "orbit": products_by_pid[methane_pid]["orbit"],
                "gap_s": gap,
                "is_current_nearest_primary": (methane_pid, rgb_pid) in strict_primary,
                "rgb_options_for_methane": option_counts[methane_pid],
                "rgb_volume": f"JNOJNC_{products_by_pid[rgb_pid]['volume_number']:04d}",
                "rgb_relative_label_path": products_by_pid[rgb_pid][
                    "relative_label_path"
                ],
                "rgb_label_url": (
                    f"{PDS_ROOT}/JNOJNC_{products_by_pid[rgb_pid]['volume_number']:04d}/"
                    f"{products_by_pid[rgb_pid]['relative_label_path']}"
                ),
                "rgb_image_url": (
                    f"{PDS_ROOT}/JNOJNC_{products_by_pid[rgb_pid]['volume_number']:04d}/"
                    f"{products_by_pid[rgb_pid]['relative_label_path'][:-4]}.IMG"
                ),
                "rgb_label_md5_index": products_by_pid[rgb_pid][
                    "product_label_md5"
                ],
                "rgb_start_time": products_by_pid[rgb_pid]["start_time"],
            }
            for methane_pid, rgb_pid, gap in strict_combinations
        ]
    ).sort_values(["methane_rdr_pid", "gap_s", "rgb_rdr_pid"])
    alternates_output = project / "phase4_alternate_rgb_candidates.csv"
    alternates_frame.to_csv(alternates_output, index=False)

    universe_methane = eligible_methane(
        products, maximum_altitude=None, maximum_orbit=46
    )
    universe_pairs = nearest_pairs(universe_methane, colors_by_orbit, 180)
    universe_frame = pd.DataFrame(universe_pairs)
    universe_frame["in_strict_60k_core"] = universe_frame["altitude_km"] < 60_000
    universe_frame["under_100k"] = universe_frame["altitude_km"] < 100_000
    universe_frame["under_200k"] = universe_frame["altitude_km"] < 200_000
    universe_output = project / "phase4_pre_damage_pair_universe.csv"
    universe_frame.to_csv(universe_output, index=False)

    sensitivity_output = project / "phase4_pair_threshold_sensitivity.csv"
    pd.DataFrame(thresholds).to_csv(sensitivity_output, index=False)

    report = {
        "schema": "jovis-pair-completeness-audit/1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "official_index_volumes_scanned": 36,
        "raw_rdr_index_rows": len(raw_rows),
        "deduplicated_rdr_products": len(products),
        "jupiter_filter_counts": dict(sorted(filter_counts.items())),
        "strict_core": {
            "definition": {
                "maximum_orbit": 46,
                "maximum_altitude_km_exclusive": 60_000,
                "maximum_gap_seconds": 180,
                "target": "JUPITER",
                "methane_filter": "M",
                "rgb_filter": "C",
                "exclude_rationale_containing": "content free",
                "deduplication": "highest product version then newest volume copy",
            },
            "recomputed_pairs": len(strict_pairs),
            "released_pairs": len(released),
            "exact_key_match": strict_keys == released_keys,
            "missing_from_release": sorted(strict_keys - released_keys),
            "unexpected_in_release": sorted(released_keys - strict_keys),
            "unique_methane": len({row["methane_rdr_pid"] for row in released}),
            "unique_rgb": len({row["rgb_rdr_pid"] for row in released}),
            "orbits": len({int(row["orbit"]) for row in released}),
            "minimum_orbit": min(int(row["orbit"]) for row in released),
            "maximum_orbit": max(int(row["orbit"]) for row in released),
            "all_marked_pre_damage": all(
                camera_era(int(row["orbit"])) == "core_pre_damage" for row in released
            ),
        },
        "integrity_and_raw_qc": {
            "pair_qc_rows": len(pair_qc),
            "all_pair_status_validated": all(
                row.get("pair_status") == "validated" for row in pair_qc
            ),
            "all_methane_measured": all(
                row.get("methane_qc_status") == "measured" for row in pair_qc
            ),
            "all_rgb_measured": all(
                row.get("rgb_qc_status") == "measured" for row in pair_qc
            ),
            "raw_qc_pass": len(training),
            "raw_qc_quarantine": len(quarantine),
            "raw_qc_total": len(training) + len(quarantine),
            "raw_qc_partition_matches_core": len(training) + len(quarantine) == len(released),
        },
        "mission_pairs_by_era": pd.DataFrame(mission)
        .groupby("camera_era")
        .size()
        .to_dict(),
        "derived_map_products": {
            "pre_damage_h_products": len(h_rows),
            "pre_damage_h_p_nearest_pairs_within_180s": len(hp_pairs),
            "note": "H/P are derived global-map products, not additional independent physical observations.",
        },
        "threshold_sensitivity": thresholds,
        "generated_outputs": {
            "strict_rgb_options": str(alternates_output),
            "pre_damage_nearest_pair_universe": str(universe_output),
            "threshold_sensitivity": str(sensitivity_output),
        },
    }

    output = project / "phase4_pair_completeness_audit.json"
    output.write_text(json.dumps(report, indent=2, default=int) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, default=int))
    print(f"output={output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
