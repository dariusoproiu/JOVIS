#!/usr/bin/env python3
"""Build a current mission-wide JunoCam methane/RGB candidate catalogue."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import requests


PDS_ROOT = "https://planetarydata.jpl.nasa.gov/img/data/juno"
COLUMNS = [
    "volume_id", "standard_product_id", "data_set_id", "product_id",
    "start_time", "stop_time", "processing_level_id", "rationale_desc",
    "solar_distance", "spacecraft_altitude", "subspacecraft_latitude",
    "subspacecraft_longitude", "target_name", "relative_label_path",
    "product_creation_time", "product_label_md5",
]
PID_RE = re.compile(
    r"^JNCR_(?P<date>\d{7})_(?P<orbit>\d{2})(?P<filter>[A-Z])(?P<sequence>\d{5})_V(?P<version>\d{2})$"
)
NUMBER_RE = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-altitude-km", type=float, default=60000.0)
    parser.add_argument("--max-gap-seconds", type=float, default=180.0)
    return parser.parse_args()


def request_bytes(url: str) -> bytes:
    last_error: Exception | None = None
    for attempt in range(4):
        try:
            response = requests.get(
                url,
                timeout=(15, 120),
                headers={"User-Agent": "JOVIS-phase3b-index/1.0"},
            )
            if response.status_code >= 500 or response.status_code == 429:
                raise requests.HTTPError(f"temporary HTTP {response.status_code}")
            response.raise_for_status()
            return response.content
        except (requests.RequestException, OSError) as exc:
            last_error = exc
            if attempt == 3:
                break
            time.sleep(2**attempt)
    raise RuntimeError(f"request failed for {url}: {last_error}")


def fetch_index(item: tuple[str, Path]) -> Path:
    volume, destination = item
    if destination.exists() and destination.stat().st_size > 0:
        return destination
    url = f"{PDS_ROOT}/{volume}/INDEX/INDEX.TAB"
    payload = request_bytes(url)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(payload)
    return destination


def clean(value: str) -> str:
    return value.strip().strip('"').strip()


def number(value: str) -> float | None:
    match = NUMBER_RE.search(value)
    return float(match.group(0)) if match else None


def parse_time(value: str) -> datetime:
    return datetime.fromisoformat(clean(value).rstrip("Z"))


def camera_era(orbit: int) -> str:
    if orbit <= 46:
        return "core_pre_damage"
    if 47 <= orbit <= 56:
        return "exclude_documented_damage"
    if 57 <= orbit <= 73:
        return "post_anneal_review_required"
    return "late_radiation_review_required"


def read_rows(path: Path) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    with path.open("r", encoding="ascii", errors="replace", newline="") as handle:
        reader = csv.reader(handle)
        for values in reader:
            if len(values) != len(COLUMNS):
                raise ValueError(f"{path}: expected {len(COLUMNS)} columns, got {len(values)}")
            row = dict(zip(COLUMNS, values))
            product_id = clean(row["product_id"])
            match = PID_RE.match(product_id)
            if not match or clean(row["standard_product_id"]) != "JUNOCAM-RDR":
                continue
            orbit = int(match.group("orbit"))
            relative_label_path = clean(row["relative_label_path"])
            if "/" not in relative_label_path:
                relative_label_path = (
                    f"DATA/RDR/JUPITER/ORBIT_{orbit:02d}/{relative_label_path}"
                )
            output.append(
                {
                    **{key: clean(value) for key, value in row.items()},
                    "relative_label_path": relative_label_path,
                    "orbit": orbit,
                    "filter_code": match.group("filter"),
                    "sequence": int(match.group("sequence")),
                    "version": int(match.group("version")),
                    "logical_id": product_id.rsplit("_V", 1)[0],
                    "start_dt": parse_time(row["start_time"]),
                    "altitude_km": number(row["spacecraft_altitude"]),
                    "subspacecraft_latitude_deg": number(row["subspacecraft_latitude"]),
                    "subspacecraft_longitude_deg": number(row["subspacecraft_longitude"]),
                    "volume_number": int(clean(row["volume_id"]).rsplit("_", 1)[1]),
                }
            )
    return output


def main() -> int:
    args = parse_args()
    project = args.project.resolve()
    cache = project / "data" / "phase3b" / "indexes"
    volumes = [f"JNOJNC_{number:04d}" for number in range(1, 37)]
    items = [(volume, cache / f"{volume}_INDEX.TAB") for volume in volumes]

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        index_paths = list(executor.map(fetch_index, items))

    all_rows: list[dict[str, Any]] = []
    for path in index_paths:
        all_rows.extend(read_rows(path))

    # Volumes overlap. Keep the highest product version and newest volume copy.
    selected: dict[str, dict[str, Any]] = {}
    for row in all_rows:
        current = selected.get(row["logical_id"])
        rank = (row["version"], row["volume_number"])
        if current is None or rank > (current["version"], current["volume_number"]):
            selected[row["logical_id"]] = row

    products = list(selected.values())
    methane = [
        row for row in products
        if row["filter_code"] == "M"
        and row["target_name"] == "JUPITER"
        and row["altitude_km"] is not None
        and row["altitude_km"] < args.max_altitude_km
        and "content free" not in row["rationale_desc"].lower()
    ]
    colors_by_orbit: dict[int, list[dict[str, Any]]] = {}
    for row in products:
        if row["filter_code"] == "C" and row["target_name"] == "JUPITER":
            colors_by_orbit.setdefault(row["orbit"], []).append(row)

    pairs: list[dict[str, Any]] = []
    for methane_row in sorted(methane, key=lambda row: row["start_dt"]):
        colors = colors_by_orbit.get(methane_row["orbit"], [])
        if not colors:
            continue
        rgb = min(colors, key=lambda row: abs((row["start_dt"] - methane_row["start_dt"]).total_seconds()))
        gap = abs((rgb["start_dt"] - methane_row["start_dt"]).total_seconds())
        if gap > args.max_gap_seconds:
            continue
        era = camera_era(methane_row["orbit"])
        pairs.append(
            {
                "orbit": methane_row["orbit"],
                "camera_era": era,
                "core_radiation_safe": era == "core_pre_damage",
                "methane_rdr_pid": methane_row["product_id"],
                "rgb_rdr_pid": rgb["product_id"],
                "methane_time": methane_row["start_time"],
                "rgb_time": rgb["start_time"],
                "gap_s": gap,
                "description": methane_row["rationale_desc"],
                "altitude_km": methane_row["altitude_km"],
                "subspacecraft_latitude_deg": methane_row["subspacecraft_latitude_deg"],
                "subspacecraft_longitude_deg": methane_row["subspacecraft_longitude_deg"],
                "methane_volume": methane_row["volume_id"].replace("JNOJNC_000", "JNOJNC_00")
                if len(methane_row["volume_id"].rsplit("_", 1)[-1]) == 5 else methane_row["volume_id"],
                "methane_rdr_path": methane_row["relative_label_path"],
                "rgb_volume": rgb["volume_id"].replace("JNOJNC_000", "JNOJNC_00")
                if len(rgb["volume_id"].rsplit("_", 1)[-1]) == 5 else rgb["volume_id"],
                "rgb_rdr_path": rgb["relative_label_path"],
                "methane_label_md5_index": methane_row["product_label_md5"],
                "rgb_label_md5_index": rgb["product_label_md5"],
            }
        )

    # INDEX rows use JNOJNC_00036 while directory names use JNOJNC_0036.
    for pair in pairs:
        for field in ("methane_volume", "rgb_volume"):
            digits = int(pair[field].split("_")[-1])
            pair[field] = f"JNOJNC_{digits:04d}"

    output_all = project / "phase3b_mission_candidates.csv"
    output_core = project / "phase3b_core_pre_damage_candidates.csv"
    output_core_input = project / "phase3b_core_audit_input.csv"
    frame = pd.DataFrame(pairs)
    frame.to_csv(output_all, index=False)
    core = frame.loc[frame["core_radiation_safe"]].copy()
    core.to_csv(output_core, index=False)
    compatible = pd.DataFrame(
        {
            "orbit": core["orbit"],
            "pid": core["methane_rdr_pid"].str.replace("JNCR_", "JNCE_", n=1),
            "t": core["methane_time"],
            "desc_short": core["description"],
            "alt_km": core["altitude_km"],
            "sclat": core["subspacecraft_latitude_deg"],
            "sclon": core["subspacecraft_longitude_deg"],
            "rgb_pid": core["rgb_rdr_pid"].str.replace("JNCR_", "JNCE_", n=1),
            "gap_s": core["gap_s"],
            "rdr_vol": core["methane_volume"],
            "rdr_path": core["methane_rdr_path"],
            "rgb_rdr_vol": core["rgb_volume"],
            "rgb_rdr_path": core["rgb_rdr_path"],
        }
    )
    compatible.to_csv(output_core_input, index=False)

    print(f"volumes={len(volumes)}")
    print(f"raw_rdr_index_rows={len(all_rows)}")
    print(f"deduplicated_rdr_products={len(products)}")
    print(f"closeup_pairs={len(frame)}")
    print(f"core_pre_damage_pairs={int(frame['core_radiation_safe'].sum())}")
    print("pairs_by_era=")
    print(frame.groupby("camera_era").size().to_string())
    print(f"all_catalog={output_all}")
    print(f"core_catalog={output_core}")
    print(f"core_audit_input={output_core_input}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

