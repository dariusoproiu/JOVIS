#!/usr/bin/env python3
"""Validate the JOVIS methane/RGB candidate catalogue against official PDS files."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import re
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import requests


PDS_ROOT = "https://planetarydata.jpl.nasa.gov/img/data/juno"
PID_RE = re.compile(r"^JNC[ER]_\d{7}_\d{2}[CM]\d{5}_V\d{2}$")
NUMBER_RE = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output-prefix", default="phase3")
    return parser.parse_args()


def clean_scalar(value: str | None) -> str:
    if value is None:
        return ""
    value = value.strip()
    if value.startswith("(") and value.endswith(")"):
        value = value[1:-1].strip()
    value = value.strip('"').strip("'")
    return value


def normalize_filter(value: str | None) -> str:
    if not value:
        return ""
    quoted = re.findall(r"['\"]([^'\"]+)['\"]", value)
    return ",".join(quoted) if quoted else clean_scalar(value).replace(" ", "")


def as_number(value: str | None) -> float | None:
    if not value:
        return None
    match = NUMBER_RE.search(value)
    return float(match.group(0)) if match else None


def as_int(value: str | None) -> int | None:
    number = as_number(value)
    return int(number) if number is not None else None


def parse_time(value: str | None) -> datetime | None:
    value = clean_scalar(value)
    if not value or value == "N/A":
        return None
    return datetime.fromisoformat(value.rstrip("Z"))


def parse_label(text: str) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw_line in text.splitlines():
        match = re.match(r"^\s*([A-Z0-9_:^]+)\s*=\s*(.*?)\s*$", raw_line)
        if match and match.group(1) not in values:
            values[match.group(1)] = match.group(2)
    return values


def request_with_retry(method: str, url: str, *, stream: bool = False) -> requests.Response:
    last_error: Exception | None = None
    for attempt in range(4):
        try:
            response = requests.request(
                method,
                url,
                timeout=(15, 90),
                allow_redirects=True,
                stream=stream,
                headers={"User-Agent": "JOVIS-phase3-audit/1.0"},
            )
            if response.status_code >= 500 or response.status_code == 429:
                response.close()
                raise requests.HTTPError(f"temporary HTTP {response.status_code}")
            return response
        except (requests.RequestException, OSError) as exc:
            last_error = exc
            if attempt == 3:
                break
            time.sleep(2**attempt)
    raise RuntimeError(f"request failed for {url}: {last_error}")


def fetch_label(item: tuple[str, Path]) -> tuple[str, Path, int, str]:
    url, destination = item
    if destination.exists() and destination.stat().st_size > 0:
        text = destination.read_text(encoding="ascii", errors="replace")
        return url, destination, 200, text
    response = request_with_retry("GET", url)
    status = response.status_code
    text = response.text if status == 200 else ""
    response.close()
    if status == 200:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(text, encoding="ascii", newline="\n")
    return url, destination, status, text


def check_image(url: str) -> tuple[str, int, int | None, str]:
    try:
        response = request_with_retry("HEAD", url, stream=True)
        status = response.status_code
        length_raw = response.headers.get("Content-Length")
        length = int(length_raw) if length_raw and length_raw.isdigit() else None
        content_type = response.headers.get("Content-Type", "")
        response.close()
        return url, status, length, content_type
    except Exception as exc:  # retain the row and report the network failure
        return url, 0, None, f"ERROR: {exc}"


def label_url(volume: str, relative_path: str) -> str:
    return f"{PDS_ROOT}/{volume}/{relative_path}"


def edr_path_from_rdr(relative_path: str, edr_pid: str) -> str:
    parent = relative_path.replace("/RDR/", "/EDR/").rsplit("/", 1)[0]
    return f"{parent}/{edr_pid}.LBL"


def expected_image_bytes(label: dict[str, str]) -> int | None:
    records = as_int(label.get("FILE_RECORDS"))
    record_bytes = as_int(label.get("RECORD_BYTES"))
    return records * record_bytes if records is not None and record_bytes is not None else None


def compression_class(value: str) -> str:
    if value == "HUFFMAN":
        return "lossless"
    if value == "INTEGER COSINE TRANSFORM":
        return "lossy"
    if value == "NONE":
        return "uncompressed"
    return "unknown"


def main() -> int:
    args = parse_args()
    project = args.project.resolve()
    source_csv = args.source.resolve() if args.source else project / "closeup_methane_13_36.csv"
    prefix = args.output_prefix
    cache_root = project / "data" / prefix / "labels"
    output_catalog = project / f"{prefix}_catalog_audit.csv"
    output_products = project / f"{prefix}_product_inventory.csv"
    output_shortlist = project / f"{prefix}_metadata_shortlist.csv"

    source = pd.read_csv(source_csv, dtype={"orbit": int})
    required = {
        "orbit", "pid", "t", "desc_short", "alt_km", "sclat", "sclon",
        "rgb_pid", "gap_s", "rdr_vol", "rdr_path", "rgb_rdr_vol",
        "rgb_rdr_path",
    }
    missing_columns = sorted(required - set(source.columns))
    if missing_columns:
        raise ValueError(f"missing required columns: {missing_columns}")

    product_specs: dict[str, dict[str, Any]] = {}
    pair_specs: list[dict[str, Any]] = []

    for index, row in source.iterrows():
        pair: dict[str, Any] = {"source_row": index + 2, **row.to_dict()}
        for role, pid_col, vol_col, path_col in (
            ("methane", "pid", "rdr_vol", "rdr_path"),
            ("rgb", "rgb_pid", "rgb_rdr_vol", "rgb_rdr_path"),
        ):
            edr_pid = str(row[pid_col])
            rdr_pid = edr_pid.replace("JNCE_", "JNCR_", 1)
            volume = str(row[vol_col])
            rdr_path = str(row[path_col])
            edr_path = edr_path_from_rdr(rdr_path, edr_pid)
            for level, pid, relative_path in (
                ("rdr", rdr_pid, rdr_path),
                ("edr", edr_pid, edr_path),
            ):
                url = label_url(volume, relative_path)
                cache_name = f"{volume}_{pid}.LBL"
                spec = {
                    "role": role,
                    "level": level,
                    "pid_expected": pid,
                    "volume": volume,
                    "relative_path": relative_path,
                    "label_url": url,
                    "cache_path": cache_root / level / cache_name,
                }
                product_specs.setdefault(url, spec)
                pair[f"{role}_{level}_url"] = url
        pair_specs.append(pair)

    label_items = [(url, spec["cache_path"]) for url, spec in product_specs.items()]
    fetched: dict[str, tuple[Path, int, str]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        for url, destination, status, text in executor.map(fetch_label, label_items):
            fetched[url] = (destination, status, text)

    inventory: list[dict[str, Any]] = []
    image_urls: dict[str, str] = {}
    parsed_by_url: dict[str, dict[str, str]] = {}
    for url, spec in product_specs.items():
        destination, status, text = fetched[url]
        label = parse_label(text) if status == 200 else {}
        parsed_by_url[url] = label
        file_name = clean_scalar(label.get("FILE_NAME"))
        image_url = url.rsplit("/", 1)[0] + "/" + file_name if file_name else ""
        if spec["level"] == "rdr" and image_url:
            image_urls[url] = image_url
        inventory.append(
            {
                **{k: v for k, v in spec.items() if k != "cache_path"},
                "label_http_status": status,
                "label_cache": str(destination.relative_to(project)) if status == 200 else "",
                "product_id_label": clean_scalar(label.get("PRODUCT_ID")),
                "product_id_matches": clean_scalar(label.get("PRODUCT_ID")) == spec["pid_expected"],
                "standard_product_id": clean_scalar(label.get("STANDARD_DATA_PRODUCT_ID")),
                "dataset_id": clean_scalar(label.get("DATA_SET_ID")),
                "target": clean_scalar(label.get("TARGET_NAME")),
                "orbit_label": as_int(label.get("ORBIT_NUMBER")),
                "filter": normalize_filter(label.get("FILTER_NAME")),
                "start_time": clean_scalar(label.get("START_TIME")),
                "stop_time": clean_scalar(label.get("STOP_TIME")),
                "exposure_ms": as_number(label.get("EXPOSURE_DURATION")),
                "compression_type": clean_scalar(label.get("COMPRESSION_TYPE")),
                "sample_bit_mode": clean_scalar(label.get("SAMPLE_BIT_MODE_ID")),
                "lines": as_int(label.get("LINES")),
                "line_samples": as_int(label.get("LINE_SAMPLES")),
                "sample_bits": as_int(label.get("SAMPLE_BITS")),
                "expected_image_bytes": expected_image_bytes(label),
                "image_md5": clean_scalar(label.get("MD5_CHECKSUM")),
                "image_url": image_url,
                "label_sha256": hashlib.sha256(text.encode("ascii", errors="replace")).hexdigest()
                if text else "",
            }
        )

    image_checks: dict[str, tuple[int, int | None, str]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        for image_url, status, length, content_type in executor.map(check_image, image_urls.values()):
            image_checks[image_url] = (status, length, content_type)

    inventory_by_url = {item["label_url"]: item for item in inventory}
    for label_ref, image_url in image_urls.items():
        status, length, content_type = image_checks[image_url]
        item = inventory_by_url[label_ref]
        item["image_http_status"] = status
        item["image_content_length"] = length
        item["image_content_type"] = content_type
        expected = item["expected_image_bytes"]
        item["image_size_matches_label"] = length == expected if length is not None and expected is not None else ""
    for item in inventory:
        item.setdefault("image_http_status", "")
        item.setdefault("image_content_length", "")
        item.setdefault("image_content_type", "")
        item.setdefault("image_size_matches_label", "")

    rgb_usage = Counter(str(row["rgb_pid"]) for row in pair_specs)
    audited_pairs: list[dict[str, Any]] = []
    for pair in pair_specs:
        products = {
            key: inventory_by_url[pair[f"{key}_url"]]
            for key in ("methane_rdr", "methane_edr", "rgb_rdr", "rgb_edr")
        }
        methane = parsed_by_url[pair["methane_rdr_url"]]
        rgb = parsed_by_url[pair["rgb_rdr_url"]]
        methane_time = parse_time(methane.get("START_TIME"))
        rgb_time = parse_time(rgb.get("START_TIME"))
        computed_gap = abs((rgb_time - methane_time).total_seconds()) if methane_time and rgb_time else None
        gap_error = abs(computed_gap - float(pair["gap_s"])) if computed_gap is not None else None
        latitude = as_number(methane.get("SUB_SPACECRAFT_LATITUDE"))
        if latitude is None:
            latitude_region = "unknown"
        elif latitude >= 50:
            latitude_region = "north_polar"
        elif latitude <= -50:
            latitude_region = "south_polar"
        else:
            latitude_region = "mid_latitude"

        flags: list[str] = []
        if computed_gap is not None and computed_gap > 120:
            flags.append("long_time_gap_gt_120s")
        if rgb_usage[str(pair["rgb_pid"])] > 1:
            flags.append("rgb_partner_reused")
        methane_compression = clean_scalar(methane.get("COMPRESSION_TYPE"))
        rgb_compression = clean_scalar(rgb.get("COMPRESSION_TYPE"))
        if compression_class(methane_compression) == "lossy":
            flags.append("methane_lossy_ict")
        if compression_class(rgb_compression) == "lossy":
            flags.append("rgb_lossy_ict")

        methane_latitude = as_number(methane.get("SUB_SPACECRAFT_LATITUDE"))
        methane_longitude = as_number(methane.get("SUB_SPACECRAFT_LONGITUDE"))
        rgb_latitude = as_number(rgb.get("SUB_SPACECRAFT_LATITUDE"))
        rgb_longitude = as_number(rgb.get("SUB_SPACECRAFT_LONGITUDE"))
        latitude_delta = (
            abs(rgb_latitude - methane_latitude)
            if rgb_latitude is not None and methane_latitude is not None else None
        )
        longitude_delta = None
        if rgb_longitude is not None and methane_longitude is not None:
            raw_delta = abs(rgb_longitude - methane_longitude) % 360
            longitude_delta = min(raw_delta, 360 - raw_delta)

        validation_checks = [
            all(product["label_http_status"] == 200 for product in products.values()),
            all(product["product_id_matches"] is True for product in products.values()),
            products["methane_rdr"]["filter"] == "METHANE",
            products["rgb_rdr"]["filter"] == "BLUE,GREEN,RED",
            all(product["target"] == "JUPITER" for product in products.values()),
            all(product["orbit_label"] == int(pair["orbit"]) for product in products.values()),
            products["methane_rdr"]["image_http_status"] == 200,
            products["rgb_rdr"]["image_http_status"] == 200,
            products["methane_rdr"]["image_size_matches_label"] is True,
            products["rgb_rdr"]["image_size_matches_label"] is True,
            gap_error is not None and gap_error <= 0.01,
        ]
        pair_status = "validated" if all(validation_checks) else "invalid_or_unresolved"
        if pair_status != "validated":
            flags.append("catalog_validation_failed")

        if compression_class(methane_compression) == "lossless" and compression_class(rgb_compression) == "lossless":
            metadata_priority = "A_both_lossless"
        elif compression_class(methane_compression) == "lossless":
            metadata_priority = "B_methane_lossless"
        else:
            metadata_priority = "C_methane_lossy"
        strict_pilot_candidate = (
            metadata_priority == "A_both_lossless"
            and computed_gap is not None
            and computed_gap <= 120
            and rgb_usage[str(pair["rgb_pid"])] == 1
        )

        audited_pairs.append(
            {
                "source_row": pair["source_row"],
                "orbit": int(pair["orbit"]),
                "methane_edr_pid": pair["pid"],
                "methane_rdr_pid": products["methane_rdr"]["pid_expected"],
                "rgb_edr_pid": pair["rgb_pid"],
                "rgb_rdr_pid": products["rgb_rdr"]["pid_expected"],
                "description": pair["desc_short"],
                "pair_status": pair_status,
                "metadata_priority": metadata_priority,
                "strict_pilot_candidate": strict_pilot_candidate,
                "flags": ";".join(flags),
                "csv_gap_s": float(pair["gap_s"]),
                "computed_gap_s": computed_gap,
                "gap_error_s": gap_error,
                "rgb_partner_use_count": rgb_usage[str(pair["rgb_pid"])],
                "methane_time": products["methane_rdr"]["start_time"],
                "rgb_time": products["rgb_rdr"]["start_time"],
                "methane_exposure_ms": products["methane_rdr"]["exposure_ms"],
                "rgb_exposure_ms": products["rgb_rdr"]["exposure_ms"],
                "methane_compression": methane_compression,
                "methane_compression_class": compression_class(methane_compression),
                "rgb_compression": rgb_compression,
                "rgb_compression_class": compression_class(rgb_compression),
                "methane_sample_bit_mode": products["methane_rdr"]["sample_bit_mode"],
                "rgb_sample_bit_mode": products["rgb_rdr"]["sample_bit_mode"],
                "methane_lines": products["methane_rdr"]["lines"],
                "rgb_lines": products["rgb_rdr"]["lines"],
                "line_samples": products["methane_rdr"]["line_samples"],
                "sample_bits": products["methane_rdr"]["sample_bits"],
                "methane_image_bytes": products["methane_rdr"]["image_content_length"],
                "rgb_image_bytes": products["rgb_rdr"]["image_content_length"],
                "altitude_km_label": as_number(methane.get("SPACECRAFT_ALTITUDE")),
                "rgb_altitude_km_label": as_number(rgb.get("SPACECRAFT_ALTITUDE")),
                "subspacecraft_latitude": methane_latitude,
                "subspacecraft_longitude": methane_longitude,
                "rgb_subspacecraft_latitude": rgb_latitude,
                "rgb_subspacecraft_longitude": rgb_longitude,
                "viewpoint_latitude_delta_deg": latitude_delta,
                "viewpoint_longitude_delta_deg": longitude_delta,
                "latitude_region": latitude_region,
                "methane_rdr_label_url": pair["methane_rdr_url"],
                "rgb_rdr_label_url": pair["rgb_rdr_url"],
                "methane_edr_label_url": pair["methane_edr_url"],
                "rgb_edr_label_url": pair["rgb_edr_url"],
            }
        )

    inventory_fields = list(inventory[0].keys())
    with output_products.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=inventory_fields)
        writer.writeheader()
        writer.writerows(sorted(inventory, key=lambda item: (item["orbit_label"] or -1, item["pid_expected"], item["level"])))
    audited_frame = pd.DataFrame(audited_pairs)
    audited_frame.to_csv(output_catalog, index=False)
    shortlist_columns = [
        "orbit", "methane_rdr_pid", "rgb_rdr_pid", "description",
        "computed_gap_s", "methane_exposure_ms", "rgb_exposure_ms",
        "altitude_km_label", "subspacecraft_latitude",
        "viewpoint_latitude_delta_deg", "viewpoint_longitude_delta_deg",
        "methane_rdr_label_url", "rgb_rdr_label_url",
    ]
    audited_frame.loc[audited_frame["strict_pilot_candidate"], shortlist_columns].to_csv(
        output_shortlist, index=False
    )

    validated = sum(pair["pair_status"] == "validated" for pair in audited_pairs)
    print(f"products={len(inventory)}")
    print(f"pairs={len(audited_pairs)}")
    print(f"validated_pairs={validated}")
    print(f"catalog={output_catalog}")
    print(f"inventory={output_products}")
    print(f"shortlist={output_shortlist}")
    return 0 if validated == len(audited_pairs) else 2


if __name__ == "__main__":
    raise SystemExit(main())

