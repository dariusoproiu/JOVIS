#!/usr/bin/env python3
"""Download and checksum the validated pre-damage JunoCam RDR core."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import os
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    return parser.parse_args()


def md5_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def download_one(task: dict[str, Any]) -> dict[str, Any]:
    destination: Path = task["destination"]
    partial = destination.with_suffix(destination.suffix + ".part")
    destination.parent.mkdir(parents=True, exist_ok=True)
    expected_size = int(task["expected_size"])
    expected_md5 = str(task["expected_md5"]).lower()

    if destination.exists() and destination.stat().st_size == expected_size:
        actual_md5 = md5_file(destination)
        if actual_md5 == expected_md5:
            return {**task, "status": "verified_existing", "actual_md5": actual_md5}

    last_error: Exception | None = None
    for attempt in range(6):
        try:
            offset = partial.stat().st_size if partial.exists() else 0
            headers = {"User-Agent": "JOVIS-phase3b-download/1.0"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            response = requests.get(
                task["image_url"],
                headers=headers,
                timeout=(20, 180),
                stream=True,
                allow_redirects=True,
            )
            if response.status_code >= 500 or response.status_code == 429:
                raise requests.HTTPError(f"temporary HTTP {response.status_code}")
            response.raise_for_status()
            append = offset > 0 and response.status_code == 206
            mode = "ab" if append else "wb"
            with partial.open(mode) as handle:
                for chunk in response.iter_content(chunk_size=4 * 1024 * 1024):
                    if chunk:
                        handle.write(chunk)
            response.close()
            if partial.stat().st_size != expected_size:
                raise IOError(
                    f"size mismatch {partial.stat().st_size} != {expected_size}"
                )
            actual_md5 = md5_file(partial)
            if actual_md5 != expected_md5:
                raise IOError(f"MD5 mismatch {actual_md5} != {expected_md5}")
            os.replace(partial, destination)
            return {**task, "status": "downloaded_verified", "actual_md5": actual_md5}
        except (requests.RequestException, OSError) as exc:
            last_error = exc
            time.sleep(min(30, 2**attempt))
    return {**task, "status": "failed", "actual_md5": "", "error": str(last_error)}


def main() -> int:
    args = parse_args()
    project = args.project.resolve()
    inventory_path = project / "phase3b_core_product_inventory.csv"
    output_root = project / "data" / "phase3b" / "rdr"
    manifest_path = project / "data" / "phase3b" / "download_manifest.csv"

    inventory = pd.read_csv(inventory_path)
    rdr = inventory.loc[inventory["level"] == "rdr"].copy()
    tasks: list[dict[str, Any]] = []
    for _, row in rdr.iterrows():
        filename = Path(str(row["image_url"])).name
        tasks.append(
            {
                "pid": row["pid_expected"],
                "role": row["role"],
                "image_url": row["image_url"],
                "expected_size": int(row["expected_image_bytes"]),
                "expected_md5": row["image_md5"],
                "destination": output_root / str(row["role"]) / filename,
            }
        )

    results: list[dict[str, Any]] = []
    completed = 0
    total_bytes = sum(task["expected_size"] for task in tasks)
    verified_bytes = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        future_map = {executor.submit(download_one, task): task for task in tasks}
        for future in concurrent.futures.as_completed(future_map):
            result = future.result()
            results.append(result)
            completed += 1
            if result["status"] != "failed":
                verified_bytes += int(result["expected_size"])
            if completed % 10 == 0 or completed == len(tasks) or result["status"] == "failed":
                print(
                    f"completed={completed}/{len(tasks)} "
                    f"verified_bytes={verified_bytes}/{total_bytes} "
                    f"last={result['pid']} status={result['status']}",
                    flush=True,
                )

    serializable = []
    for result in results:
        row = dict(result)
        row["destination"] = str(Path(row["destination"]).relative_to(project))
        serializable.append(row)
    pd.DataFrame(serializable).sort_values(["role", "pid"]).to_csv(manifest_path, index=False)

    failures = [result for result in results if result["status"] == "failed"]
    print(f"files={len(results)}")
    print(f"failures={len(failures)}")
    print(f"verified_bytes={verified_bytes}")
    print(f"manifest={manifest_path}")
    return 0 if not failures else 2


if __name__ == "__main__":
    raise SystemExit(main())

