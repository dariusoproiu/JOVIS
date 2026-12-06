"""Audit downloaded RDR associations using the existing JunoCam camera-pose workflow."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TEAM = ROOT.parent / "JOVIS_team_handoff/team"
sys.path.insert(0, str(TEAM))
import audit

SOURCES = ROOT / "data/phase5/annotation_first/native_collection"
DEST = ROOT / "data/phase7_sources/native_audit"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


@lru_cache(maxsize=32)
def local_observation(pid):
    with np.load(TEAM / "camera" / f"{pid}.npz") as poses:
        path = ROOT / INVENTORY[pid]["image"]
        image = np.memmap(path, dtype=">u2", mode="r", shape=tuple(poses["shape"]))
        bands = poses["bands"].tolist()
        frames = list(zip(poses["positions"], poses["rotations"]))
        return image, bands, dict(zip(bands, poses["cy"])), frames


def init():
    global INVENTORY, CATALOGUE
    INVENTORY = {row["pid"]: row for row in rows(SOURCES / "downloaded.csv")}
    CATALOGUE = json.loads((TEAM / "index/catalogue_geometry.json").read_text())
    audit.observation = local_observation


def screen(records):
    counts = Counter()
    for row in records:
        name = f"{row['methane']}__{row['rgb']}_{row['catalog_index']}"
        receipt = DEST / f"{name}.json"
        if receipt.is_file():
            counts["cached"] += 1
            continue
        try:
            result = audit.check(row, CATALOGUE, False, DEST)
            if result.get("methane_green") and float(result["methane_green"]) > 2:
                corrected = audit.check(row, CATALOGUE, True, DEST)
                corrected["uncorrected_status"] = result["status"]
                result = corrected
        except (OSError, ValueError, KeyError) as error:
            result = {"status": "source_error", "error": str(error)}
        result.update({key: row[key] for key in ("methane", "rgb", "orbit", "catalog_index", "min_estimated_diameter_px")})
        temporary = receipt.with_suffix(".partial")
        temporary.write_text(json.dumps(result, indent=2))
        temporary.replace(receipt)
        counts[result["status"]] += 1
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    jobs = defaultdict(list)
    for row in rows(SOURCES / "camera_centre_samples.csv"):
        if float(row["min_estimated_diameter_px"]) >= 8:
            jobs[(row["methane"], row["rgb"])].append(row)
    batches = sorted(jobs.values(), key=len, reverse=True)
    began = time.monotonic()
    total = Counter()
    print(f"{len(batches)} pairs, {sum(map(len, batches))} associations", flush=True)
    with ProcessPoolExecutor(args.workers, initializer=init) as executor:
        for index, counts in enumerate(executor.map(screen, batches), 1):
            total.update(counts)
            if index % 20 == 0:
                print(index, dict(total), round(time.monotonic() - began), flush=True)
    (DEST / "summary.json").write_text(json.dumps(total, indent=2))
    print(dict(total), round(time.monotonic() - began), flush=True)


if __name__ == "__main__":
    main()
