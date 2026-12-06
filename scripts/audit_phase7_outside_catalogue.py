"""Reproject and independently screen the 74 Phase 4B pairs outside JVH coverage."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import re
import subprocess
import sys
import time

from phase7_geometry import ROOT, SOURCES, json_write, rows

DEST = SOURCES / "outside_catalogue_audit"


def pending_pairs():
    return [r for r in rows(ROOT / "phase4b_final_manifest.csv")
            if r["usable_for_phase5"] == "true" and not 13 <= int(r["orbit"]) <= 36]


def project(pair):
    import reproject_methane_geometry as geometry
    geometry.BASE = DEST / "framelets"
    product_id = pair.split("__")[0]
    label = ROOT / "data/phase4/labels" / (product_id + ".LBL")
    if not label.is_file():
        fallback = sorted((ROOT / "data/phase3b_core/labels/rdr").glob(f"*_{product_id}.LBL"))
        if len(fallback) != 1:
            raise OSError(f"Cannot identify one exact PDS RDR label for {product_id}")
        label = fallback[0]
    text = label.read_text()
    actual_id = re.search(r'(?m)^PRODUCT_ID\s*=\s*"?([\w]+)', text)
    if actual_id is None or actual_id[1] != product_id:
        raise ValueError(f"PDS label {label.name} does not match {product_id}")
    explicit = re.search(r"INS-61504_DISTORTION_Y\s*=\s*(-?[\d.]+)", text)
    source = next((r for r in rows(DEST / "source_checksums.csv") if r["pid"] == product_id), None)
    if source is None or source["status"] != "verified":
        raise ValueError(f"No checksum-verified source image for {product_id}")
    geometry.correct(pair, preserve_native_camera=explicit is None, mask_high_tail=True,
                     source_label=label, source_image=ROOT / source["image"].replace(chr(92), "/"))


def process(row):
    from mosaic_limb_pilot import export
    import screen_phase7_scene_pairs as screening
    pair = row["pair"]
    receipt = DEST / "status" / f"{pair}.json"
    if receipt.is_file():
        prior = json.loads(receipt.read_text())
        if prior["status"] in ("eligible_windows", "no_windows_passed"):
            return prior
    stage = "projection"
    record = dict(pair=pair, orbit=int(row["orbit"]), status="running")
    try:
        log = DEST / "logs" / f"{pair}.log"
        reference = DEST / "projected" / f"{pair}.tif"
        original = Path(row["product"])
        strip_directory = DEST / "framelets" / pair
        if not reference.is_file():
            with log.open("ab") as stream:
                proc = subprocess.run(
                    ["wsl", "-d", "JOVIS-Ubuntu", "-u", "jovis", "--", "/opt/miniforge3/bin/conda",
                     "run", "-n", "isis", "python", "-u", "scripts/audit_phase7_outside_catalogue.py",
                     "--project-pair", pair],
                    cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, timeout=1600, check=False,
                )
            if proc.returncode:
                raise RuntimeError(f"ISIS exited with code {proc.returncode}; see {log.name}")
            stage = "mosaic"
            working = reference.with_suffix(".building.tif")
            export(strip_directory, working, original)
            working.replace(reference)
        stage = "grid_screen"
        results = []
        for offset, target in ((0, DEST / "grid_origin"), (64, DEST / "grid_shifted")):
            _, outcome = screening.process((pair, record["orbit"], strip_directory, reference,
                                             original, target, offset, "train"))
            results.append(outcome)
        totals = sum(results, Counter())
        record.update(status="eligible_windows" if totals["verified_scene_pair"] else "no_windows_passed",
                      framelets=len(list(strip_directory.glob("*/success"))), screen=dict(totals))
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        record.update(status="needs_retry", stage=stage, error=str(error))
    json_write(receipt, record)
    print(pair, record["status"], record.get("screen", record.get("error")), flush=True)
    return record


def retry_visible(row):
    import screen_phase7_scene_pairs as screening
    pair = row["pair"]
    reference = DEST / "projected" / f"{pair}.tif"
    outcome = Counter()
    if not reference.is_file():
        return dict(pair=pair, status="no_provenance_mosaic", screen={})
    strip_directory = DEST / "framelets" / pair
    original = Path(row["product"])
    try:
        for offset, target in ((0, DEST / "grid_rgb_retry"), (64, DEST / "grid_rgb_retry_shifted")):
            _, counts = screening.process((pair, int(row["orbit"]), strip_directory, reference,
                                           original, target, offset, "train", True))
            outcome.update(counts)
    except (OSError, ValueError, RuntimeError) as error:
        return dict(pair=pair, status="retry_error", screen=dict(outcome), error=str(error))
    status = "eligible_windows_after_rgb_correction" if outcome["verified_scene_pair"] else "no_windows_after_rgb_correction"
    return dict(pair=pair, status=status, screen=dict(outcome))


def dense_pass(row):
    import screen_phase7_scene_pairs as screening
    pair = row["pair"]
    reference = DEST / "projected" / f"{pair}.tif"
    if not reference.is_file():
        return dict(pair=pair, status="no_provenance_mosaic", screen={})
    seeds = tuple(DEST / kind for kind in ("grid_origin", "grid_shifted", "grid_rgb_retry", "grid_rgb_retry_shifted"))
    receipts = [d / "receipts" / f"{pair}.csv" for d in seeds]
    if not any(r["status"] == "verified_scene_pair" for p in receipts if p.is_file() for r in rows(p)):
        return dict(pair=pair, status="no_registered_seed", screen={})
    try:
        _, counts = screening.process((pair, int(row["orbit"]), DEST / "framelets" / pair, reference,
                                        Path(row["product"]), DEST / "grid_dense", None, "train", True, seeds))
    except (OSError, ValueError, RuntimeError) as error:
        return dict(pair=pair, status="dense_error", screen={}, error=str(error))
    return dict(pair=pair, status="eligible_windows" if counts["verified_scene_pair"] else "no_windows_passed",
                screen=dict(counts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-pair")
    parser.add_argument("--only-pair")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--skip", type=int, default=0)
    parser.add_argument("--rgb-retry", action="store_true")
    parser.add_argument("--dense", action="store_true")
    args = parser.parse_args()
    if args.project_pair:
        project(args.project_pair)
        return
    for folder in ("projected", "logs", "status", "grid_origin/receipts", "grid_origin/windows",
                   "grid_shifted/receipts", "grid_shifted/windows"):
        (DEST / folder).mkdir(parents=True, exist_ok=True)
    pairs = pending_pairs()[args.skip:]
    if args.only_pair:
        pairs = [row for row in pairs if row["pair"] == args.only_pair]
        if len(pairs) != 1:
            raise ValueError(f"No unique outside-catalogue pair {args.only_pair}")
    if args.limit:
        pairs = pairs[:args.limit]
    start = time.monotonic()
    if args.dense:
        for folder in ("receipts", "windows"):
            (DEST / "grid_dense" / folder).mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(args.workers) as executor:
            records = list(executor.map(dense_pass, pairs))
        counts = Counter(r["status"] for r in records)
        total = sum(r["screen"].get("verified_scene_pair", 0) for r in records)
        json_write(DEST / "dense_summary.json", dict(outcomes=counts, verified_grid_windows=total, pairs=records))
        print(dict(counts), total, flush=True)
        return
    if args.rgb_retry:
        for name in ("grid_rgb_retry", "grid_rgb_retry_shifted"):
            for folder in ("receipts", "windows"):
                (DEST / name / folder).mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(args.workers) as executor:
            records = list(executor.map(retry_visible, pairs))
        counts = Counter(r["status"] for r in records)
        total = sum(r["screen"].get("verified_scene_pair", 0) for r in records)
        json_write(DEST / "rgb_retry_summary.json", dict(outcomes=counts, verified_grid_windows=total, pairs=records))
        print(dict(counts), total, flush=True)
        return
    with ThreadPoolExecutor(args.workers) as executor:
        futures = [executor.submit(process, row) for row in pairs]
        for future in as_completed(futures):
            future.result()
    scope = {r["pair"] for r in pending_pairs()}
    records = [json.loads(p.read_text()) for p in sorted((DEST / "status").glob("*.json"))
               if p.stem in scope]
    outcomes = Counter(row["status"] for row in records)
    candidates = sum(row.get("screen", {}).get("verified_scene_pair", 0) for row in records)
    json_write(DEST / "summary.json", dict(total_pairs=len(pending_pairs()), processed=len(records),
                                           outcomes=outcomes, verified_grid_windows=candidates,
                                           seconds=round(time.monotonic()-start), pairs=records))
    print(dict(outcomes), candidates, flush=True)


if __name__ == "__main__":
    main()
