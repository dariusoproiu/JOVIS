"""Build the screened reconstruction update and package the wider-gap detection evidence."""
import argparse
import csv
from datetime import datetime
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

import numpy as np

import build_phase7_reconstruction as reconstruction
from build_phase7_paired import coordinates
from phase7_geometry import (RELEASE, ROOT, SOURCES, csv_write, json_write, longitude_delta,
                             radiance_quality, rows)
from verify_phase7_release import reconstruction as verify_reconstruction

OUT = ROOT / "data/phase7_followup"
DATA = OUT / "reconstruction"
OUTSIDE = SOURCES / "outside_catalogue_audit"
WIDE_STAGES = ("wide_scene_audit", "long_scene_audit", "small_target_scene_audit")
OUTSIDE_GRIDS = ("grid_origin", "grid_shifted", "grid_rgb_retry", "grid_rgb_retry_shifted", "grid_dense")


def entries(parent, category, projected):
    by_pair = defaultdict(set)
    for path in (parent / "windows").glob("*.npz"):
        left, right = path.stem.split("__", maxsplit=1)
        rgb = "_".join(right.split("_", maxsplit=4)[:4])
        by_pair[f"{left}__{rgb}"].add(path.name)
    for pair, filenames in sorted(by_pair.items()):
        receipt = parent / "receipts" / f"{pair}.csv"
        if not receipt.is_file():
            continue
        for record in rows(receipt):
            if (record["status"] == "verified_scene_pair" and record["split"] == "train"
                    and record["file"] in filenames):
                yield parent / "windows" / record["file"], category, projected, record


def candidates():
    for stage in OUTSIDE_GRIDS:
        yield from entries(OUTSIDE / stage, f"outside_{stage}", True)
    for stage in WIDE_STAGES:
        yield from entries(SOURCES / stage, stage, False)


def fit(manifest):
    total = np.zeros(4)
    squares = np.zeros(4)
    pixels = 0
    for row in manifest:
        if row["split"] != "train":
            continue
        observed, mask, _ = reconstruction.get_arrays(DATA / row["patch_path"])
        measured = observed[:, mask].astype(float)
        total += measured.sum(axis=1)
        squares += (measured**2).sum(axis=1)
        pixels += measured.shape[1]
    mean = total / pixels
    std = np.sqrt(squares / pixels - mean**2)
    result = dict(mean=mean.tolist(), std=std.tolist(), measured_training_pixels=pixels)
    json_write(DATA / "normalization.json", result)
    reconstruction.estimate(manifest, result)


def build():
    for sub in ("windows", "review"):
        (DATA / sub).mkdir(parents=True, exist_ok=True)
    (OUT / "audit").mkdir(parents=True, exist_ok=True)
    reconstruction.DEST = DATA
    base = RELEASE / "reconstruction"
    original = rows(base / "manifest.csv")
    used = {product for row in original for product in row["pair"].split("__")}
    for row in original:
        source = base / row["patch_path"]
        target = DATA / row["patch_path"]
        shutil.copyfile(source, target)
        if target.read_bytes() != source.read_bytes():
            raise ValueError(f"Original benchmark asset differs from the verified release: {target}")
    decisions = []
    pool = defaultdict(list)
    for path, category, projected, r in candidates():
        entry = dict(pair=r["pair"], orbit=r["orbit"], origin=category, source=path.name,
                     disposition="", methane_noise_ratio="", core_fraction="")
        decisions.append(entry)
        if used.intersection(r["pair"].split("__")):
            entry["disposition"] = "shares_prior_source_exposure"
            continue
        observed, valid, _ = reconstruction.get_arrays(path)
        noise, support = radiance_quality(observed[0], valid)
        entry.update(methane_noise_ratio=noise, core_fraction=support)
        if noise > .15 or support < .65 or int(valid.sum()) < 4096:
            entry["disposition"] = "fails_noise_or_valid_context"
            continue
        lon, lat, _ = coordinates(r, "scene_audit" if projected else category)
        x, y = lon[64, 64], lat[64, 64]
        extent = float(np.hypot(longitude_delta(lon, x), lat - y).max())
        pool[r["pair"]].append((noise, -int(valid.sum()), path, entry, x, y, extent))
    additions = []
    for pair, views in sorted(pool.items()):
        accepted = []
        for noise, _, path, entry, lon, lat, extent in sorted(views, key=lambda a: a[:2]):
            if any(np.hypot(longitude_delta(lon, x), lat - y) < .75 * max(width, extent)
                   for x, y, width in accepted):
                entry["disposition"] = "overlaps_better_new_view"
                continue
            accepted.append((lon, lat, extent))
            entry["disposition"] = "admitted"
            observed, valid, roi = reconstruction.get_arrays(path)
            destination = f"windows/followup_{entry['origin']}_{path.name}"
            np.savez_compressed(DATA / destination, observed=observed, valid_mask=valid, vortex_mask=roi)
            additions.append(dict(catalog_index=-1, pair=pair, orbit=entry["orbit"], split="train",
                                  color="", native_x="", native_y="", patch_path=destination,
                                  evaluation_set="followup_training", origin=entry["origin"],
                                  valid_pixels=int(valid.sum()), methane_noise_ratio=noise,
                                  core_fraction=entry["core_fraction"]))
    fields = list(original[0])
    csv_write(DATA / "manifest.csv", original + additions, fields)
    csv_write(DATA / "additions.csv", [*rows(base / "additions.csv"), *additions], fields)
    csv_write(OUT / "audit/reconstruction_decisions.csv", decisions,
              fields=("pair", "orbit", "origin", "source", "disposition", "methane_noise_ratio", "core_fraction"))
    shutil.copyfile(base / "quality_exclusions.csv", DATA / "quality_exclusions.csv")
    fit(original + additions)
    if additions:
        reconstruction.render(additions)
    result = {"total": len(original + additions), "new_windows": len(additions),
              "new_pairs": len({r["pair"] for r in additions}),
              "new_flybys": sorted({int(r["orbit"]) for r in additions}),
              "by_source": Counter(r["origin"] for r in additions),
              "dispositions": Counter(r["disposition"] for r in decisions),
              "windows_by_split": Counter(r["split"] for r in original + additions)}
    json_write(DATA / "summary.json", result)
    print(result, flush=True)


def collect_reports():
    audit = OUT / "audit"
    reports = {"outside_catalogue": OUTSIDE / "summary.json",
               "outside_rgb_retry": OUTSIDE / "rgb_retry_summary.json",
               "outside_dense": OUTSIDE / "dense_summary.json",
               "wide_selection": SOURCES / "wide_pairs_summary.json",
               "long_selection": SOURCES / "long_pairs_summary.json",
               "wide_scene_screen": SOURCES / "wide_scene_audit/summary.json",
               "long_scene_screen": SOURCES / "long_scene_audit/summary.json",
               "smaller_target_selection": SOURCES / "small_targets_pairs_summary.json",
               "smaller_target_screen": SOURCES / "small_target_scene_audit/summary.json",
               "source_checksum_summary": OUTSIDE / "source_checksum_summary.json",
               "pj6_raw_quarantine": SOURCES / "pj6_raw_quarantine_probe/summary.json"}
    for key, path in reports.items():
        shutil.copyfile(path, audit / f"{key}.json")
    shutil.copyfile(SOURCES / "absolute_labels/absolute_coarse_to_fine.csv", audit / "absolute_coarse_to_fine.csv")
    shutil.copyfile(OUTSIDE / "source_checksums.csv", audit / "source_checksums.csv")
    shutil.copyfile(SOURCES / "absolute_labels/absolute_keypoints.csv", audit / "absolute_keypoints.csv")

    # Carry the observed acquisition time difference through to the handoff.
    exposure_times = {}
    for index in sorted((ROOT / "data/phase3b/indexes").glob("*_INDEX.TAB")):
        with index.open(newline="", encoding="ascii", errors="replace") as stream:
            for r in csv.reader(stream):
                pid = r[3].strip().strip('"') if len(r) > 4 else ""
                if pid.startswith("JNCR_"):
                    try:
                        exposure_times[pid] = datetime.fromisoformat(r[4].strip().strip('"').rstrip("Z"))
                    except ValueError:
                        continue

    def acquisition_gap(pair):
        first, second = pair.split("__")
        return abs((exposure_times[first] - exposure_times[second]).total_seconds())

    times = []
    for r in rows(DATA / "manifest.csv"):
        if r["evaluation_set"] == "followup_training":
            times.append(dict(dataset="reconstruction", sample=r["patch_path"], orbit=r["orbit"],
                              pair=r["pair"], gap_seconds=acquisition_gap(r["pair"])))
    for folder in ("detection_wide", "detection_long"):
        manifest = OUT / folder / "manifest.jsonl"
        with manifest.open(encoding="utf-8") as stream:
            for line in stream:
                r = json.loads(line)
                times.append(dict(dataset=folder, sample=r["tensor"], orbit=r["orbit"],
                                  pair=r["pair"], gap_seconds=acquisition_gap(r["pair"])))
    csv_write(audit / "new_sample_acquisition_gaps.csv", times,
              fields=("dataset", "sample", "orbit", "pair", "gap_seconds"))



def package(target):
    files, report = verify_reconstruction(DATA, {})
    print(report, flush=True)
    files.update((OUT / "START_HERE.md", *(OUT / "audit").glob("*")))
    for name in ("detection_wide", "detection_long"):
        folder = OUT / name
        if folder.is_dir():
            index = folder / "manifest.jsonl"
            summary = folder / "summary.json"
            files.update((index, summary))
            for line in index.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                tensor = folder / row["tensor"]
                with np.load(tensor) as data:
                    valid, score, bands = data["input_valid_mask"], data["score_mask"], data["observed"]
                if bands.shape != (4, 128, 128) or np.any(score & ~valid) or score.sum() < 3600:
                    raise ValueError(f"Unusable detection sensitivity tensor {tensor}")
                if not np.isfinite(bands).all() or (bands[:, valid] <= 0).any():
                    raise ValueError(f"Unusable detection sensitivity pixels {tensor}")
                files.add(tensor)
            files.update(p for p in (folder / "review").glob("*.png") if p.is_file())
    temporary = target.with_suffix(".partial")
    with zipfile.ZipFile(temporary, "w", allowZip64=True) as archive:
        for item in sorted(files):
            compress = zipfile.ZIP_DEFLATED if item.suffix in (".md", ".csv", ".json", ".jsonl") else zipfile.ZIP_STORED
            archive.write(item, item.relative_to(OUT).as_posix(), compress_type=compress)
        for script in ("train_phase7_reconstruction.py", "train_phase6_unet_baseline.py"):
            archive.write(ROOT / "scripts" / script, f"scripts/{script}")
    with zipfile.ZipFile(temporary) as archive:
        if archive.testzip() is not None:
            raise OSError("Archive verification failed")
        count = len(archive.namelist())
    temporary.replace(target)
    with target.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    target.with_suffix(".sha256").write_text(f"{checksum}  {target.name}\n", encoding="ascii")
    print(f"Verified {count} ZIP entries and SHA-256 {checksum}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--pack-only", action="store_true")
    args = parser.parse_args()
    if not args.pack_only:
        build()
        collect_reports()
    if args.archive:
        package(args.archive)


if __name__ == "__main__":
    main()
