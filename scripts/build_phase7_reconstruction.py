"""Preserve the frozen reconstruction benchmark and add independently audited training views."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image, ImageDraw

from build_phase7_paired import coordinates
from phase7_geometry import (CATALOG, RELEASE, ROOT, SOURCES, csv_write, json_write,
                             longitude_delta, radiance_quality, rgb_preview, rows, splits, stretch)

DEST = RELEASE / "reconstruction"
FROZEN = ROOT / "data/annotation_first_experiment"
STAGES = ("native_scene_audit", "scene_audit", "scene_audit_shifted", "native_scene_audit_dense",
          "scene_audit_dense", "extended_scene_audit", "unresolved_scene_audit")


def get_arrays(path, sanitize=False):
    with np.load(path) as patch:
        observed = patch["observed"].astype(np.float32)
        valid = patch["valid_mask"].astype(bool)
        roi = patch["vortex_mask"].astype(bool) if "vortex_mask" in patch else np.zeros(valid.shape, bool)
    if observed.shape != (4, 128, 128) or valid.shape != (128, 128) or roi.shape != valid.shape:
        raise ValueError(f"Unexpected shapes in {path}")
    if not np.isfinite(observed).all() or np.any(roi & ~valid):
        raise ValueError(f"Invalid reconstruction sample {path}")
    in_range = ((observed > 0) & (observed < np.array([4000, 30000, 30000, 30000])[:, None, None])).all(axis=0)
    if np.any(valid & ~in_range):
        if not sanitize:
            raise ValueError(f"Radiance outside QC boundaries in {path}")
        valid &= in_range
        roi &= valid
    return observed, valid, roi


def candidates():
    for stage in STAGES:
        parent = SOURCES / stage
        for ledger in sorted((parent / "receipts").glob("*.csv")):
            for row in rows(ledger):
                if row["split"] != "train" or row["status"] != "verified_scene_pair":
                    continue
                method = "scene_audit" if stage.startswith("scene_audit") else "native_scene_audit"
                lon, lat, _ = coordinates(row, method)
                x, y = lon[64, 64], lat[64, 64]
                span = float(np.hypot(longitude_delta(lon, x), lat - y).max())
                yield parent / "windows" / row["file"], row["pair"], int(row["orbit"]), x, y, span, -1, stage
    entries = json.loads((CATALOG / "JVH_vortices.json").read_text())
    source = SOURCES / "native_audit"
    assignments = splits()
    for path in sorted(source.glob("*.npz")):
        row = json.loads(path.with_suffix(".json").read_text())
        orbit = int(row["orbit"])
        if assignments[orbit] != "train" or row["status"] != "local_registration_pass" or int(row["valid_pixels"]) < 4096:
            continue
        index = int(row["catalog_index"])
        entry = entries[index]
        span = row["km_per_pixel"] * 64 * np.sqrt(2) / 1100
        yield path, f"{row['methane']}__{row['rgb']}", orbit, entry["lon"], entry["lat"], span, index, "native_audit"


def features(rgb, mean, scale):
    red, green, blue = ((rgb - mean[:, None]) / scale[:, None])
    result = np.stack((np.ones(red.size), red, green, blue, red**2, green**2, blue**2,
                       red * green, red * blue, green * blue), axis=1)
    return result


def estimate(manifest, normalize):
    mean = np.array(normalize["mean"])[1:]
    scale = np.array(normalize["std"])[1:]
    matrices = np.zeros((10, 10))
    target = np.zeros(10)
    for row in manifest:
        if row["split"] != "train":
            continue
        observed, mask, _ = get_arrays(DEST / row["patch_path"])
        design = features(observed[1:, mask], mean, scale)
        matrices += design.T @ design
        target += design.T @ observed[0, mask]
    models = {n: np.linalg.lstsq(matrices[:n, :n], target[:n], rcond=None)[0] for n in (4, 10)}
    errors = defaultdict(lambda: np.zeros(4))
    for row in manifest:
        if row["split"] == "train":
            continue
        observed, mask, roi = get_arrays(DEST / row["patch_path"])
        regions = [row["split"]]
        if row["split"] == "test":
            regions += ["frozen_12" if row["evaluation_set"] == "previous_74" else "additional_test",
                        "PJ" + str(row["orbit"])]
        design = features(observed[1:, mask], mean, scale)
        residual = np.stack([np.abs(observed[0, mask] - design[:, :n] @ fit) for n, fit in models.items()])
        for region in regions:
            errors[region] += (mask.sum(), *residual.sum(axis=1), roi.sum())
    summary = {k: dict(valid_pixels=int(v[0]), linear_mae=v[1] / v[0],
                       quadratic_mae=v[2] / v[0], labelled_vortex_pixels=int(v[3]))
               for k, v in errors.items()}
    json_write(DEST / "linear_quadratic_baselines.json", dict(rgb_mean=mean.tolist(), rgb_std=scale.tolist(),
               coefficients={str(n): model.tolist() for n, model in models.items()}, evaluations=summary))


def render(records):
    order = sorted(records, key=lambda row: (row["origin"], int(row["orbit"]), row["patch_path"]))
    for first in range(0, len(order), 24):
        group = order[first:first + 24]
        sheet = Image.new("RGB", (4 * 266, 151 * ((len(group) + 3) // 4)), "#faf9f5")
        labels = ImageDraw.Draw(sheet)
        for i, record in enumerate(group):
            observed, valid, _ = get_arrays(DEST / record["patch_path"])
            ch = stretch(observed[0], valid)
            image = np.stack((ch, ch, ch), axis=-1)
            image[~valid] = (52, 59, 70)
            x, y = i % 4 * 266, i // 4 * 151
            sheet.paste(rgb_preview(observed[1:], valid), (x, y))
            sheet.paste(Image.fromarray(image), (x + 130, y))
            labels.text((x + 2, y + 129), f"PJ{record['orbit']}  {record['origin']}  {int(valid.sum())} pixels", fill="black")
        sheet.save(DEST / "review" / f"addition_{first//24:03}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provisional", action="store_true")
    args = parser.parse_args()
    if not args.provisional:
        for folder in ("native_audit", *STAGES):
            if not (SOURCES / folder / "summary.json").is_file():
                raise RuntimeError(f"Awaiting {folder}")
    for folder in ("windows", "review"):
        (DEST / folder).mkdir(parents=True, exist_ok=True)
    records = []
    mask_repairs = []
    screening = []
    for row in rows(FROZEN / "manifest.csv"):
        origin = FROZEN / row["patch_path"]
        data, mask, roi = get_arrays(origin, sanitize=True)
        with np.load(origin) as before:
            removed = int(np.count_nonzero(before["valid_mask"]) - mask.sum())
        if mask.sum() < 1024:
            raise ValueError(f"Insufficient frozen support {origin}")
        noise, support = radiance_quality(data[0], mask)
        frozen_test = row["split"] == "test" and row["evaluation_set"] == "previous_74"
        if (noise > .18 or support < .65) and not frozen_test:
            screening.append(dict(row, reason="methane_noise_or_fragmentation",
                                  methane_noise_ratio=noise, core_fraction=support))
            continue
        target = DEST / row["patch_path"]
        if removed:
            if row["split"] == "test" and row["evaluation_set"] == "previous_74":
                raise ValueError(f"The frozen 12 would change: {origin}")
            np.savez_compressed(target, observed=data, valid_mask=mask, vortex_mask=roi)
            mask_repairs.append({"patch_path": row["patch_path"], "pixels_removed": removed})
        else:
            shutil.copyfile(origin, target)
            if hashlib.sha256(origin.read_bytes()).digest() != hashlib.sha256(target.read_bytes()).digest():
                raise ValueError(f"Frozen file changed during copy {origin}")
        records.append(dict(row, origin="frozen_rescreened" if removed else "frozen_reconstruction",
                            valid_pixels=int(mask.sum()), methane_noise_ratio=noise, core_fraction=support))
    used_exposures = {product for row in rows(FROZEN / "manifest.csv") for product in row["pair"].split("__")}
    added_views = defaultdict(list)
    disposition = Counter()
    additions = []
    for path, pair, orbit, lon, lat, extent, catid, cohort in candidates():
        if used_exposures.intersection(pair.split("__")):
            disposition["shares_frozen_exposure"] += 1
            continue
        covered = added_views[pair]
        if any(np.hypot(longitude_delta(lon, x), lat-y) < .75 * max(width, extent) for x, y, width in covered):
            disposition["overlaps_new_view"] += 1
            continue
        observed, valid, roi = get_arrays(path)
        if valid.sum() < 4096:
            disposition["insufficient_clean_overlap"] += 1
            continue
        noise, support = radiance_quality(observed[0], valid)
        if noise > .15 or support < .65:
            disposition["methane_noise_or_fragmentation"] += 1
            continue
        covered.append((lon, lat, extent))
        key = f"windows/new_{cohort}_{path.stem}.npz"
        np.savez_compressed(DEST / key, observed=observed, valid_mask=valid, vortex_mask=roi)
        row = dict(catalog_index=catid, pair=pair, orbit=orbit, split="train", color="", native_x="", native_y="",
                   patch_path=key, evaluation_set="added_training", origin=cohort, valid_pixels=int(valid.sum()), methane_noise_ratio=noise, core_fraction=support)
        additions.append(row)
        disposition[cohort] += 1
    records += additions
    total = np.zeros(4)
    squares = np.zeros(4)
    pixels = 0
    for row in records:
        if row["split"] == "train":
            observed, valid, _ = get_arrays(DEST / row["patch_path"])
            values = observed[:, valid].astype(float)
            pixels += values.shape[1]
            total += values.sum(axis=1)
            squares += (values**2).sum(axis=1)
    mean = total / pixels
    std = np.sqrt(squares / pixels - mean**2)
    normalization = dict(mean=mean.tolist(), std=std.tolist(), measured_training_pixels=pixels)
    json_write(DEST / "normalization.json", normalization)
    csv_write(DEST / "manifest.csv", records)
    csv_write(DEST / "additions.csv", additions, fields=list(records[0]))
    csv_write(DEST / "quality_exclusions.csv", screening,
              fields=[*rows(FROZEN / "manifest.csv")[0], "reason", "methane_noise_ratio", "core_fraction"])
    estimate(records, normalization)
    render(additions)
    summary = {}
    seen = {}
    for split in ("train", "validation", "test"):
        cohort = [r for r in records if r["split"] == split]
        for row in cohort:
            for source_id in row["pair"].split("__"):
                if seen.setdefault(source_id, split) != split:
                    raise ValueError(f"Source exposure crosses splits: {source_id}")
        summary[split] = dict(windows=len(cohort), pairs=len({r["pair"] for r in cohort}),
                              orbits=sorted({int(r["orbit"]) for r in cohort}))
    json_write(DEST / "summary.json", dict(splits=summary, additions=len(additions), dispositions=disposition,
                                           provisional=args.provisional, mask_repairs=mask_repairs,
                                           legacy_noise_or_support_exclusions=Counter(r["split"] for r in screening)))
    print(summary, dict(disposition), flush=True)


if __name__ == "__main__":
    main()
