"""Validate all referenced Phase 7 assets and optionally build the portable training ZIP."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "data/phase7_release" if (ROOT / "data/phase7_release").exists() else ROOT
SPLITS = ("train", "validation", "test")


def inside(base, path):
    file = (base / path).resolve()
    if not file.is_relative_to(base.resolve()) or not file.is_file():
        raise ValueError(f"Missing or invalid asset {file}")
    return file


def register(names, key, split):
    if names.setdefault(key, split) != split:
        raise ValueError(f"Leakage across splits: {key}")


def detection(base, paired, flybys):
    manifest = base / "manifest.jsonl"
    assets = {manifest, base / "summary.json", *base.glob("review*.png"), *base.glob("review/*.png")}
    scenes, examples = Counter(), Counter()
    seen = set()
    exposure = {}
    catalogue = {}
    with manifest.open(encoding="utf-8") as source:
        for line in source:
            r = json.loads(line)
            if r["id"] in seen:
                raise ValueError(f"Repeated scene ID: {r['id']}")
            seen.add(r["id"])
            split = r["split"]
            register(flybys, r["orbit"], split)
            scenes[split] += 1
            examples[split, r["kind"]] += 1
            if paired:
                tensor = inside(base, r["tensor"])
                assets.add(tensor)
                for element in r["pair"].split("__"):
                    register(exposure, element, split)
                with np.load(tensor) as data:
                    valid, score, bands = data["input_valid_mask"], data["score_mask"], data["observed"]
                if bands.shape != (4, 128, 128) or score.shape != (128, 128) or valid.shape != score.shape:
                    raise ValueError(f"Unexpected paired tensor dimensions: {tensor}")
                if not np.isfinite(bands).all() or np.any(score & ~valid) or score.sum() < 3600:
                    raise ValueError(f"Invalid paired tensor or mask: {tensor}")
                if (bands[:, valid] <= 0).any() or (bands[:, valid] >= np.array([4000, 30000, 30000, 30000])[:, None]).any():
                    raise ValueError(f"Unsupported measured pixels in {tensor}")
            else:
                img_path = inside(base, r["image"])
                mask_path = inside(base, r["score_mask"])
                assets.update((img_path, mask_path))
                with Image.open(img_path) as image:
                    if image.size != (384, 384):
                        raise ValueError(f"Invalid RGB shape: {img_path}")
                    image.verify()
                with Image.open(mask_path) as image:
                    score = np.array(image).astype(bool)
                if score.shape != (384, 384) or score.mean() < .8:
                    raise ValueError(f"Invalid RGB score mask: {mask_path}")
            for obj in r["objects"]:
                register(catalogue, obj["catalogue_id"], split)
                x0, y0, x1, y1 = obj["box_xyxy"]
                if not (0 <= x0 < x1 < r["width"] and 0 <= y0 < y1 < r["height"]):
                    raise ValueError(f"Invalid catalogue box on {r['id']}")
                if paired and not score[round((y0+y1)/2), round((x0+x1)/2)]:
                    raise ValueError(f"Unscored positive centre on {r['id']}")
    if not all(scenes[k] for k in SPLITS):
        raise ValueError(f"Dataset has an empty split {base}")
    return assets, dict(scenes=scenes, types={" / ".join(k): v for k, v in examples.items()})


def reconstruction(base, flybys):
    manifest = base / "manifest.csv"
    assets = {manifest, base / "normalization.json", base / "summary.json",
              base / "linear_quadratic_baselines.json", base / "additions.csv",
              base / "quality_exclusions.csv", *base.glob("review/*.png")}
    all_exposures = {}
    counts = Counter()
    frozen = 0
    known = set()
    with manifest.open(encoding="utf-8", newline="") as stream:
        for r in csv.DictReader(stream):
            path = inside(base, r["patch_path"])
            if path in known:
                raise ValueError(f"Duplicated reconstruction window: {path}")
            known.add(path)
            assets.add(path)
            register(flybys, int(r["orbit"]), r["split"])
            for pds in r["pair"].split("__"):
                register(all_exposures, pds, r["split"])
            with np.load(path) as patch:
                obs = patch["observed"]
                mask = patch["valid_mask"].astype(bool)
                roi = patch["vortex_mask"].astype(bool)
            if obs.shape != (4, 128, 128) or mask.shape != (128, 128) or not np.isfinite(obs).all():
                raise ValueError(f"Unexpected shape or radiance at {path}")
            if mask.sum() < 1024 or np.any(roi & ~mask) or int(r["valid_pixels"]) != mask.sum():
                raise ValueError(f"Invalid reconstruction mask {path}")
            limits = np.array([4000, 30000, 30000, 30000])
            if (obs[:, mask] <= 0).any() or (obs[:, mask] >= limits[:, None]).any():
                raise ValueError(f"Reconstruction target mask includes unsupported radiance: {path}")
            if r["split"] == "test" and r["evaluation_set"] == "previous_74":
                old = ROOT / "data/annotation_first_experiment" / r["patch_path"]
                if old.is_file() and old.read_bytes() != path.read_bytes():
                    raise ValueError(f"Frozen test asset changed: {path}")
                frozen += 1
            counts[r["split"]] += 1
    if frozen != 12 or not all(counts[k] for k in SPLITS):
        raise ValueError("Reconstruction does not have the full benchmark or all three splits")
    return assets, dict(windows=counts, frozen_test_files=frozen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    base = args.dataset
    flybys = {}
    assets = set()
    report = {}
    for cohort, paired in (("detection_rgb", False), ("detection_paired", True)):
        files, report[cohort] = detection(base / cohort, paired, flybys)
        assets.update(files)
    files, report["reconstruction"] = reconstruction(base / "reconstruction", flybys)
    assets.update(files)
    report["flybys"] = {split: [orbit for orbit, value in sorted(flybys.items()) if value == split] for split in SPLITS}
    path = base / "VERIFICATION.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    if args.archive is None:
        return
    assets.update((path, base / "START_HERE.md", *[p for p in (base / "audit").glob("*") if p.is_file()]))
    tools = ("train_phase7_detector.py", "train_phase7_reconstruction.py",
             "train_phase6_unet_baseline.py", "verify_phase7_release.py")
    temp = args.archive.with_suffix(".partial")
    with zipfile.ZipFile(temp, "w", allowZip64=True) as archive:
        for item in sorted(assets):
            codec = zipfile.ZIP_DEFLATED if item.suffix.lower() in (".json", ".jsonl", ".csv", ".md") else zipfile.ZIP_STORED
            archive.write(item, item.relative_to(base).as_posix(), compress_type=codec)
        for name in tools:
            archive.write(ROOT / "scripts" / name, f"scripts/{name}", compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(temp) as archive:
        failed = archive.testzip()
        if failed:
            raise OSError(f"Invalid ZIP entry: {failed}")
        entries = len(archive.namelist())
    temp.replace(args.archive)
    with args.archive.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    args.archive.with_suffix(".sha256").write_text(f"{digest}  {args.archive.name}\n", encoding="ascii")
    print(f"Verified {entries} ZIP entries and SHA-256 {digest}", flush=True)


if __name__ == "__main__":
    main()
