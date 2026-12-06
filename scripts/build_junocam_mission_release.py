"""Publish checked mission pairs, source masks, and a matched reconstruction update."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

import numpy as np
from PIL import Image, ImageDraw

import build_phase7_followup as followup
from phase7_geometry import (ROOT, SOURCES, csv_write, json_write, longitude_delta, radiance_quality,
                             rgb_preview, rows, stretch)
from verify_phase7_release import reconstruction as verify_reconstruction

SOURCE = SOURCES / "mission_search"
OUT = ROOT / "data/phase7_mission_release"
PARENT = ROOT / "data/phase7_followup/reconstruction"
DATA = OUT / "reconstruction"
STAGES = ("native_audit_local", "native_audit_priority", "native_audit")
FIELD_NAMES = ("pair", "orbit", "split", "gap_seconds", "latitude", "longitude_west", "scale_km",
               "usable_pixels", "noise_ratio", "core_fraction", "shift_xy", "sample", "subset", "stage")


def eligible_views():
    groups = defaultdict(list)
    for name in STAGES:
        parent = SOURCE / name
        for path in (parent / "receipts").glob("*.csv"):
            for record in rows(path):
                if record["status"] == "verified_scene_pair":
                    groups[record["pair"]].append((name, parent / "windows" / record["file"], record))
    return groups


def audit_window(path):
    with np.load(path) as patch:
        observed = patch["observed"].astype(np.float32)
        valid = patch["valid_mask"].astype(bool)
        frames = patch["source_frames"]
        aligned = patch["aligned_quadrants"].astype(bool)
    if observed.shape != (4,128,128) or frames.shape != observed.shape or valid.shape != (128,128):
        raise ValueError(f"Unusable measured shape in {path}")
    if not np.isfinite(observed).all() or np.any(valid & ~aligned) or np.any(frames[:,valid] <= 0):
        raise ValueError(f"Invalid framelet or registration provenance in {path}")
    measured = observed[:,valid]
    limits = np.array([4000,30000,30000,30000])
    if np.any(measured <= 0) or np.any(measured >= limits[:,None]):
        raise ValueError(f"Invalid measured radiance in {path}")
    return observed, valid, frames, aligned


def exposure_pair(pair):
    return tuple(product.rsplit("_V", 1)[0] for product in pair.split("__"))


def stage_assets():
    for path in (OUT / "paired_windows", OUT / "review", OUT / "audit", DATA / "windows"):
        path.mkdir(parents=True, exist_ok=True)
    records = rows(PARENT / "manifest.csv")
    already = {exposure_pair(r["pair"]) for r in records}
    for release in (ROOT / "data/phase7_release", ROOT / "data/phase7_followup"):
        for dataset in release.glob("detection_*"):
            manifest = dataset / "manifest.jsonl"
            if dataset.name == "detection_rgb" or not manifest.is_file():
                continue
            with manifest.open(encoding="utf-8") as stream:
                already.update(exposure_pair(json.loads(line)["pair"]) for line in stream)
    heldout_exposures = {product for row in records if row["split"] != "train" for product in exposure_pair(row["pair"])}
    for row in records:
        source = PARENT / row["patch_path"]
        target = DATA / row["patch_path"]
        shutil.copyfile(source, target)
        if row["split"] != "train" and source.read_bytes() != target.read_bytes():
            raise ValueError(f"Held-out asset changed: {target}")
    paired = []
    additions = []
    decisions = Counter()
    review_exclude = OUT / "audit/visual_exclusions.csv"
    rejected = {r["sample"] for r in rows(review_exclude)} if review_exclude.is_file() else set()
    previous_measured = PARENT.parent / "pair_windows.csv"
    if previous_measured.is_file():
        already.update(exposure_pair(r["pair"]) for r in rows(previous_measured))
    for pair, views in sorted(eligible_views().items()):
        if exposure_pair(pair) in already:
            continue
        ranked = []
        for stage, source, row in views:
            if source.name in rejected:
                decisions["visual_exclusion"] += 1
                continue
            observed, valid, _, _ = audit_window(source)
            noise, core = radiance_quality(observed[0], valid)
            n = int(valid.sum())
            if n < 4096 or noise > .15 or core < .65:
                decisions["failed_release_gate"] += 1
                continue
            ranked.append((-n, noise, -core, source.name, stage, source, row))
        selected = []
        for neg_pixels, noise, neg_core, _, stage, source, row in sorted(ranked,key=lambda a:a[:4]):
            lat, lon, scale = map(float,(row["latitude"],row["longitude_west"],row["scale_km"]))
            overlaps = any(np.hypot(longitude_delta(lon,x)*np.cos(np.deg2rad(lat)),lat-y)*1247 <
                           64*max(scale,z) for x,y,z in selected)
            if overlaps:
                decisions["overlapping_view"] += 1
                continue
            if len(selected) >= 3:
                decisions["retained_representative_views"] += 1
                continue
            selected.append((lon,lat,scale))
            observed, valid, frames, aligned = audit_window(source)
            observed[:, ~valid] = 0
            gap = float(row["gap_seconds"])
            main = gap <= 180
            sample = f"paired_windows/{source.name}"
            np.savez_compressed(OUT / sample,observed=observed,valid_mask=valid,
                                source_frames=frames,aligned_quadrants=aligned)
            paired.append(dict(pair=pair, orbit=row["orbit"], split=row["split"], gap_seconds=gap,
                               latitude=lat, longitude_west=lon, scale_km=scale, usable_pixels=-neg_pixels,
                               noise_ratio=noise, core_fraction=-neg_core, shift_xy=f'{row["dx"]},{row["dy"]}',
                               sample=sample, subset="close" if main else "wider_gap_sensitivity", stage=stage))
            if main and row["split"]=="train" and heldout_exposures.isdisjoint(exposure_pair(pair)):
                path = f"windows/mission_{source.name}"
                np.savez_compressed(DATA/path,observed=observed,valid_mask=valid,vortex_mask=np.zeros_like(valid))
                additions.append(dict(catalog_index=-1,pair=pair,orbit=row["orbit"],split="train",
                                      color="",native_x="",native_y="",patch_path=path,
                                      evaluation_set="mission_training",origin=stage,valid_pixels=-neg_pixels,
                                      methane_noise_ratio=noise,core_fraction=-neg_core))
    csv_write(OUT / "pair_windows.csv",paired,FIELD_NAMES)
    original_fields=list(records[0])
    csv_write(DATA/"manifest.csv",records+additions,original_fields)
    csv_write(DATA/"additions.csv",rows(PARENT/"additions.csv")+additions,original_fields)
    shutil.copyfile(PARENT/"quality_exclusions.csv",DATA/"quality_exclusions.csv")
    if additions:
        followup.DATA = DATA
        followup.reconstruction.DEST = DATA
        followup.fit(records+additions)
    else:
        for name in ("normalization.json","linear_quadratic_baselines.json"):
            shutil.copyfile(PARENT/name,DATA/name)
    counts = dict(new_measured_pairs=len({r["pair"] for r in paired}),paired_windows=len(paired),
                  close_pairs=len({r["pair"] for r in paired if r["subset"]=="close"}),
                  sensitivity_pairs=len({r["pair"] for r in paired if r["subset"]=="wider_gap_sensitivity"}),
                  reconstruction_windows=len(records)+len(additions),new_training_windows=len(additions),
                  new_training_pairs=len({r["pair"] for r in additions}),
                  perijoves=sorted({int(r["orbit"]) for r in paired}),screen_dispositions=decisions)
    json_write(DATA/"summary.json",counts)
    print(counts,flush=True)
    render(paired)
    for identifier in ("inventory_summary.json","footprint_summary_local.json","footprint_summary_priority.json",
                       "footprint_summary.json","footprint_summary_new.json","footprint_dispositions_new.csv",
                       "kernel_receipts_priority.csv","kernel_receipts.csv"):
        origin=SOURCE/identifier
        if origin.is_file():
            shutil.copyfile(origin,OUT/"audit"/identifier)
    for stage in STAGES:
        for filename in ("summary.json","pair_dispositions.csv"):
            origin=SOURCE/stage/filename
            if origin.is_file():
                shutil.copyfile(origin,OUT/"audit"/f"{stage}_{filename}")


def render(records):
    for first in range(0,len(records),16):
        group=records[first:first+16]
        image=Image.new("RGB",(4*268,156*((len(group)+3)//4)),"white")
        draw=ImageDraw.Draw(image)
        for i,row in enumerate(group):
            with np.load(OUT / row["sample"]) as data:
                band,valid=data["observed"],data["valid_mask"]
            x,y=i%4*268,i//4*156
            image.paste(rgb_preview(band[1:],valid),(x,y))
            methane=stretch(band[0],valid)
            color=np.stack((methane,methane,methane),axis=-1)
            color[~valid]=(52,59,70)
            image.paste(Image.fromarray(color),(x+130,y))
            draw.text((x+1,y+129),f"{first+i+1:04d} PJ{row['orbit']}  gap {row['gap_seconds']:.1f}s",fill="black")
            draw.text((x+1,y+141),f"{row['usable_pixels']} measured pixels",fill="black")
        image.save(OUT/"review"/f"pairs_{first//16:03}.png")


def package(destination):
    reconstruction_files, report = verify_reconstruction(DATA,{})
    assets=set(reconstruction_files)
    assets.add(OUT/"START_HERE.md")
    assets.add(OUT/"pair_windows.csv")
    assets.update(p for p in (OUT/"audit").glob("*") if p.is_file())
    for i,r in enumerate(rows(OUT/"pair_windows.csv")):
        path=OUT/r["sample"]
        _, valid, _, _ = audit_window(path)
        if int(r["usable_pixels"]) != int(valid.sum()):
            raise ValueError(f"Manifest mask count differs: {path}")
        assets.add(path)
        assets.add(OUT/"review"/f"pairs_{i//16:03}.png")
    temporary=destination.with_suffix(".partial")
    with zipfile.ZipFile(temporary,"w",allowZip64=True) as zipped:
        for path in sorted(assets):
            codec=zipfile.ZIP_DEFLATED if path.suffix in (".csv",".json",".md") else zipfile.ZIP_STORED
            zipped.write(path,path.relative_to(OUT).as_posix(),compress_type=codec)
        for script in ("train_phase7_reconstruction.py","train_phase6_unet_baseline.py"):
            zipped.write(ROOT/"scripts"/script,f"scripts/{script}")
    with zipfile.ZipFile(temporary) as zipped:
        failed=zipped.testzip()
        if failed:
            raise OSError(f"Invalid portable archive entry: {failed}")
        count=len(zipped.namelist())
    temporary.replace(destination)
    with destination.open("rb") as stream:
        checksum=hashlib.file_digest(stream,"sha256").hexdigest()
    destination.with_suffix(".sha256").write_text(f"{checksum}  {destination.name}\n",encoding="ascii")
    print(report,"ZIP assets",count,"SHA-256",checksum,flush=True)


def main():
    global OUT, PARENT, DATA, STAGES
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path)
    parser.add_argument("--pack-only",action="store_true")
    parser.add_argument("--new-raw", action="store_true")
    args=parser.parse_args()
    if args.new_raw:
        PARENT = DATA
        OUT = ROOT / "data/phase7_mission_release_dec04"
        DATA = OUT / "reconstruction"
        STAGES = ("native_audit_new",)
    if not args.pack_only:
        stage_assets()
    if args.archive:
        package(args.archive)


if __name__=="__main__":
    main()
