"""Scan every Phase 7 RGB scene for exact repeats, image artifacts and label conflicts."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from itertools import combinations
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from audit_phase7_frozen_training_data import contour_checks, region

COHORTS = ("rgb_geometry", "rgb_shape_quality", "rgb_precise_consensus")


def scene_records(path):
    with path.open(encoding="utf-8-sig") as file:
        return [json.loads(line) for line in file]


def write_rows(destination, rows, fields=None):
    if fields is None:
        fields = list(rows[0])
    with destination.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def display_candidates(image):
    # Long uninterrupted edges in luminance and chroma highlight framelet joins.
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    lines = []
    for channel, field in enumerate(cv2.split(lab)):
        if channel:
            low, high = np.percentile(field, (1, 99))
            field = np.clip((field.astype(np.float32) - low) * 255 / max(high - low, 14), 0, 255).astype(np.uint8)
        detected = detector.detect(field)[0]
        if detected is None:
            continue
        for line in detected.reshape(-1, 4):
            x1, y1, x2, y2 = line
            length = float(np.hypot(x1-x2, y1-y2))
            if length < 60:
                continue
            # Exclude straight outer-crop borders. Review internal seams in either direction.
            if (max(x1, x2) < 6 or min(x1, x2) > image.shape[1]-7
                    or max(y1, y2) < 6 or min(y1, y2) > image.shape[0]-7):
                continue
            pts = np.linspace([x1,y1],[x2,y2],64)
            normal = np.array([y1-y2,x2-x1]) / length
            probes = [(pts+d*normal).round().astype(int).clip(0,383) for d in (-8,-3,3,8)]
            values = [lab[p[:,1],p[:,0]].astype(float) for p in probes]
            middle = values[2]-values[1]
            residual = middle - ((values[3]-values[2])+(values[1]-values[0]))*.6
            jump = np.linalg.norm(np.median(residual,axis=0))
            score = length * float(jump)
            lines.append((score,length,float(jump),[round(float(k),1) for k in line]))
    return sorted(lines,reverse=True)[:5]


def inspect(root_and_row):
    root, row = root_and_row
    filename = root / "rgb_geometry" / row["image"]
    with Image.open(filename) as file:
        rgba = np.asarray(file.convert("RGBA"))
    image = np.ascontiguousarray(rgba[:,:,:3])
    with Image.open(root / "rgb_geometry" / row["score_mask"]) as file:
        scope = np.asarray(file).astype(bool)
    flags = []
    if rgba.shape != (384,384,4) or scope.shape != (384,384):
        flags.append("incorrect_dimensions")
    if image.shape[:2] == scope.shape and (rgba[:,:,3][scope] != 255).any():
        flags.append("transparent_scored_pixels")
    mean = image[scope].astype(np.float32)
    luma = mean @ np.array([.2126,.7152,.0722], dtype=np.float32)
    lines = display_candidates(image)
    return dict(id=str(row["id"]), orbit=row["orbit"], split=row["split"], objects=len(row["objects"]),
                rgb_sha=hashlib.sha256(image.tobytes()).hexdigest(), score_pixels=int(scope.sum()),
                luminance_p05=float(np.percentile(luma,5)), luminance_p95=float(np.percentile(luma,95)),
                high_clip_fraction=float((mean==255).mean()), low_clip_fraction=float((mean==0).mean()),
                seam_score=round(lines[0][0],3) if lines else 0,
                seam_length=round(lines[0][1],3) if lines else 0,
                seam_jump=round(lines[0][2],3) if lines else 0,
                seam_coordinates=json.dumps(lines[0][3]) if lines else "",
                structural_flags=" ".join(flags))


def centre_conflict(a, b, coverage):
    first, second = sorted((a,b), key=lambda o:o["ellipse"]["apparent_area_px2"])
    u = first["ellipse"]
    v = second["ellipse"]
    delta = np.asarray(u["center_xy"])-v["center_xy"]
    distance = np.linalg.norm(delta)
    clipped = distance <= .85 * u["semiaxes"][1]
    aa = (np.asarray(a["box_xyxy"][:2]) + a["box_xyxy"][2:]) / 2
    bb = (np.asarray(b["box_xyxy"][:2]) + b["box_xyxy"][2:]) / 2
    flips = [(-1 if h else 1, -1 if v else 1) for h,v in ((0,0),(1,0),(0,1),(1,1))]
    aa_cells = [((aa * (h*.5,v*.5) + (191 if h<0 else 0,191 if v<0 else 0))/4).astype(int) for h,v in flips]
    bb_cells = [((bb * (h*.5,v*.5) + (191 if h<0 else 0,191 if v<0 else 0))/4).astype(int) for h,v in flips]
    share = any(np.array_equal(x,y) for x,y in zip(aa_cells,bb_cells))
    if not (share or clipped):
        return None
    small = region(first["polygon"], *coverage.shape[::-1])
    large = region(second["polygon"], *coverage.shape[::-1])
    contained = (small & large).sum() / max(1,small.sum())
    if not share and contained < .78:
        return None
    return dict(catalogue_ids=" ".join(str(x["catalogue_id"]) for x in (first,second)),
                centre_separation_px=round(float(distance),3), shared_cell=share,
                containment=round(float(contained),3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--workers",type=int,default=5)
    parser.add_argument("--quick",action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    cv2.setNumThreads(1)
    records = {name:scene_records(args.source/name/"manifest.jsonl") for name in COHORTS}
    samples = records["rgb_geometry"]
    if args.quick:
        known = {"77289857","77290099","77291174","77765796","77768087"}
        samples = [r for r in samples if str(r["id"]) in known] + samples[200:290]
    photos = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for index,row in enumerate(pool.map(inspect,((args.source,row) for row in samples)),1):
            photos.append(row)
            if index % 1000 == 0:
                print("RGB photos inspected",index,flush=True)
    write_rows(args.output/"rgb_photo_scan.csv",photos)
    index = defaultdict(list)
    for row in photos:
        index[row["rgb_sha"]].append(row)
    duplicate = [r for group in index.values() if len(group)>1 for r in group]
    write_rows(args.output/"exact_duplicates.csv",
               [dict(id=r["id"], orbit=r["orbit"], split=r["split"], rgb_sha=r["rgb_sha"]) for r in duplicate],
               ("id","orbit","split","rgb_sha"))
    for row in sorted(photos,key=lambda r:r["seam_score"],reverse=True)[:5]:
        print("High seam score",row["id"],row["seam_score"],flush=True)
    if args.quick:
        return
    conflicts, failures = [], []
    for cohort, rows in records.items():
        for i,row in enumerate(rows,1):
            with Image.open(args.source/cohort/row["score_mask"]) as im:
                scope = np.asarray(im).astype(bool)
            for obj in row["objects"]:
                failures.extend(dict(dataset=cohort,id=row["id"],issue=x) for x in contour_checks(obj,scope)[0])
            for a,b in combinations(row["objects"],2):
                notes = centre_conflict(a,b,scope)
                if notes:
                    conflicts.append(dict(dataset=cohort,id=row["id"],orbit=row["orbit"],split=row["split"],**notes))
            if i % 5000 == 0:
                print(cohort,"targets inspected",i,flush=True)
    write_rows(args.output/"conflicting_outlines.csv",conflicts,
               ("dataset","id","orbit","split","catalogue_ids","centre_separation_px","shared_cell","containment"))
    write_rows(args.output/"structural_findings.csv",failures,("dataset","id","issue"))
    print("Photos",len(photos),"duplicate records",len(duplicate),"outline conflicts",len(conflicts),"structural findings",len(failures),flush=True)


if __name__ == "__main__":
    main()

