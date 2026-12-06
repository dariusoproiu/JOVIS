"""Verify every precise label and render a repeatable visual audit sample."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from build_phase7_ellipse_patches import label_geometry
from build_phase7_refinement_eval_bank import score_pixels
from phase7_geometry import poly_mask
from train_phase7_detector import scene_records
from train_phase7_ellipse_detector import cv2, polygons


def readable_targets(directory, records, kind):
    partitions = defaultdict(set)
    keys = defaultdict(set)
    coverage, scale, plane, support, ratio = [], [], [], [], []
    unique = set()
    for r in records:
        mask = score_pixels(directory, r)
        height, width = mask.shape
        partitions[r["split"]].add(r["orbit"])
        if kind == "paired":
            with np.load(directory / r["tensor"]) as bands:
                physical = bands["input_valid_mask"]
                signal = bands["observed"]
                if ((mask & ~physical).any() or signal.shape != (4, 128, 128) or
                        (signal[:, ~physical] != 0).any() or not np.isfinite(signal[:, physical]).all()):
                    raise ValueError(f"{r['id']} includes an invalid measured input")
            keys[r["split"]].update(r["pair"].split("__"))
        else:
            with Image.open(directory / r["image"]) as image:
                if image.size != (width, height):
                    raise ValueError(f"{r['id']} has mismatched pixels and mask")
            keys[r["split"]].update(o["catalogue_id"] for o in r["objects"])
        for obj in r["objects"]:
            truth = label_geometry(obj)
            if not np.isfinite(truth).all() or not truth[2] >= truth[3] > 0:
                raise ValueError(f"{r['id']} has invalid axes")
            p = np.asarray(obj["polygon"])
            if not np.isfinite(p).all() or (p < 1).any() or (p >= np.array([width, height]) - 1).any():
                raise ValueError(f"{r['id']} has clipped points")
            ground = poly_mask(p, width, height)
            cx, cy = np.rint(truth[:2]).astype(int)
            measured = float(mask[ground].mean())
            if not mask[cy, cx] or measured < .945:
                raise ValueError(f"{r['id']} lacks measured support for the outline")
            contour = polygons(truth)
            signed = min(np.max(abs(contour - np.roll(p, i, axis=0))) for i in (0, len(p) // 2))
            if signed > .002:
                raise ValueError(f"{r['id']} has inconsistent polygon and ellipse")
            coverage.append(measured)
            if kind == "rgb":
                uncertainty = obj["uncertainty"]
                support.append(uncertainty["median_iou"])
                scale.append(uncertainty["agreeing_extracts"])
                plane.append(uncertainty["centre_deviation_px_q75"])
                ratio.append(obj["ellipse"]["aspect_ratio"])
                unique.add(obj["catalogue_id"])
    names = ("train", "validation", "test")
    for groups in (keys, partitions):
        if any(groups[a] & groups[b] for i, a in enumerate(names) for b in names[i+1:]):
            raise ValueError(f"{kind} has split overlap")
    result = dict(scenes=len(records), ellipses=len(coverage), min_scored_ellipse_coverage=min(coverage),
                  groups={s: sorted(partitions[s]) for s in names}, unique_catalogue_objects=len(unique))
    if kind == "rgb":
        result.update(median_extract_iou=float(np.median(support)), median_distinct_agreeing_extracts=float(np.median(scale)),
                      median_subject_centre_deviation_q75_px=float(np.median(plane)),
                      median_aspect=float(np.median(ratio)))
    return result


def visualize(dir_path, base, original, output):
    old_rows = {r["id"]: r for r in scene_records(original)}
    for split in ("train", "validation", "test"):
        pool = sorted((r for r in base if r["split"] == split and r["objects"]),
                      key=lambda r: (r["orbit"], r["id"]))
        sample = [pool[i] for i in np.linspace(0, len(pool)-1, 24, dtype=int)]
        tile = 176
        sheet = Image.new("RGB", (6 * (tile + 6), 4 * (tile + 24) + 27), "#17202a")
        draw = ImageDraw.Draw(sheet)
        draw.text((8, 6), "Original source ellipse in yellow   Non-default consensus in cyan", fill="white")
        for i, row in enumerate(sample):
            with Image.open(dir_path / row["image"]) as content:
                photo = content.convert("RGB").resize((tile, tile))
            painter = ImageDraw.Draw(photo)
            prior = {obj["catalogue_id"]: obj for obj in old_rows[row["id"]]["objects"]}
            for obj in row["objects"]:
                for geometry, colour in ((prior[obj["catalogue_id"]], "#ffe656"), (obj, "#52edfa")):
                    contour = [tuple(x) for x in np.asarray(geometry["polygon"]) * (tile / row["width"])]
                    painter.line(contour + contour[:1], fill=colour, width=1)
            x, y = 2 + i % 6 * (tile + 6), 24 + i // 6 * (tile + 24)
            sheet.paste(photo, (x, y))
            draw.text((x, y+tile+1), f'{row["id"]}  PJ{row["orbit"]}  {len(row["objects"])} labels', fill="white")
        sheet.save(output / f"rgb_consensus_{split}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rgb", type=Path)
    parser.add_argument("original", type=Path)
    parser.add_argument("paired", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    rgb = scene_records(args.rgb)
    paired = scene_records(args.paired)
    report = dict(rgb=readable_targets(args.rgb, rgb, "rgb"), paired=readable_targets(args.paired, paired, "paired"))
    visualize(args.rgb, rgb, args.original, args.output)
    (args.output / "precision_data_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
