"""Build consensus ellipses and uncertainty from the original RGB subject extracts."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from build_phase7_ellipse_patches import label_geometry
from export_phase7_training_geometry import coco_export
from phase7_geometry import CATALOG, degrees_per_pixel, longitude_delta, poly_mask
from train_phase7_detector import scene_records
from train_phase7_ellipse_detector import cv2, overlap, polygons

TOLERANCE = 0.00003


def axial_difference(first, second):
    return (first - second + np.pi / 2) % np.pi - np.pi / 2


def original_extracts(row, entry, previous):
    h, v = degrees_per_pixel(row["latitude"])
    previous_polygon = polygons(previous)
    seen = set()
    shapes = []
    for item in entry["extracts"]:
        if str(item["subject_id"]) != str(row["id"]):
            continue
        coords = tuple(item[k] for k in ("lon", "lat", "rx", "ry", "angle"))
        if coords in seen:
            continue
        seen.add(coords)
        lon, lat, a, b, angle = coords
        if not np.isfinite(coords).all() or min(a, b) < 4 or abs(max(a, b) / min(a, b) - 2) <= TOLERANCE:
            continue
        if b > a:
            a, b = b, a
            angle += 90
        x = 192 - longitude_delta(lon, row["longitude_west"]) / h
        y = 192 - (lat - row["latitude"]) / v
        shape = np.array([x, y, a, b, np.deg2rad(angle) % np.pi])
        if overlap(previous_polygon, polygons(shape)) >= .42:
            shapes.append(shape)
    return np.asarray(shapes, dtype=float).reshape(-1, 5)


def consensus(shapes):
    if len(shapes) < 3:
        return None, "fewer_than_three_distinct_nondefault_extracts"
    contours = [polygons(shape) for shape in shapes]
    matrix = np.eye(len(shapes))
    for i, first in enumerate(contours):
        for j in range(i):
            matrix[i, j] = matrix[j, i] = overlap(first, contours[j])
    close = matrix >= .55
    support = close.sum(axis=1)
    index = max(range(len(shapes)), key=lambda i: (support[i], np.median(matrix[i, close[i]])))
    chosen = shapes[close[index]]
    if len(chosen) < 3 or len(chosen) < .6 * len(shapes):
        return None, "conflicting_nondefault_extracts"
    centre = np.median(chosen[:, :2], axis=0)
    axes = np.exp(np.median(np.log(chosen[:, 2:4]), axis=0))
    weight = 1 - chosen[:, 3] / chosen[:, 2]
    base = shapes[index, 4]
    delta = axial_difference(chosen[:, 4], base)
    med_angle = (base + np.median(delta[weight >= .10]) if np.any(weight >= .10) else base) % np.pi
    shape = np.array([*centre, *axes, med_angle])
    contour = polygons(shape)
    ious = np.array([overlap(contour, polygons(x)) for x in chosen])
    if np.median(ious) < .67:
        return None, "insufficient_consensus_outline_overlap"
    centre_dev = np.linalg.norm(chosen[:, :2] - centre, axis=1)
    angle_dev = abs(np.rad2deg(axial_difference(chosen[weight >= .10, 4], med_angle)))
    relative_axes = abs(np.log(chosen[:, 2:4] / axes))
    if (np.quantile(centre_dev, .75) > .27 * axes[0] or np.any(np.quantile(relative_axes, .75, axis=0) > .24)
            or (axes[0] / axes[1] >= 1.25 and len(angle_dev) >= 3 and np.quantile(angle_dev, .75) > 25)):
        return None, "poor_centre_axis_or_angle_agreement"
    error = dict(agreeing_extracts=len(chosen), distinct_nondefault_extracts=len(shapes),
                 median_iou=round(float(np.median(ious)), 4),
                 centre_deviation_px_q75=round(float(np.quantile(centre_dev, .75)), 4),
                 semiaxes_log_deviation_q75=np.quantile(relative_axes, .75, axis=0).round(5).tolist(),
                 angle_deviation_deg_q75=round(float(np.quantile(angle_dev, .75)), 3) if len(angle_dev) >= 3 else None)
    return (shape, contour, error), ""


def as_label(obj, solution, mask):
    shape, contour, uncertainty = solution
    cx, cy = np.rint(shape[:2]).astype(int)
    if not (contour >= 1).all() or not (contour < 383).all():
        return None
    region = poly_mask(contour, 384, 384)
    fraction = float(mask[region].mean())
    if not mask[cy, cx] or fraction < .95:
        return None
    x, y, a, b, angle = shape
    ellipse = dict(center_xy=[round(x, 5), round(y, 5)], semiaxes=[round(a, 5), round(b, 5)],
                   clockwise_degrees=round(float(np.rad2deg(angle)), 5),
                   orientation_sin2=round(float(np.sin(2 * angle)), 7),
                   orientation_cos2=round(float(np.cos(2 * angle)), 7),
                   aspect_ratio=round(float(a / b), 6), apparent_area_px2=round(float(np.pi * a * b), 3))
    return dict(obj, ellipse=ellipse, polygon=contour.round(4).tolist(), uncertainty=uncertainty,
                box_xyxy=np.round([*contour.min(axis=0), *contour.max(axis=0)], 4).tolist(),
                label_origin="jvh_subject_nondefault_consensus", pixel_coverage=round(fraction, 6))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "masks").mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    catalogue = json.loads((CATALOG / "JVH_vortices.json").read_bytes())
    summary = {split: Counter() for split in ("train", "validation", "test")}
    prior = scene_records(args.original)
    retained = []
    provenance = []
    for index, row in enumerate(prior):
        if index and index % 3000 == 0:
            print("Audited", index, "RGB scenes", flush=True)
        counters = summary[row["split"]]
        masks = row["score_mask"].replace(chr(92), "/")
        image = row["image"].replace(chr(92), "/")
        if not row["objects"]:
            retained.append(dict(row, image="../rgb_geometry/" + image, score_mask="../rgb_geometry/" + masks))
            counters["background_scenes"] += 1
            continue
        with Image.open(args.original / masks) as mask:
            score = np.array(mask, dtype=bool, copy=True)
        accepted, discarded = [], []
        for obj in row["objects"]:
            reference = label_geometry(obj)
            shapes = original_extracts(row, catalogue[obj["catalogue_id"]], reference)
            solution, reason = consensus(shapes)
            candidate = as_label(obj, solution, score) if solution else None
            reason = reason or ("accepted" if candidate else "consensus_outline_lacks_support")
            if candidate:
                accepted.append(candidate)
            else:
                discarded.append(obj)
            provenance.append(dict(id=row["id"], catalogue_id=obj["catalogue_id"], split=row["split"],
                                   orbit=row["orbit"], decision=reason, distinct_nondefault_extracts=len(shapes),
                                   original_aspect=obj["ellipse"]["aspect_ratio"],
                                   revised_aspect=candidate["ellipse"]["aspect_ratio"] if candidate else "",
                                   old_new_iou=round(overlap(polygons(reference), solution[1]), 4) if candidate else "",
                                   median_extract_iou=candidate["uncertainty"]["median_iou"] if candidate else ""))
            counters[reason] += 1
        if not accepted:
            counters["withheld_positive_scenes"] += 1
            continue
        if discarded:
            for obj in discarded:
                score &= ~poly_mask(np.asarray(obj["polygon"]), 384, 384)
            if any(not score[int(round(o["ellipse"]["center_xy"][1])), int(round(o["ellipse"]["center_xy"][0]))]
                   or score[poly_mask(np.asarray(o["polygon"]), 384, 384)].mean() < .95 for o in accepted):
                counters["withheld_conflicting_scenes"] += 1
                continue
            masks = f'masks/{row["id"]}.png'
            Image.fromarray(score).save(args.output / masks)
        else:
            masks = "../rgb_geometry/" + masks
        retained.append(dict(row, image="../rgb_geometry/" + image, score_mask=masks, objects=accepted))
        counters["positive_scenes"] += 1
        counters["final_ellipses"] += len(accepted)
    with (args.output / "manifest.jsonl").open("w", encoding="utf-8") as file:
        for row in retained:
            file.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
    for split in summary:
        cohort = [r for r in retained if r["split"] == split]
        dataset = coco_export(args.output, cohort)
        for image in dataset["images"]:
            image["file_name"] = "../rgb_geometry/" + image["file_name"]
        for annotation, row in zip(dataset["annotations"], (o for r in cohort for o in r["objects"])):
            annotation["uncertainty"] = row["uncertainty"]
        (args.output / f"instances_{split}.json").write_text(json.dumps(dataset, separators=(",", ":"), allow_nan=False),
                                                             encoding="utf-8")
    with (args.output / "annotation_audit.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(provenance[0]))
        writer.writeheader()
        writer.writerows(provenance)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
