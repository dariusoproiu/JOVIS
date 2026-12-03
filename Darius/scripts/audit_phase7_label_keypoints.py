"""Independently match cloud landmarks from paired native RGB back to original JVH photos."""
import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

from build_phase7_paired import coordinates
from phase7_geometry import (Catalogue, RELEASE, ROOT, SOURCES, csv_write, degrees_per_pixel, rows)

OUT = SOURCES / "absolute_labels"
ORIGINALS = RELEASE / "detection_rgb"


def load(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source]


def features(image, mask, scale, detector):
    measured = image[mask]
    if measured.size < 1000:
        return np.empty((0, 2)), None
    low, high = np.percentile(measured, (1, 99))
    byte = np.uint8(np.clip((image-low)/max(float(high-low), 1), 0, 1)*255)
    if scale != 1:
        byte = cv2.resize(byte, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        mask = cv2.resize(mask.astype(np.uint8), None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST) > 0
    byte = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(4,4)).apply(byte)
    mask = ndimage.binary_erosion(mask, iterations=5)
    keys, values = detector.detectAndCompute(byte, np.uint8(mask)*255)
    return np.array([key.pt for key in keys], dtype=float).reshape(-1, 2) / scale, values


def geometry(source, target):
    if len(source) < 8:
        return None
    blocks = np.floor(target / 32).astype(int)
    estimates = []
    check_counts = []
    for mode in (0, 1):
        holdout = (blocks.sum(axis=1) % 2) == mode
        if np.count_nonzero(holdout) < 3 or np.count_nonzero(~holdout) < 5:
            return None
        transform, flags = cv2.estimateAffinePartial2D(
            source[~holdout], target[~holdout], method=cv2.RANSAC,
            ransacReprojThreshold=2., maxIters=2000, confidence=.999)
        if transform is None or int(flags.sum()) < 4:
            return None
        singular = np.linalg.svd(transform[:, :2], compute_uv=False)
        angle = np.rad2deg(np.arctan2(transform[1, 0], transform[0, 0]))
        if not (singular.min() >= .8 and singular.max() <= 1.2 and abs(angle) < 15):
            return None
        residual = np.linalg.norm(source[holdout] @ transform[:, :2].T + transform[:, 2] - target[holdout], axis=1)
        if int((residual <= 2.5).sum()) < 3:
            return None
        estimates.append(transform)
        check_counts.append(int((residual <= 2.5).sum()))
    anchors = np.array([[32, 32, 1], [96, 32, 1], [32, 96, 1], [96, 96, 1], [64,64,1]])
    if np.max(np.linalg.norm(anchors @ (estimates[0] - estimates[1]).T, axis=1)) > 3:
        return None
    matrix = np.mean(estimates, axis=0)
    return matrix, sum(check_counts)


def correspond(view, subject, expected):
    view_xy, view_desc = view
    src_xy, src_desc = subject
    if view_desc is None or src_desc is None or min(len(view_xy), len(src_xy)) < 8:
        return None
    matcher = cv2.BFMatcher()
    def nearest(first, second):
        return {match.queryIdx: match.trainIdx for match, rival in matcher.knnMatch(first, second, k=2)
                if match.distance < .75*rival.distance}
    forward, backward = nearest(src_desc, view_desc), nearest(view_desc, src_desc)
    points = [(a, b) for a, b in forward.items() if backward.get(b) == a
              and np.linalg.norm(expected[a] - view_xy[b]) <= 42]
    if len(points) < 8:
        return None
    a, b = np.transpose(points)
    return geometry(expected[a], view_xy[b])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--wide", action="store_true")
    modes.add_argument("--dataset", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    cv2.setRNGSeed(20261203)
    base = args.dataset or (ROOT / "data/phase7_followup/detection_wide" if args.wide else RELEASE / "detection_paired")
    all_subjects = {r["id"]: r for r in load(ORIGINALS / "manifest.jsonl")}
    catalogue = Catalogue()
    linked = {idx: subjects for batch in catalogue.by_orbit.values() for idx, _, subjects, _ in batch}
    reader = {}
    detector = cv2.SIFT_create(nfeatures=350, contrastThreshold=.015)
    output = []
    for i, record in enumerate(load(base / "manifest.jsonl")):
        if not record["objects"] and not args.dataset:
            continue
        key = (record["source"], record["pair"])
        if key not in reader:
            reader[key] = {r["file"]: r for r in rows(SOURCES / key[0] / "receipts" / f"{key[1]}.csv")}
        file = record["tensor"].split("/")[-1]
        _, _, to_pixel = coordinates(reader[key][file], key[0])
        with np.load(base / record["tensor"]) as bands:
            green = bands["observed"][2].astype(float)
        view = features(green, (green > 0) & (green < 30000), 2, detector)
        ident = set().union(*(linked[obj["catalogue_id"]] for obj in record["objects"]))
        proposals = []
        for subject in sorted(ident | set(record["source_subjects"])):
            if subject not in all_subjects:
                continue
            origin = all_subjects[subject]
            with Image.open(ORIGINALS / origin["image"]) as image:
                value = np.asarray(image.convert("RGB"), dtype=float)[:, :, 1]
            context = features(value, value > 3, 1, detector)
            if context[1] is None:
                continue
            sx, sy = degrees_per_pixel(origin["latitude"])
            x, y = context[0].T
            points = np.column_stack((origin["longitude_west"] - (x-192)*sx, origin["latitude"] - (y-192)*sy))
            match = correspond(view, context, to_pixel(points))
            if match is not None:
                matrix, count = match
                proposals.append((count, subject, matrix))
        entry = dict(scene_id=record["id"], orbit=record["orbit"], source=record["source"], file=file,
                     status="unconfirmed", subject="", validation_landmarks="", centre_dx="", centre_dy="", affine="")
        if proposals:
            number, subject, matrix = max(proposals, key=lambda a: a[0])
            anchors = np.array([[32,32,1],[96,32,1],[32,96,1],[96,96,1]])
            stable = all(np.linalg.norm(anchors @ (matrix-other).T, axis=1).max() <= 3
                         for score, _, other in proposals if score >= number - 2)
            if stable:
                d = np.array([64,64,1]) @ matrix.T - 64
                controls = [[64, 64, 1]]
                if args.dataset:
                    if not record["objects"]:
                        controls.extend([[x, y, 1] for x in (4, 123) for y in (4, 123)])
                    for obj in record["objects"]:
                        x0, y0, x1, y1 = obj["box_xyxy"]
                        controls.extend([[x, y, 1] for x in (x0, x1) for y in (y0, y1)])
                controls = np.asarray(controls)
                drift = np.max(np.linalg.norm(controls @ matrix.T - controls[:, :2], axis=1))
                entry.update(status="verified_same_scene" if drift <= 2 else "verified_displacement",
                             subject=subject, validation_landmarks=number, centre_dx=d[0], centre_dy=d[1],
                             affine=json.dumps(matrix.tolist()))
            else:
                entry["status"] = "subject_controls_disagree"
        output.append(entry)
        if i % 20 == 0:
            print(i, dict(Counter(r["status"] for r in output)), flush=True)
    name = "absolute_keypoints_wide.csv" if args.wide else "absolute_keypoints.csv"
    destination = base / "absolute_keypoints.csv" if args.dataset else OUT / name
    fields = ("scene_id", "orbit", "source", "file", "status", "subject", "validation_landmarks",
              "centre_dx", "centre_dy", "affine")
    csv_write(destination, output, fields)
    print(Counter(r["status"] for r in output), flush=True)


if __name__ == "__main__":
    main()
