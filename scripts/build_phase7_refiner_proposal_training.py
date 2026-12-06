"""Build training-only refinement crops around real detector proposals and revised targets."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from build_phase7_ellipse_patches import crop, crop_radius, label_geometry, make_positive, normal_geometry, scene_pixels
from build_phase7_refinement_eval_bank import score_pixels, stored_proposals
from phase7_canonical_ellipse import canonical_frame, canonical_positive, ellipse_map, stretch_crop
from train_phase7_detector import scene_records
from train_phase7_ellipse_detector import cv2, overlap, polygons


def training_labels(base, filtered, consensus):
    for row in base:
        ident = str(row["id"])
        current = {obj["catalogue_id"]: (obj, "single_subject_fit")
                   for obj in filtered.get(ident, {}).get("objects", [])}
        for obj in consensus.get(ident, {}).get("objects", []):
            current[obj["catalogue_id"]] = (obj, "robust_subject_consensus")
        yield row, current


def detector_candidates(props, target, ratio, image_side, raw_mask, random, canonical):
    shape_data = [label_geometry(obj) for obj, _ in target.values()]
    polygons_here = [polygons(shape) for shape in shape_data]
    selected = {i: [] for i in range(len(shape_data))}
    background = []
    for _, x, y, a, b, angle in props[:18]:
        x, y, a, b = np.array([x, y, a, b]) * ratio
        ix, iy = np.rint((x, y)).astype(int)
        if not (0 <= ix < image_side and 0 <= iy < image_side and raw_mask[iy, ix]):
            continue
        extent = canonical_frame(a, b, angle, image_side) if canonical else crop_radius(a, image_side)
        if not shape_data:
            background.append((x, y, extent))
            continue
        proposal = polygons([x, y, a, b, angle])
        scores = sorted(((overlap(proposal, poly), i) for i, poly in enumerate(polygons_here)), reverse=True)
        hit, index = scores[0]
        if hit < .24 or (len(scores) > 1 and hit - scores[1][0] < .09):
            continue
        truth = shape_data[index]
        if canonical:
            inverse = np.linalg.inv(extent)
            normalized = ellipse_map(truth, inverse, -(inverse @ np.array([x, y])))
        else:
            normalized = normal_geometry(truth, x, y, extent)
        if np.max(abs(normalized[:2])) <= .52 and normalized[2] <= .91:
            selected[index].append((x, y, extent, normalized, hit))
    enriched = []
    for source, choices in selected.items():
        if not choices:
            continue
        tight = max(choices, key=lambda elem: elem[-1])
        enriched.append((source, tight))
        remaining = [choice for choice in choices if choice is not tight]
        if remaining:
            enriched.append((source, remaining[int(random.integers(len(remaining)))]))
    return enriched, background[:5]


def as_map(directory):
    return {str(row["id"]): row for row in scene_records(directory) if row["split"] == "train"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("filtered", type=Path)
    parser.add_argument("consensus", type=Path)
    parser.add_argument("proposals", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", type=int, default=80)
    parser.add_argument("--seed", type=int, default=6122026)
    parser.add_argument("--canonical", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    rng = np.random.default_rng(args.seed)
    base = list(as_map(args.base).values())
    filtered, consensus = as_map(args.filtered), as_map(args.consensus)
    by_id, side = stored_proposals(args.proposals)
    if set(by_id) != {str(row["id"]) for row in base}:
        raise ValueError("The training proposals must contain exactly the RGB training scenes")
    enriched = list(training_labels(base, filtered, consensus))
    max_patches = sum(5 if not row["objects"] else 5 * len(labels) for row, labels in enriched)
    patches = np.lib.format.open_memmap(args.output / "patches.npy", mode="w+", dtype=np.uint8,
        shape=(max_patches, args.size, args.size, 4))
    geometry = np.zeros((max_patches, 5), np.float32)
    present = np.zeros(max_patches, bool)
    provenance = []
    counts = Counter()
    jitter = canonical_positive if args.canonical else make_positive

    def extract(image, mask, x, y, z):
        if args.canonical:
            return stretch_crop(image, mask, (x, y), z, args.size)
        return crop(image, mask, x, y, z, args.size)

    def add(image, target, identifier, label_id, origin, mode):
        serial = len(provenance)
        patches[serial] = image
        if target is not None:
            geometry[serial] = target
            present[serial] = True
        provenance.append((identifier, label_id, origin, mode))
        counts[origin + "/" + mode] += 1

    for r, labels in enriched:
        identifier = r["id"]
        if r["objects"] and not labels:
            continue
        image, valid = scene_pixels(args.base, r)
        scored = score_pixels(args.base, r)
        proposals, negatives = detector_candidates(by_id[str(identifier)], labels, image.shape[1] / side,
                                                    image.shape[1], scored, rng, args.canonical)
        for label_id, (obj, origin) in labels.items():
            shape = label_geometry(obj)
            for variant in range(3):
                patch, coords = jitter(image, valid, shape, variant, rng, args.size)
                add(patch, coords, identifier, label_id, origin, "jitter")
        label_ids = list(labels)
        for index, (x, y, extent, coordinates, _) in proposals:
            label_id = label_ids[index]
            patch = extract(image, valid, x, y, extent)
            add(patch, coordinates, identifier, label_id, labels[label_id][1], "detector_proposal")
        for x, y, extent in negatives:
            patch = extract(image, valid, x, y, extent)
            add(patch, None, identifier, None, "reviewed_background", "hard_negative")
    patches.flush()
    count = len(provenance)
    np.savez_compressed(args.output / "targets.npz", geometry=geometry[:count], present=present[:count])
    (args.output / "index.json").write_text(json.dumps(dict(seed=args.seed, size=args.size, canonical=args.canonical, counts=counts,
        records=provenance), separators=(",", ":"), allow_nan=False), encoding="utf-8")
    print(count, "patches", counts, flush=True)


if __name__ == "__main__":
    main()
