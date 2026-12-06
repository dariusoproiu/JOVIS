"""Freeze artificial holdouts drawn from measured methane pixels and train-only gap templates."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from phase7_geometry import json_write
from train_phase7_detector import scene_records

FAMILIES = ("framelet_strip", "compact_hole", "empirical_gap")
SIZE = 128
YY, XX = np.mgrid[:SIZE, :SIZE]


def seed(ident, cycle):
    return int.from_bytes(hashlib.blake2b(f"{ident}:{cycle}".encode(), digest_size=8).digest(), "little")


def archive_mask(mask):
    return np.packbits(mask.reshape(-1))


def unpack(mask):
    return np.unpackbits(mask).astype(bool).reshape(SIZE, SIZE)


def template_bank(folder, records):
    templates = []
    for row in records:
        if row["split"] != "train":
            continue
        with np.load(folder / row["tensor"]) as bands:
            gap = bands["candidate_gap_mask"]
            missing = bands["source_missing_gap"]
        for family in (missing, gap):
            if 140 <= family.sum() <= 4500:
                templates.append(family)
    if not templates:
        raise ValueError("No empirical gap shapes in the training split")
    return np.asarray(templates)


def proposal(shape, family, templates, random):
    x, y = shape
    if family == "empirical_gap":
        chosen = templates[random.integers(len(templates))]
        chosen = np.rot90(chosen, random.integers(4))
        dy, dx = map(int, random.integers(-19, 20, size=2))
        return ndi.shift(chosen, (dy, dx), order=0, mode="constant", cval=False, prefilter=False)
    angle = random.uniform(0, np.pi)
    c, s = np.cos(angle), np.sin(angle)
    u, v = c*(XX-x)+s*(YY-y), -s*(XX-x)+c*(YY-y)
    if family == "framelet_strip":
        width = random.integers(5, 15)
        length = random.integers(58, 158)
        return (abs(u) < width / 2) & (abs(v) < length / 2)
    a = random.uniform(8, 17)
    b = random.uniform(.67, 1.18)*a
    return (u/a)**2 + (v/b)**2 < 1


def holdout(family, truth, context, templates, random):
    yy, xx = np.where(truth)
    for _ in range(28):
        at = random.integers(len(yy))
        region = proposal((xx[at], yy[at]), family, templates, random)
        known = context & ~region
        target = region & truth
        if target.sum() < 130 or known.sum() < 2048:
            continue
        target &= ndi.distance_transform_edt(~known) <= 12
        if target.sum() >= 130:
            return region, target
    raise ValueError("Could not place a valid " + family + " artificial holdout")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--train-sets", type=int, default=4)
    args = parser.parse_args()
    records = scene_records(args.data)
    templates = template_bank(args.data, records)
    for split in ("train", "validation", "test"):
        masks, targets, ids, styles = [], [], [], []
        for row in (r for r in records if r["split"] == split):
            with np.load(args.data / row["tensor"]) as data:
                truth = data["target_valid_mask"]
                context = data["band_valid_mask"][0]
            cycles = args.train_sets if split == "train" else 1
            for cycle in range(cycles):
                random = np.random.default_rng(seed(row["id"], cycle))
                for family in FAMILIES:
                    try:
                        region, target = holdout(family, truth, context, templates, random)
                    except ValueError:
                        # Keep all windows available, but omit a template with no supported placement.
                        if family != "empirical_gap":
                            raise
                        continue
                    assert not (target & (~truth | ~region)).any()
                    masks.append(archive_mask(region))
                    targets.append(archive_mask(target))
                    ids.append(row["id"])
                    styles.append(family)
        np.savez_compressed(args.data / f"holdout_{split}.npz", ids=np.asarray(ids), families=np.asarray(styles),
                            masks=masks, targets=targets)
        print(split, len(ids), "holdouts on", len(set(ids)), "windows", flush=True)
    json_write(args.data / "mask_protocol.json", dict(side=SIZE, bitorder="big", families=FAMILIES,
        train_template_count=len(templates), context_radius_pixels=12, minimum_scored_pixels=130,
        seed="BLAKE2b(scene ID and cycle)", test_cycles=1, train_cycles=args.train_sets,
        derivation="Empirical gap masks originate in training tiles only. Scoring uses original validated measured methane."))


if __name__ == "__main__":
    main()
