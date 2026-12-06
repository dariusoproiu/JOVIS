"""Build reproducible high-resolution crops for oriented ellipse refinement."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from train_phase7_detector import scene_records
from train_phase7_ellipse_detector import cv2

PATCH_SIZE = 48
CROP_RADIUS = 2.05
PATCH_FIELDS = ("centre_x", "centre_y", "major_px", "minor_px", "clockwise_radians")


def scene_pixels(directory, row, methane=False):
    if "tensor" not in row:
        with Image.open(directory / row["image"]) as photo:
            rgb = np.asarray(photo.convert("RGB"))
        return rgb, np.ones(rgb.shape[:2], dtype=bool)
    with np.load(directory / row["tensor"]) as bands:
        observed = bands["observed"]
        valid = bands["input_valid_mask"]
    if methane:
        selected = np.log1p(np.maximum(observed[[1, 2, 3, 0]], 0))
    else:
        selected = np.log1p(np.maximum(observed[[1, 2, 3]], 0))
    low, high = np.percentile(selected[:, valid], (2, 98), axis=1)
    normalized = (selected - low[:, None, None]) / np.maximum(high - low, .03)[:, None, None]
    pixels = (255 * np.clip(normalized.transpose(1, 2, 0), 0, 1)).astype(np.uint8)
    pixels[~valid] = 0
    return pixels, valid


def label_geometry(obj):
    label = obj["ellipse"]
    return np.array([*label["center_xy"], *label["semiaxes"], np.deg2rad(label["clockwise_degrees"])],
                    dtype=np.float32)


def crop_radius(major, side):
    return float(np.clip(CROP_RADIUS * major, 10, .70 * side))


def crop(pixels, measured, x, y, radius, size=PATCH_SIZE):
    unit = 2 * radius / size
    matrix = np.array([[unit, 0, x - radius + unit / 2], [0, unit, y - radius + unit / 2]])
    linear = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    color = cv2.warpAffine(pixels, matrix, (size, size), flags=linear)
    valid = cv2.warpAffine(measured.astype(np.uint8), matrix, (size, size),
                           flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    color[valid == 0] = 0
    return np.dstack((color, 255 * valid))


def normal_geometry(shape, x, y, extent):
    return np.array([(shape[0] - x) / extent, (shape[1] - y) / extent,
                     shape[2] / extent, shape[3] / extent, shape[4]], dtype=np.float32)


def make_positive(pixels, valid, shape, variant, random, size=PATCH_SIZE):
    x, y, major, _, _ = shape
    if variant != 0:
        x, y = np.array([x, y]) + major * np.clip(random.normal(0, .23, 2), -.55, .55)
        major *= np.clip(np.exp(random.normal(-.07, .23)), .58, 1.65)
    extent = crop_radius(major, pixels.shape[0])
    return crop(pixels, valid, x, y, extent, size), normal_geometry(shape, x, y, extent)


def make_background(directory, row, pixels, valid, random, count, size=PATCH_SIZE):
    if "tensor" in row:
        with np.load(directory / row["tensor"]) as bands:
            scored = bands["score_mask"]
    else:
        with Image.open(directory / row["score_mask"]) as mask:
            scored = np.asarray(mask, dtype=bool)
    yy, xx = np.nonzero(scored & valid)
    if not len(xx):
        return
    for _ in range(count):
        ind = random.integers(len(xx))
        bounds = (7, 23) if "tensor" in row else (12, 55)
        radius = crop_radius(np.exp(random.uniform(*np.log(bounds))), pixels.shape[0])
        yield crop(pixels, valid, xx[ind], yy[ind], radius, size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--positives-per-object", type=int, default=7)
    parser.add_argument("--backgrounds-per-scene", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--size", type=int, default=PATCH_SIZE)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    random = np.random.default_rng(args.seed)
    records = [row for row in scene_records(args.data) if row["split"] == "train"]
    count = sum(len(row["objects"]) * args.positives_per_object if row["objects"] else args.backgrounds_per_scene
                for row in records)
    patches = np.lib.format.open_memmap(args.destination / "patches.npy", mode="w+", dtype=np.uint8,
                                       shape=(count, args.size, args.size, 4))
    geometry = np.zeros((count, 5), np.float32)
    present = np.zeros(count, bool)
    ids = []
    at = 0
    for index, row in enumerate(records):
        if index and index % 2000 == 0:
            print("Built", at, "patches from", index, "training scenes", flush=True)
        pixels, valid = scene_pixels(args.data, row)
        for obj in row["objects"]:
            shape = label_geometry(obj)
            for variant in range(args.positives_per_object):
                patches[at], geometry[at] = make_positive(pixels, valid, shape, variant, random, args.size)
                present[at] = True
                ids.append((row["id"], obj["catalogue_id"]))
                at += 1
        if not row["objects"]:
            for patch in make_background(args.data, row, pixels, valid, random, args.backgrounds_per_scene, args.size):
                patches[at] = patch
                ids.append((row["id"], None))
                at += 1
    patches.flush()
    np.savez_compressed(args.destination / "targets.npz", geometry=geometry[:at], present=present[:at])
    (args.destination / "index.json").write_text(json.dumps(dict(seed=args.seed, size=args.size, fields=PATCH_FIELDS,
        positives_per_object=args.positives_per_object, backgrounds_per_scene=args.backgrounds_per_scene,
        records=ids), separators=(",", ":"), allow_nan=False), encoding="utf-8")
    print(at, "training patches", int(present.sum()), "positive", flush=True)


if __name__ == "__main__":
    main()
