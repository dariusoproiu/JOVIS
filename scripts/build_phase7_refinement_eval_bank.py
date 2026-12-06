"""Extract detector-centred crops without using reference ellipses."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from build_phase7_ellipse_patches import PATCH_SIZE, crop, crop_radius, cv2, scene_pixels
from phase7_canonical_ellipse import canonical_frame, stretch_crop
from train_phase7_detector import scene_records


def stored_proposals(path):
    with np.load(path) as arrays:
        ids = arrays["ids"]
        indices = arrays["offsets"]
        proposals = arrays["proposals"]
        side = int(arrays["side"])
    by_id = {ident: proposals[i:j] for ident, i, j in zip(ids, indices[:-1], indices[1:])}
    return by_id, side


def score_pixels(directory, row):
    if "tensor" in row:
        with np.load(directory / row["tensor"]) as bands:
            return bands["score_mask"]
    with Image.open(directory / row["score_mask"]) as img:
        return np.asarray(img, dtype=bool)


def usable_proposals(by_id, rows, limit):
    for row_id, row in enumerate(rows):
        for proposal_id, proposal in enumerate(by_id[str(row["id"])][:limit]):
            if proposal[0] >= .025:
                yield row_id, proposal_id, proposal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("proposals", type=Path)
    parser.add_argument("bank", type=Path)
    parser.add_argument("--split", choices=("validation", "test", "train"), required=True)
    parser.add_argument("--limit", type=int, default=14)
    parser.add_argument("--size", type=int, default=PATCH_SIZE)
    parser.add_argument("--canonical", action="store_true")
    args = parser.parse_args()
    args.bank.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    rows = [r for r in scene_records(args.data) if r["split"] == args.split]
    by_id, side = stored_proposals(args.proposals)
    selected = list(usable_proposals(by_id, rows, args.limit))
    patches = np.lib.format.open_memmap(args.bank / "patches.npy", mode="w+", dtype=np.uint8,
                                       shape=(len(selected), args.size, args.size, 4))
    indices = np.empty((len(selected), 2), dtype=np.int32)
    extents = np.empty(len(selected), dtype=np.float32)
    frames = np.empty((len(selected), 2, 2), dtype=np.float32) if args.canonical else None
    prior = None
    for at, (row_id, proposal_id, proposal) in enumerate(selected):
        row = rows[row_id]
        _, x, y, a, b, angle = proposal
        if row_id != prior:
            source, valid = scene_pixels(args.data, row)
            prior = row_id
        ratio = source.shape[1] / side
        extent = crop_radius(a * ratio, source.shape[1])
        if args.canonical:
            frame = canonical_frame(a * ratio, b * ratio, angle, source.shape[1])
            patches[at] = stretch_crop(source, valid, (x * ratio, y * ratio), frame, args.size)
            frames[at] = frame / ratio
        else:
            patches[at] = crop(source, valid, x * ratio, y * ratio, extent, args.size)
        indices[at] = (row_id, proposal_id)
        extents[at] = extent / ratio
    patches.flush()
    optional = {"frames": frames} if frames is not None else {}
    np.savez_compressed(args.bank / "positions.npz", indices=indices, extents=extents, side=side,
                        ids=np.asarray([str(row["id"]) for row in rows]), **optional)
    print(args.split, len(selected), "model-centred crops from", len(rows), "scenes", flush=True)


if __name__ == "__main__":
    main()
