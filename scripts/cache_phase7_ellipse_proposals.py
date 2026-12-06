"""Cache frozen detector proposals for local ellipse refinement."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from train_phase7_detector import Scenes, scene_records
from train_phase7_ellipse_detector import EllipseDetector, cv2, evaluate


def write_proposals(data, bundle, checkpoint, split, side, methane, paired_stretch):
    records = [row for row in scene_records(data) if row["split"] == split]
    loader = DataLoader(Scenes(data, records, methane, rgb_size=side, geometry=True,
                               paired_stretch=paired_stretch), batch_size=20)
    model = EllipseDetector()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    offsets, values = [0], []
    for proposals in evaluate(model, loader, torch.device("cpu")):
        values.extend([float(score), *np.asarray(shape, dtype=float)] for score, shape, _ in proposals)
        offsets.append(len(values))
    with checkpoint.open("rb") as stream:
        checkpoint_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    output = bundle / f"{split}.npz"
    np.savez_compressed(output, ids=np.asarray([str(row["id"]) for row in records]), offsets=offsets,
                        proposals=np.asarray(values, dtype=np.float64).reshape(-1, 6), side=side or 128,
                        checkpoint_sha256=checkpoint_hash)
    print(split, len(records), "scenes", len(values), "proposals", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--split", nargs="+", choices=("train", "validation", "test"),
                        default=("validation", "train", "test"))
    parser.add_argument("--side", type=int)
    parser.add_argument("--methane", action="store_true")
    parser.add_argument("--paired-stretch", action="store_true")
    parser.add_argument("--threads", type=int, default=5)
    args = parser.parse_args()
    args.bundle.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    for split in args.split:
        write_proposals(args.data, args.bundle, args.checkpoint, split, args.side, args.methane, args.paired_stretch)


if __name__ == "__main__":
    main()
