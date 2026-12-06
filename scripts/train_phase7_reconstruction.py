"""Train the existing U-Net with RGB inputs and held-out measured methane targets."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from train_phase6_unet_baseline import SmallUNet, run_epoch, seed_everything


class ReconstructionWindows(Dataset):
    def __init__(self, base, scenes, mean, std):
        self.base, self.scenes = base, scenes
        self.mean = np.asarray(mean, dtype=np.float32)[:, None, None]
        self.std = np.asarray(std, dtype=np.float32)[:, None, None]

    def __len__(self):
        return len(self.scenes)

    def __getitem__(self, index):
        with np.load(self.base / self.scenes[index]["patch_path"]) as sample:
            observed = sample["observed"].astype(np.float32)
            target_valid = sample["valid_mask"].astype(bool)
            roi = sample["vortex_mask"].astype(bool)
        bands = (observed - self.mean) / self.std
        # The input screen uses only measured RGB. Target quality is used by loss and scoring.
        visible = observed[1:]
        band_valid = ((visible > 0) & (visible < 30000)).all(axis=0)
        bands[1:, ~band_valid] = 0
        bands[0, ~target_valid] = 0
        return dict(rgb=torch.from_numpy(bands[1:]), methane=torch.from_numpy(bands[:1]),
                    valid=torch.from_numpy(target_valid[None].astype(np.float32)),
                    vortex=torch.from_numpy(roi[None].astype(np.float32)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    seed_everything(20261203)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with (args.dataset / "manifest.csv").open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    normalization = json.loads((args.dataset / "normalization.json").read_text())
    mean, std = normalization["mean"], normalization["std"]
    groups = {name: [r for r in rows if r["split"] == name] for name in ("train", "validation", "test")}
    if args.smoke:
        generator = random.Random(20261203)
        for key in ("train", "validation"):
            groups[key] = generator.sample(groups[key], min(len(groups[key]), 16))
        args.epochs = 1

    def load(scenes, shuffle=False):
        return DataLoader(ReconstructionWindows(args.dataset, scenes, mean, std),
                          batch_size=args.batch_size, shuffle=shuffle)

    train = load(groups["train"], shuffle=True)
    validation = load(groups["validation"])
    model = SmallUNet(16).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    best = float("inf")
    history = []
    for epoch in range(args.epochs):
        training = run_epoch(model, train, device, mean[0], std[0], optimizer)
        validation_result = run_epoch(model, validation, device, mean[0], std[0], None)
        entry = dict(epoch=epoch + 1, train=training, validation=validation_result)
        history.append(entry)
        print(entry, flush=True)
        if validation_result["mae_rdr"] < best:
            best = validation_result["mae_rdr"]
            torch.save(model.state_dict(), args.output / "best.pt")
    model.load_state_dict(torch.load(args.output / "best.pt", map_location=device, weights_only=True))
    test = groups["test"]
    frozen = [r for r in test if r["evaluation_set"] == "previous_74"]
    other = [r for r in test if r["evaluation_set"] != "previous_74"]
    evaluations = {"all_test": test, "frozen_12": frozen, "additional_test": other}
    per_orbit = defaultdict(list)
    for row in test:
        per_orbit[row["orbit"]].append(row)
    evaluations.update({"PJ" + orbit: items for orbit, items in per_orbit.items()})
    result = {key: run_epoch(model, load(items), device, mean[0], std[0], None)
              for key, items in evaluations.items() if items}
    (args.output / "metrics.json").write_text(json.dumps(dict(smoke=args.smoke, history=history, test=result), indent=2))
    print(result, flush=True)


if __name__ == "__main__":
    main()
