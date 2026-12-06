"""Baseline and trained estimates for missing methane on independently masked RGB."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
import torch
from torch import nn
from torch.nn import functional as F

from freeze_phase7_gap_holdouts import unpack
from phase7_geometry import json_write
from train_phase7_detector import scene_records

LIMIT = 3999.999


def normal_channel(samples, valid):
    if not valid.any():
        return np.zeros_like(samples), 0., 1.
    values = np.log1p(samples)
    centre = float(np.mean(values[valid]))
    spread = max(.035, float(np.std(values[valid])))
    normal = np.clip((values - centre) / spread, -6, 6)
    return np.where(valid, normal, 0).astype(np.float32), centre, spread


def spatial_interp(normal, context):
    nearest = ndi.distance_transform_edt(~context, return_distances=False, return_indices=True)
    valid = context.astype(np.float32)
    result = normal[tuple(nearest)]
    for spread in (12., 6., 2.5):
        d = ndi.gaussian_filter(valid, spread, mode="nearest")
        smoothed = ndi.gaussian_filter(normal, spread, mode="nearest") / np.maximum(d, 1e-5)
        strength = np.clip(d / .14, 0, 1)
        result = strength * smoothed + (1 - strength) * result
    return np.where(context, normal, result).astype(np.float32)


def local_rgb_guide(rgb, mask, methane, context, fallback):
    known = context & mask.all(axis=0)
    if known.sum() < 384:
        return fallback
    colour = np.moveaxis(rgb, 0, -1)
    # A model fitted only to the same image's available methane measurements.
    features = np.concatenate((np.ones((*context.shape, 1), dtype=np.float32), colour,
                               colour**2, (colour[..., :1] - colour[..., 2:])), axis=2)
    x = features[known]
    y = methane[known]
    alpha = .020 * len(x) * np.eye(x.shape[1])
    alpha[0, 0] = 0
    params = np.linalg.solve(x.T @ x + alpha, x.T @ y)
    adaptive = features @ params
    residual = np.where(known, methane - adaptive, 0).astype(np.float32)
    fill = adaptive + spatial_interp(residual, known)
    return np.where(context, methane, np.where(mask.all(axis=0), np.clip(fill, -6, 6), fallback)).astype(np.float32)


def inputs_for(raw, valid, hide):
    context = valid[0] & ~hide
    if context.sum() < 256:
        raise ValueError("Insufficient measured methane context")
    visible = np.stack([normal_channel(a, m)[0] for a, m in zip(raw[1:], valid[1:])])
    methane, centre, scale = normal_channel(raw[0], context)
    prior = spatial_interp(methane, context)
    guided = local_rgb_guide(visible, valid[1:], methane, context, prior)
    inputs = np.concatenate((visible, valid[1:].astype(np.float32),
                            np.stack((methane, context, prior, guided)).astype(np.float32)))
    return inputs, centre, scale


def inverse(values, mean, scale):
    return np.clip(np.expm1(np.clip(values * scale + mean, 0, np.log1p(LIMIT))), 0, LIMIT)


class GapNet(nn.Module):
    def __init__(self):
        super().__init__()
        def block(channels, out):
            return nn.Sequential(nn.Conv2d(channels, out, 3, padding=1), nn.GroupNorm(4, out), nn.SiLU(),
                                 nn.Conv2d(out, out, 3, padding=1), nn.GroupNorm(4, out), nn.SiLU())
        self.high = block(10, 16)
        self.mid = block(16, 24)
        self.low = block(24, 40)
        self.mid_up = block(40 + 24, 24)
        self.high_up = block(24 + 16, 16)
        self.residual = nn.Conv2d(16, 1, 1)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)

    def forward(self, bands):
        high = self.high(bands)
        mid = self.mid(F.avg_pool2d(high, 2))
        low = self.low(F.avg_pool2d(mid, 2))
        up = self.mid_up(torch.cat((mid, F.interpolate(low, scale_factor=2, mode="bilinear",
                                                       align_corners=False)), dim=1))
        full = self.high_up(torch.cat((high, F.interpolate(up, scale_factor=2, mode="bilinear",
                                                          align_corners=False)), dim=1))
        return bands[:, 8] * .6 + bands[:, 9] * .4 + self.residual(full)[:, 0]


def prep(data, split):
    by_id = {r["id"]: r for r in scene_records(data) if r["split"] == split}
    with np.load(data / f"holdout_{split}.npz") as holdouts:
        ids = holdouts["ids"]
        families = holdouts["families"]
        packed_mask, packed_target = holdouts["masks"], holdouts["targets"]
    folder = data / "scratch"
    folder.mkdir(exist_ok=True)
    features = np.lib.format.open_memmap(folder / f"{split}_features.npy", mode="w+", dtype=np.float16,
        shape=(len(ids), 10, 128, 128))
    targets = np.empty((len(ids), 128, 128), np.float32)
    truth = np.empty((len(ids), 128, 128), bool)
    center = np.empty(len(ids), np.float32)
    scales = np.empty(len(ids), np.float32)
    cache = None
    for i, ident in enumerate(ids):
        if ident != cache:
            row = by_id[ident]
            with np.load(data / row["tensor"]) as bands:
                raw, valid = bands["raw_observed"], bands["band_valid_mask"]
                scope = bands["target_valid_mask"]
            cache = ident
        hide, mask = unpack(packed_mask[i]), unpack(packed_target[i])
        if (mask & (~hide | ~scope | ~valid[0])).any():
            raise ValueError("A withheld target is not an original trustworthy methane pixel")
        x, m, d = inputs_for(raw, valid, hide)
        if x[7][hide].any() or x[6][hide].any():
            raise ValueError("Hidden target values reached the inference inputs")
        features[i] = x
        targets[i], truth[i] = raw[0], mask
        center[i], scales[i] = m, d
        if i and i % 600 == 0:
            print(split, "prepared", i, "of", len(ids), flush=True)
    features.flush()
    np.savez(folder / f"{split}_targets.npz", ids=ids, families=families, raw=targets, truth=truth,
             centre=center, scale=scales)
    print(split, "prepared", len(ids), flush=True)


class Bank:
    def __init__(self, path, split):
        folder = path / "scratch"
        self.features = np.load(folder / f"{split}_features.npy", mmap_mode="r")
        with np.load(folder / f"{split}_targets.npz") as file:
            self.data = {name: file[name] for name in file.files}

    def batch(self, indices):
        d = self.data
        x = torch.from_numpy(self.features[indices].astype(np.float32))
        y = torch.from_numpy(d["raw"][indices])
        truth = torch.from_numpy(d["truth"][indices])
        center = torch.from_numpy(d["centre"][indices, None, None])
        scale = torch.from_numpy(d["scale"][indices, None, None])
        return x, y, truth, center, scale

    def __len__(self):
        return len(self.features)


def summarize(value):
    count, l1, l2, signed, scenes, sum_window = value
    return dict(pixels=int(count), cases=int(scenes), mae=float(l1 / count),
                rmse=float(np.sqrt(l2 / count)), signed_error=float(signed / count),
                mean_case_mae=float(sum_window / scenes))


def evaluate(bank, model=None, batch=16):
    errors = defaultdict(lambda: np.zeros(6))
    with torch.inference_mode():
        if model is not None:
            model.eval()
        for start in range(0, len(bank), batch):
            indices = np.arange(start, min(start + batch, len(bank)))
            x, y, hidden, mean, std = bank.batch(indices)
            options = {"spatial": x[:, 8].numpy(), "rgb_guided": x[:, 9].numpy()}
            if model is not None:
                options["unet"] = model(x).numpy()
            for method, p in options.items():
                e = inverse(p, mean.numpy(), std.numpy()) - y.numpy()
                for index, mask in enumerate(hidden.numpy()):
                    values = e[index][mask].astype(np.float64)
                    series = np.array([len(values), abs(values).sum(), np.square(values).sum(), values.sum(), 1,
                                       abs(values).mean()])
                    errors[(method, "all")] += series
                    errors[(method, str(bank.data["families"][indices[index]]))] += series
    output = defaultdict(dict)
    for (method, kind), series in errors.items():
        output[method][kind] = summarize(series)
    return dict(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--epochs", type=int, default=9)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--threads", type=int, default=7)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--skip-prepare", action="store_true")
    parser.add_argument("--variant", choices=("normalized","mixed"), default="normalized")
    args = parser.parse_args()
    torch.manual_seed(20261205)
    torch.set_num_threads(args.threads)
    random = np.random.default_rng(20261205)
    if not args.skip_prepare:
        for split in ("train", "validation", "test"):
            prep(args.data, split)
    if args.prepare_only:
        return
    train, validation, test = [Bank(args.data, split) for split in ("train", "validation", "test")]
    model = GapNet()
    mixed = args.variant == "mixed"
    weight_file = args.data / ("unet_mixed_best.pt" if mixed else "unet_best.pt")
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0009 if mixed else .0012, weight_decay=.003)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=.00012)
    best = float("inf")
    history = []
    for epoch in range(args.epochs):
        model.train()
        order = random.permutation(len(train))
        values = []
        for i in range(0, len(order), args.batch):
            x, y, target, center, scale = train.batch(order[i:i+args.batch])
            if random.integers(2):
                x, y, target = x.flip((2,)), y.flip((1,)), target.flip((1,))
            if random.integers(2):
                x, y, target = x.flip((3,)), y.flip((2,)), target.flip((2,))
            fitted = model(x)
            labels = ((y.log1p() - center) / scale).clamp(-8, 8)
            loss = F.smooth_l1_loss(fitted[target], labels[target], beta=.28)
            if mixed:
                native_value = (fitted * scale + center).clamp(0,np.log1p(LIMIT)).expm1()
                residual = (native_value[target]-y[target])/40.
                absolute_loss = F.smooth_l1_loss(residual,torch.zeros_like(residual),beta=.40)
                loss = .68*loss + .32*absolute_loss
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            values.append(loss.item())
        scheduler.step()
        results = evaluate(validation, model)
        metric = results["unet"]["all"]["mae"]
        if metric < best:
            best = metric
            torch.save(model.state_dict(), weight_file)
        history.append(dict(epoch=epoch+1, loss=float(np.mean(values)), validation=results))
        print("epoch", epoch+1, "loss", history[-1]["loss"], "validation MAE", metric, flush=True)
    model.load_state_dict(torch.load(weight_file, map_location="cpu", weights_only=True))
    val = evaluate(validation, model)
    if mixed:
        json_write(args.data/"mixed_validation.json",dict(variant=args.variant,validation=val,epochs=history))
        return
    selected = min(val, key=lambda mode: val[mode]["all"]["mae"])
    json_write(args.data / "gap_selection.json", dict(method=selected, validation=val, epochs=history))
    out = evaluate(test, model)
    json_write(args.data / "gap_test_metrics.json", dict(validation_selected_method=selected, test=out))
    print("Selected", selected, "test MAE", {m: v["all"]["mae"] for m, v in out.items()}, flush=True)


if __name__ == "__main__":
    main()
