"""Train the same scene-level vortex detector with RGB or RGB plus measured methane."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

STRIDE = 4


def scene_records(path):
    with (path / "manifest.jsonl").open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def paired_inputs(source, use_stretch=False, use_filled=False):
    order = [1, 2, 3, 0]
    values = source["observed"][order].astype(np.float32)
    limits = np.array([30000, 30000, 30000, 4000], dtype=np.float32)[:, None, None]
    if "band_valid_mask" not in source:
        if use_filled:
            raise ValueError("This dataset does not contain estimated methane pixels")
        valid = source["input_valid_mask"]
        inputs = np.log1p(np.maximum(values, 0)) / np.log1p(limits)
        if use_stretch:
            low, high = np.percentile(inputs[:, valid], (2, 98), axis=1)
            relative = (inputs - low[:, None, None]) / np.maximum(high - low, .03)[:, None, None]
            inputs = np.clip(relative, 0, 1).astype(np.float32)
        inputs[:, ~valid] = 0
        return inputs
    measured = source["band_valid_mask"][order].astype(bool)
    used = measured.copy()
    if use_filled:
        estimated = source["methane_estimated_mask"].astype(bool)
        if (estimated & used[3]).any():
            raise ValueError("Estimated methane overlaps certified measurements")
        values[3] = source["methane_completed"]
        used[3] |= estimated
    inputs = np.log1p(np.maximum(values, 0)) / np.log1p(limits)
    if use_stretch:
        for i, mask in enumerate(measured):
            if mask.any():
                low, high = np.percentile(inputs[i, mask], (2, 98))
                inputs[i] = np.clip((inputs[i] - low) / max(high - low, .03), 0, 1)
    inputs[~used] = 0
    return inputs


class Scenes(Dataset):
    def __init__(self, path, records, methane, augment=False, rgb_size=None, geometry=False, paired_stretch=False,
                 methane_fill=False, prepared=None):
        self.path, self.records, self.methane = path, records, methane
        self.augment = augment
        self.rgb_size = rgb_size
        self.geometry = geometry
        self.paired_stretch = paired_stretch
        self.methane_fill = methane_fill
        self.prepared = prepared

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        scene = self.records[index]
        size_scale = 1.0
        if self.prepared is not None:
            inputs, scored = self.prepared[scene["id"]]
        elif "tensor" in scene:
            with np.load(self.path / scene["tensor"]) as source:
                inputs = paired_inputs(source, self.paired_stretch, self.methane_fill)
                scored = source["score_mask"]
        else:
            with Image.open(self.path / scene["image"]) as image:
                photo = image.convert("RGB")
                if self.rgb_size is not None:
                    size_scale = self.rgb_size / photo.width
                    photo = photo.resize((self.rgb_size, self.rgb_size), Image.Resampling.BILINEAR)
                rgb = np.asarray(photo, dtype=np.float32) / 255
            with Image.open(self.path / scene["score_mask"]) as image:
                if self.rgb_size is not None:
                    image = image.resize((self.rgb_size, self.rgb_size), Image.Resampling.NEAREST)
                scored = np.asarray(image).astype(bool)
            inputs = np.zeros((4, *scored.shape), np.float32)
            inputs[:3] = rgb.transpose(2, 0, 1)
        if self.prepared is None and not self.methane:
            inputs[3] = 0
        box_coordinates = np.array([obj["box_xyxy"] for obj in scene["objects"]], dtype=float).reshape(-1,4) * size_scale
        angle_sign = 1.0
        if self.augment:
            if torch.rand(()) < .5:
                angle_sign *= -1
                inputs = inputs[:, :, ::-1].copy()
                scored = scored[:, ::-1].copy()
                box_coordinates[:, [0,2]] = scored.shape[1] - 1 - box_coordinates[:, [2,0]]
            if torch.rand(()) < .5:
                angle_sign *= -1
                inputs = inputs[:, ::-1, :].copy()
                scored = scored[::-1, :].copy()
                box_coordinates[:, [1,3]] = scored.shape[0] - 1 - box_coordinates[:, [3,1]]
        h, w = scored.shape
        ys, xs = h // STRIDE, w // STRIDE
        heat = np.zeros((ys, xs), np.float32)
        box = np.zeros((4, ys, xs), np.float32)
        yy, xx = np.mgrid[:ys, :xs]
        grid_mask = scored[STRIDE // 2::STRIDE, STRIDE // 2::STRIDE].copy()
        if self.geometry:
            ellipse = np.zeros((4, ys, xs), np.float32)
        for obj, coords in zip(scene["objects"], box_coordinates):
            x0, y0, x1, y1 = coords / STRIDE
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            ix, iy = int(cx), int(cy)
            sigma = max(.7, min(x1 - x0, y1 - y0) / 6)
            peak = np.exp(-((xx - ix)**2 + (yy - iy)**2) / (2 * sigma**2))
            heat = np.maximum(heat, peak).astype(np.float32)
            box[:, iy, ix] = np.array([cx - ix, cy - iy, np.log1p(x1 - x0), np.log1p(y1 - y0)])
            grid_mask[iy, ix] = True
            if self.geometry:
                shape = obj["ellipse"]
                major, minor = np.asarray(shape["semiaxes"]) * size_scale / STRIDE
                angle = np.deg2rad(2*shape["clockwise_degrees"])
                ellipse[:, iy, ix] = (np.log1p(major), np.log1p(minor), angle_sign*np.sin(angle), np.cos(angle))
        result = (torch.from_numpy(inputs), torch.from_numpy(heat), torch.from_numpy(box),
                  torch.from_numpy(grid_mask), torch.from_numpy(scored.copy()), index)
        return (*result, torch.from_numpy(ellipse)) if self.geometry else result


def block(in_channels, out_channels, stride=1):
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False),
                         nn.GroupNorm(4, out_channels), nn.SiLU(),
                         nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
                         nn.GroupNorm(4, out_channels), nn.SiLU())


class VortexDetector(nn.Module):
    """Two modality streams with gated methane features and a multiscale detection head."""
    def __init__(self, width=24):
        super().__init__()
        self.visible = nn.Sequential(block(3, width, 2), block(width, width, 2))
        self.methane = nn.Sequential(block(1, width, 2), block(width, width, 2))
        self.gate = nn.Conv2d(2 * width, width, 1)
        self.context = nn.Sequential(block(width, 2 * width, 2), block(2 * width, 2 * width))
        self.head = block(3 * width, width)
        self.centres = nn.Conv2d(width, 1, 1)
        self.distances = nn.Conv2d(width, 4, 1)
        nn.init.constant_(self.centres.bias, -3.0)

    def features(self, bands):
        visible = self.visible(bands[:, :3])
        methane = self.methane(bands[:, 3:4])
        gated = torch.sigmoid(self.gate(torch.cat((visible, methane), dim=1)))
        # A constant missing-modality plane has no methane contribution.
        present = bands[:, 3:4].abs().amax(dim=(2, 3), keepdim=True) > 0
        local = visible + methane * gated * present
        coarse = F.interpolate(self.context(local), size=local.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(torch.cat((local, coarse), dim=1))

    def forward(self, bands):
        features = self.features(bands)
        output = self.distances(features)
        boxes = torch.cat((output[:, :2].sigmoid(), F.softplus(output[:, 2:])), dim=1)
        return self.centres(features)[:, 0], boxes


def criterion(logits, reg, heat, boxes, mask):
    confidence = logits.sigmoid()
    positive = heat.eq(1)
    negative = mask & ~positive
    focal_positive = -F.logsigmoid(logits) * (1 - confidence).square()
    focal_negative = -F.logsigmoid(-logits) * confidence.square() * (1 - heat).pow(4)
    classification = (focal_positive[positive].sum() + focal_negative[negative].sum()) / positive.sum().clamp(min=1)
    location = F.smooth_l1_loss(reg.permute(0, 2, 3, 1)[positive],
                                boxes.permute(0, 2, 3, 1)[positive], reduction="sum")
    return classification + 2 * location / positive.sum().clamp(min=1)


def iou(box, targets):
    if not len(targets):
        return np.zeros(0)
    upper = np.minimum(box[2:], targets[:, 2:])
    lower = np.maximum(box[:2], targets[:, :2])
    overlap = np.prod(np.maximum(upper - lower, 0), axis=1)
    return overlap / np.maximum(np.prod(box[2:] - box[:2]) +
                                np.prod(targets[:, 2:] - targets[:, :2], axis=1) - overlap, 1e-8)


def decode(logits, offsets, masks):
    scores = logits.sigmoid()
    peaks = scores == F.max_pool2d(scores[:, None], 3, 1, 1)[:, 0]
    scores = (scores * peaks).cpu().numpy()
    offsets = offsets.cpu().numpy()
    output = []
    for heat, block_reg, mask in zip(scores, offsets, masks):
        h, w = heat.shape
        indices = np.argsort(heat.ravel())[::-1][:100]
        candidates = []
        for flattened in indices:
            y, x = divmod(int(flattened), w)
            confidence = float(heat[y, x])
            if confidence < .005:
                break
            dx, dy, rw, rh = block_reg[:, y, x]
            cx, cy = STRIDE * (x + dx), STRIDE * (y + dy)
            if not mask[min(int(cy), mask.shape[0] - 1), min(int(cx), mask.shape[1] - 1)]:
                continue
            width, height = STRIDE * np.expm1(np.minimum([rw, rh], 6))
            box = np.clip(np.array([cx - width/2, cy - height/2, cx + width/2, cy + height/2]), 0,
                          [w * STRIDE, h * STRIDE, w * STRIDE, h * STRIDE])
            if not (iou(box, np.array([previous for _, previous in candidates])) > .5).any():
                candidates.append((confidence, box))
        output.append(candidates)
    return output


def metrics(scenes, predictions, threshold):
    ground_truth = [np.array([r["box_xyxy"] for r in scene.get("evaluation_objects",scene["objects"])]).reshape(-1, 4) for scene in scenes]
    detected = [np.zeros(len(boxes), dtype=bool) for boxes in ground_truth]
    ranking = sorted(((score, i, box) for i, batch in enumerate(predictions) for score, box in batch),
                     key=lambda obj: obj[0], reverse=True)
    total = sum(len(truth) for truth in ground_truth)
    hits = np.zeros(len(ranking), dtype=float)
    for position, (_, index, box) in enumerate(ranking):
        overlaps = iou(box, ground_truth[index])
        overlaps[detected[index]] = 0
        if overlaps.size and overlaps.max() >= .5:
            detected[index][overlaps.argmax()] = True
            hits[position] = 1
    slices = sum(score >= threshold for score, _, _ in ranking)
    true_positive = int(hits[:slices].sum())
    false_positive = slices - true_positive
    precision_curve = hits.cumsum() / np.arange(1, len(hits) + 1)
    recall_curve = hits.cumsum() / max(total, 1)
    sampled = [precision_curve[recall_curve >= p].max(initial=0.) for p in np.linspace(0, 1, 101)]
    return dict(scenes=len(scenes), labelled_objects=total, tp=true_positive, fp=false_positive,
                precision=true_positive / max(true_positive + false_positive, 1),
                recall=true_positive / max(total, 1),
                ap50=float(np.mean(sampled)) if total else None,
                false_positives_per_scene=false_positive / len(scenes))


def evaluate(model, loader, device):
    output = []
    model.eval()
    with torch.inference_mode():
        for inputs, _, _, _, score_mask, _ in loader:
            logits, boxes = model(inputs.to(device))
            output.extend(decode(logits, boxes, score_mask.numpy()))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=("rgb", "rgb-methane"), default="rgb")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--init-checkpoint", type=Path)
    parser.add_argument("--rgb-size", type=int)
    parser.add_argument("--paired-stretch", action="store_true")
    parser.add_argument("--methane-fill", action="store_true",
                        help="include estimated methane where separately measured methane is unavailable")
    parser.add_argument("--include-extended", action="store_true")
    args = parser.parse_args()
    if args.methane_fill and args.mode != "rgb-methane":
        parser.error("--methane-fill requires --mode rgb-methane")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    torch.manual_seed(20261203)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_records = scene_records(args.dataset)
    if args.mode == "rgb-methane" and any("tensor" not in row for row in all_records):
        raise ValueError("RGB plus measured methane requires the paired release")
    splits = {key: [r for r in all_records if r["split"] == key and
                     (args.include_extended or not r.get("extended_gap", False))]
              for key in ("train", "validation", "test")}
    if args.rgb_size is not None:
        if args.rgb_size <= 0 or args.rgb_size % STRIDE or any("tensor" in row for row in all_records):
            raise ValueError("--rgb-size must be a positive multiple of stride for RGB-only source images")
        for group in splits.values():
            for record in group:
                scale = args.rgb_size / record["width"]
                record["evaluation_objects"] = [
                    dict(obj, box_xyxy=(np.asarray(obj["box_xyxy"])*scale).tolist()) for obj in record["objects"]]
    if args.smoke:
        randomizer = random.Random(20261203)
        for group in splits.values():
            randomizer.shuffle(group)
            group[:] = group[:max(8, args.batch_size)]
        args.epochs = 1
    if not all(splits.values()):
        raise ValueError("Each split must contain scenes")
    loaders = {key: DataLoader(Scenes(args.dataset, vals, args.mode == "rgb-methane", args.augment and key=="train", args.rgb_size, paired_stretch=args.paired_stretch, methane_fill=args.methane_fill),
                               batch_size=args.batch_size, shuffle=key == "train")
               for key, vals in splits.items()}
    model = VortexDetector().to(device)
    if args.init_checkpoint:
        model.load_state_dict(torch.load(args.init_checkpoint, map_location=device, weights_only=True))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    best = -1
    history = []
    for epoch in range(args.epochs):
        model.train()
        losses = []
        for inputs, heat, boxes, mask, _, _ in loaders["train"]:
            logits, regression = model(inputs.to(device))
            loss = criterion(logits, regression, heat.to(device), boxes.to(device), mask.to(device))
            if not torch.isfinite(loss):
                raise ValueError("Detector loss is not finite")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        decoded = evaluate(model, loaders["validation"], device)
        scores = metrics(splits["validation"], decoded, .2)
        report = dict(epoch=epoch + 1, loss=float(np.mean(losses)), validation=scores)
        history.append(report)
        print(report, flush=True)
        ap = scores["ap50"] or 0
        if ap > best:
            best = ap
            torch.save(model.state_dict(), args.output / "best.pt")
    model.load_state_dict(torch.load(args.output / "best.pt", map_location=device, weights_only=True))
    decoded = evaluate(model, loaders["validation"], device)
    tuning = [(metrics(splits["validation"], decoded, cut), cut) for cut in (.05, .1, .2, .3, .4, .5)]
    def f1(item):
        score, threshold = item
        p, r = score["precision"], score["recall"]
        return 2 * p * r / max(p + r, 1e-8), threshold
    validation, threshold = max(tuning, key=f1)
    test = evaluate(model, loaders["test"], device)
    orbits = defaultdict(list)
    for i, row in enumerate(splits["test"]):
        orbits[row["orbit"]].append(i)
    output = dict(mode=args.mode, methane_fill=args.methane_fill, smoke=args.smoke, threshold=threshold, history=history, validation=validation,
                  test=metrics(splits["test"], test, threshold),
                  by_flyby={orbit: metrics([splits["test"][i] for i in indices], [test[i] for i in indices], threshold)
                            for orbit, indices in sorted(orbits.items())})
    (args.output / "metrics.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(output["test"], flush=True)


if __name__ == "__main__":
    main()
