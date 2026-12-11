"""Matched JOVIS Stage 1 benchmark. Run from the repository root."""
import argparse
import copy
import csv
from collections import Counter
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time

import numpy as np
from PIL import Image
from pyproj import CRS, Transformer
import rasterio
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "scripts"))
from train_phase7_detector import Scenes, VortexDetector, criterion, decode, iou, scene_records

DATA = ROOT / "data/phase7_clean_2026-12-06"
FIXED = DATA / "paired_expanded_verified_v2"
INPUT = ROOT / "experiment_2_inputs"
OUT = ROOT / "outputs/experiment_2_stage1_ac"
PARTS = ("train", "validation", "test")
EXPERIMENT_1_TRAIN = {13, 15, 16, *range(18, 24), *range(26, 31), 32, 35, 36}
VARIANTS = {"A": 0, "B": 2, "C": 3}
CUTS = (.01, .02, .03, .05, .075, .1, .15, .2, .3, .4, .5, .65, .8)
IOUS = np.arange(50, 100, 5) / 100


def write_json(path, value):
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(path)


def source_geometry(rows):
    original = {r["id"]: r for r in map(json.loads, (INPUT / "original_paired_manifest.jsonl").read_text().splitlines())}
    gap = {r["detector_id"]: r for r in scene_records(DATA / "methane_candidate_v6/gap_data") if r.get("detector_id")}
    labels = {p.stem.upper(): p for p in (INPUT / "nasa_labels").iterdir()}
    projections = {}
    geometry = {}
    for row in rows:
        ident, pair = row["id"], row["pair"]
        origin = original.get(ident, {})
        record = gap.get(ident, {})
        source = row.get("source") or record.get("source") or origin.get("tensor")
        if origin and origin["pair"] != pair or record and record["pair"] != pair:
            raise ValueError(f"{ident} source pair mismatch")
        if pair not in projections:
            path = ROOT / "data/phase4/products" / pair / "observed_rgb_methane.tif"
            with rasterio.open(path) as image:
                crs = CRS.from_user_input(image.crs)
                inverse = Transformer.from_crs(crs, crs.geodetic_crs, always_xy=True)
                projections[pair] = image.transform, inverse, image.width, image.height
        stem = Path(source).stem
        x, y = map(int, stem.rsplit("_", 2)[-2:])
        if not stem.startswith(pair):
            raise ValueError(f"{ident} crop pair mismatch")
        grid, inverse, width, height = projections[pair]
        if not (0 <= x <= width - 128 and 0 <= y <= height - 128):
            raise ValueError(f"{ident} crop outside projection")
        east, latitude = inverse.transform(*(grid * (x + 64, y + 64)))
        label = labels[pair.split("__")[0]].read_text()
        def number(key):
            return float(re.search(rf"^{key}\s*=\s*([-\d.eE+]+)", label, re.M)[1])
        theta, spacecraft_lat = np.radians([latitude, number("SUB_SPACECRAFT_LATITUDE")])
        delta = np.radians(-east - number("SUB_SPACECRAFT_LONGITUDE"))
        radius = 1 / math.hypot(math.cos(theta) / 71492, math.sin(theta) / 66854)
        separation = math.acos(np.clip(math.sin(theta)*math.sin(spacecraft_lat)
                               + math.cos(theta)*math.cos(spacecraft_lat)*math.cos(delta), -1, 1))
        spacecraft_radius = number("SPACECRAFT_ALTITUDE") + (
            1 / math.hypot(math.cos(spacecraft_lat) / 71492, math.sin(spacecraft_lat) / 66854))
        angle = math.degrees(math.atan2(spacecraft_radius * math.sin(separation),
                                       spacecraft_radius * math.cos(separation) - radius))
        if not 0 <= angle < 90:
            raise ValueError(f"{ident}: invalid estimated emission angle {angle}")
        geometry[ident] = dict(angle_deg=angle, longitude_west=(-east) % 360, planetocentric_latitude=latitude,
                               source=source, methane_label=labels[pair.split("__")[0]].name)
    return geometry


def read_arrays(rows):
    arrays = {}
    for row in rows:
        with np.load(FIXED / row["tensor"]) as raw:
            valid = raw["input_valid_mask"]
            data = raw["observed"]
            assert data.shape == (4, 128, 128) and valid.any() and np.isfinite(data).all()
            assert (data[0, ~valid] == 0).all() and raw["score_mask"].any()
            arrays[row["id"]] = (data, valid, raw["score_mask"])
    return arrays


def fit(rows, arrays, geometry):
    keys = [r["id"] for r in rows]
    rgb = np.concatenate([np.log1p(arrays[k][0][1:, arrays[k][1]]).T for k in keys])
    lo, hi = np.quantile(rgb, [.02, .98], axis=0)
    design = []
    measurements = []
    for k in keys:
        data, mask, _ = arrays[k]
        design.append(formula_inputs(data[1:, mask].T, geometry[k]["angle_deg"]))
        measurements.append(data[0, mask])
    target = np.concatenate(measurements).astype(np.float64)
    design = np.concatenate(design)
    coefficients, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
    if rank != 5:
        raise ValueError("RGB-angle design rank is below five")
    return dict(rgb_lo=lo.tolist(), rgb_hi=hi.tolist(), methane_mean=target.mean().item(),
                methane_std=target.std().item(), coefficients=coefficients.tolist(),
                residual_std=(target - design @ coefficients).std().item(),
                training_ids=keys, train_flybys=sorted({r["orbit"] for r in rows}))


def formula_inputs(rgb, angle):
    return np.column_stack((np.ones(len(rgb)), rgb, np.full(len(rgb), angle))).astype(np.float64)


def preprocess(record, arrays, geometry, stats, size):
    ident = record["id"]
    data, valid, score = arrays[ident]
    lo, hi = np.asarray(stats["rgb_lo"]), np.asarray(stats["rgb_hi"])
    rgb = np.clip((np.log1p(data[1:]) - lo[:, None, None]) / (hi - lo)[:, None, None], 0, 1)
    rgb[:, ~valid] = 0
    ch4 = data[0, valid]
    median = np.median(ch4)
    robust_scale = max(1.0, 1.4826 * np.median(np.abs(ch4 - median)))
    raw = np.zeros_like(data[0])
    local = np.zeros_like(raw)
    residual = np.zeros_like(raw)
    raw[valid] = (ch4 - stats["methane_mean"]) / stats["methane_std"]
    local[valid] = (ch4 - median) / robust_scale
    residual[valid] = (ch4 - formula_inputs(data[1:, valid].T, geometry[ident]["angle_deg"])
                       @ stats["coefficients"]) / stats["residual_std"]
    rgb8 = np.round(rgb * 255).astype(np.uint8)
    features = np.stack((raw, local, residual, valid)).astype(np.float32)
    if size != 128:
        rgb8 = np.asarray(Image.fromarray(rgb8.transpose(1, 2, 0)).resize((size, size), Image.Resampling.BILINEAR)).transpose(2, 0, 1)
        features = F.interpolate(torch.from_numpy(features)[None], (size, size), mode="nearest")[0].numpy()
        score = F.interpolate(torch.from_numpy(score.astype(np.float32))[None, None], (size, size), mode="nearest")[0, 0].numpy().astype(bool)
    rgb = rgb8.astype(np.float32) / 255
    rgb[:, features[-1] == 0] = 0
    return np.concatenate((rgb, features)), score


class MatchedDetector(VortexDetector):
    def __init__(self, methane_channels, warm=None):
        super().__init__()
        if warm is not None:
            self.load_state_dict(warm, strict=True)
        self.methane_channels = methane_channels
        if methane_channels:
            old_conv = self.methane[0][0]
            conv = nn.Conv2d(methane_channels, 24, 3, 2, 1, bias=False)
            with torch.no_grad():
                if warm is not None:
                    conv.weight[:, :1].copy_(old_conv.weight)
            self.methane[0][0] = conv
            self.methane_out = nn.Conv2d(24, 24, 1, bias=False)
            nn.init.zeros_(self.methane_out.weight)

    def features(self, bands):
        visible = self.visible(bands[:, :3])
        if self.methane_channels:
            methane = self.methane(bands[:, 3:])
            gate = torch.sigmoid(self.gate(torch.cat((visible, methane), dim=1)))
            visible = visible + self.methane_out(methane * gate)
        coarse = F.interpolate(self.context(visible), size=visible.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(torch.cat((visible, coarse), dim=1))


def dataset(rows, prepared, size, variant, augment):
    channels = {"A": [0, 1, 2], "B": [0, 1, 2, 3, 6], "C": [0, 1, 2, 4, 5, 6]}[variant]
    scaled = []
    cache = {}
    for row in rows:
        row = dict(row)
        row["objects"] = [dict(obj, box_xyxy=(np.asarray(obj["box_xyxy"]) * size / 128).tolist()) for obj in row["objects"]]
        scaled.append(row)
        tensor, mask = prepared[row["id"]]
        cache[row["id"]] = tensor[channels], mask
    return Scenes(FIXED, scaled, False, augment=augment, prepared=cache)


def detection_metrics(rows, detections, cut):
    boxes = [np.asarray([o["box_xyxy"] for o in r["objects"]]).reshape(-1, 4) for r in rows]
    total = sum(map(len, boxes))
    ranked = sorted(((s, i, b) for i, items in enumerate(detections) for s, b in items), key=lambda x: -x[0])
    hits = np.zeros((len(IOUS), len(ranked)), dtype=bool)
    matched = [np.zeros((len(IOUS), len(truth)), dtype=bool) for truth in boxes]
    for j, (_, i, box) in enumerate(ranked):
        overlaps = iou(np.asarray(box), boxes[i])
        if not overlaps.size:
            continue
        overlap = np.where(matched[i], -1, overlaps)
        best = overlap.argmax(axis=1)
        ok = overlap[np.arange(len(IOUS)), best] >= IOUS
        matched[i][np.flatnonzero(ok), best[ok]] = True
        hits[:, j] = ok
    cum = hits.cumsum(axis=1)
    if len(ranked) and total:
        precision = cum / np.arange(1, len(ranked)+1)
        envelope = np.maximum.accumulate(precision[:, ::-1], axis=1)[:, ::-1]
        recall_targets = np.linspace(0, 1, 101)
        ap = np.empty(len(IOUS))
        for index, counts in enumerate(cum):
            positions = np.searchsorted(counts / total, recall_targets)
            ap[index] = np.where(positions < len(ranked), envelope[index, np.minimum(positions, len(ranked)-1)], 0).mean()
    else:
        ap = np.zeros(len(IOUS))
    if np.isscalar(cut):
        passes = np.array([s >= cut for s, _, _ in ranked], dtype=bool)
    else:
        passes = np.array([s >= cut[i] for s, i, _ in ranked], dtype=bool)
    tp = int(hits[0, passes].sum())
    fp = int(passes.sum()) - tp
    return dict(ap50=float(ap[0]) if total else None, ap50_95=float(ap.mean()) if total else None,
                f1=2*tp / max(total + tp + fp, 1), precision=tp / max(tp+fp, 1), recall=tp / max(total, 1),
                fp_window=fp / max(len(rows), 1), tp=tp, fp=fp, windows=len(rows), objects=total)


@torch.inference_mode()
def predict(model, loader):
    model.eval()
    out = []
    for bands, _, _, _, masks, _ in loader:
        logits, reg = model(bands.cuda())
        out.extend(decode(logits, reg, masks.numpy()))
    return out


def serial(predictions, scale):
    return [[(score, (box / scale).tolist()) for score, box in window] for window in predictions]


def run_one(key, variant, seed, groups, prepared, size, warm, epochs, batch, out, scheduler_factory=torch.optim.lr_scheduler.CosineAnnealingLR):
    out.mkdir(parents=True, exist_ok=True)
    metadata = out / "result.json"
    if metadata.exists():
        return
    sets = {part: dataset(rows, prepared, size, variant, part == "train") for part, rows in groups.items()}
    shuffle = torch.Generator().manual_seed(seed)
    loaders = {part: DataLoader(ds, batch_size=batch, shuffle=part=="train",
                                generator=shuffle if part=="train" else torch.Generator().manual_seed(seed))
               for part, ds in sets.items()}
    torch.manual_seed(seed)
    model = MatchedDetector(VARIANTS[variant], warm).cuda()
    if variant != "A":
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(seed)
            baseline = MatchedDetector(0, warm).cuda().eval()
        sample = next(iter(loaders["validation"]))[0].cuda()
        model.eval()
        with torch.no_grad():
            assert all(torch.equal(a, b) for a, b in zip(baseline(sample[:, :3].contiguous()), model(sample)))
        del baseline
    torch.manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    schedule = scheduler_factory(optimizer, epochs)
    best = -1
    history = []
    best_file = out / "best.pt"
    start = time.monotonic()
    for epoch in range(1, epochs+1):
        model.train()
        losses = []
        lr = optimizer.param_groups[0]["lr"]
        for bands, heat, boxes, mask, _, _ in loaders["train"]:
            optimizer.zero_grad(set_to_none=True)
            logits, regression = model(bands.cuda())
            loss = criterion(logits, regression, heat.cuda(), boxes.cuda(), mask.cuda())
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        schedule.step()
        validation = predict(model, loaders["validation"])
        ap = detection_metrics(sets["validation"].records, validation, .2)["ap50"]
        history.append(dict(epoch=epoch, lr=lr, loss=float(np.mean(losses)), val_ap50=ap))
        if ap > best:
            best, best_epoch = ap, epoch
            torch.save(model.state_dict(), best_file)
    model.load_state_dict(torch.load(best_file, weights_only=True, map_location="cuda"))
    validation = predict(model, loaders["validation"])
    vr = sets["validation"].records
    cut = max(CUTS, key=lambda x: (detection_metrics(vr, validation, x)["f1"], x))
    test = predict(model, loaders["test"])
    result = detection_metrics(sets["test"].records, test, cut)
    replay = MatchedDetector(VARIANTS[variant]).cuda()
    replay.load_state_dict(torch.load(best_file, weights_only=True, map_location="cuda"))
    replay_test = predict(replay, loaders["test"])
    predictions = serial(test, size/128)
    assert serial(replay_test, size/128) == predictions
    write_json(metadata, dict(split=key, variant=variant, seed=seed, input_size=size, epochs=epochs, batch=batch,
        best_epoch=best_epoch, validation_ap50=best, threshold=cut, validation=detection_metrics(vr, validation, cut),
        test=result, test_ids=[r["id"] for r in groups["test"]], predictions=predictions, replay_exact=True,
        seconds=round(time.monotonic()-start, 2), history=history))
    print(key, variant, seed, "epoch", best_epoch, "AP50", round(result["ap50"], 4),
          "F1", round(result["f1"], 4), "seconds", round(time.monotonic()-start, 1), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available()
    rows = scene_records(FIXED)
    by_id = {r["id"]: r for r in rows}
    assert len(by_id) == 81 and sum(len(r["objects"]) for r in rows) == 72
    geometry = source_geometry(rows)
    arrays = read_arrays(rows)
    out = OUT if not args.smoke else OUT / "smoke"
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "angles.json", geometry)
    print("Crop-center angle range", min(r["angle_deg"] for r in geometry.values()),
          max(r["angle_deg"] for r in geometry.values()), flush=True)
    warm = torch.load(INPUT/"best.pt", weights_only=True, map_location="cpu")
    paths = [FIXED, *sorted((DATA/"paired_flyby_folds").glob("fold_*"))]
    for path in (paths[:1] if args.smoke else paths):
        key = "fixed" if path == FIXED else path.name
        groups = {part: [r for r in scene_records(path) if r["split"] == part] for part in PARTS}
        flybys = [{r["orbit"] for r in groups[part]} for part in PARTS]
        assert all(not a & b for i, a in enumerate(flybys) for b in flybys[i+1:])
        assert len({r["id"] for group in groups.values() for r in group}) == 81
        if key == "fixed":
            assert not (flybys[1] | flybys[2]) & EXPERIMENT_1_TRAIN
        size = 384 if key == "fixed" else 128
        stats = fit(groups["train"], arrays, geometry)
        write_json(out / f"{key}_preprocessing.json", stats)
        prepared = {r["id"]: preprocess(r, arrays, geometry, stats, size) for r in rows}
        if args.smoke:
            groups["test"] = groups["validation"]
        for seed in ([0] if args.smoke else range(3)):
            for variant in VARIANTS:
                run_one(key, variant, seed, groups, prepared, size, warm if key=="fixed" else None,
                        1 if args.smoke else 15, 8, out / key / variant / f"seed_{seed}")


if __name__ == "__main__":
    main()

