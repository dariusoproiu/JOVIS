"""Select ellipse refinement on validation, then score the frozen test scenes."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from build_phase7_ellipse_patches import label_geometry
from build_phase7_refinement_eval_bank import score_pixels, stored_proposals
from phase7_canonical_ellipse import ellipse_map
from train_phase7_detector import scene_records
from train_phase7_ellipse_detector import cv2, metrics, overlap, polygons
from train_phase7_ellipse_refiner import Refiner

METHODS = ("direct", "raster", "combined")


def from_moments(raster):
    size = raster.shape[-1]
    grid = 2 * (np.arange(size) + .5) / size - 1
    yy, xx = np.meshgrid(grid, grid, indexing="ij")
    coords = np.stack((xx.flatten(), yy.flatten()), axis=1)
    weights = np.clip((raster.reshape(len(raster), -1) - .45) / .16, 0., 1.)
    total = weights.sum(axis=1).clip(.01)
    center = (weights @ coords) / total[:, None]
    residuals = coords[None, :, :] - center[:, None, :]
    covariance = np.einsum("bni,bnj,bn->bij", residuals, residuals, weights) / total[:, None, None]
    radii, directions = np.linalg.eigh(covariance)
    major_vector = directions[:, :, 1]
    angle = np.arctan2(major_vector[:, 1], major_vector[:, 0])
    shape = np.column_stack((center, 2 * np.sqrt(radii[:, ::-1].clip(.0004)), angle))
    return shape, (total >= 8) & (total <= .65 * size**2)


def axial_average(shapes, axis=0):
    a, b = shapes[..., 2], shapes[..., 3]
    eccentric = (1 - b / a.clip(.001)).clip(.02)
    sine = (eccentric * np.sin(2 * shapes[..., 4])).mean(axis=axis)
    cosine = (eccentric * np.cos(2 * shapes[..., 4])).mean(axis=axis)
    centre_axes = shapes[..., :4].mean(axis=axis)
    return np.concatenate((centre_axes, (.5 * np.arctan2(sine, cosine))[..., None]), axis=-1)


def run_refiner(model, patches, flips):
    direct, raster, confidences = [], [], []
    with torch.inference_mode():
        for start in range(0, len(patches), 112):
            batch = torch.from_numpy(np.array(patches[start:start + 112]))
            shapes, masks, scores = [], [], []
            for dims in flips:
                inp = batch.flip(dims) if dims else batch
                geometry, mask, presence = model(inp)
                p = geometry.numpy()
                angle = np.arctan2(p[:, 4], p[:, 5]) / 2
                converted = np.column_stack((p[:, :4], angle))
                if 1 in dims:
                    converted[:, 1] *= -1
                    converted[:, 4] *= -1
                if 2 in dims:
                    converted[:, 0] *= -1
                    converted[:, 4] *= -1
                masks.append((mask.flip(dims) if dims else mask).sigmoid().numpy())
                shapes.append(converted)
                scores.append(presence.sigmoid().numpy())
            point = axial_average(np.stack(shapes))
            contour, stable = from_moments(np.stack(masks).mean(axis=0))
            contour[~stable] = point[~stable]
            direct.append(point)
            raster.append(contour)
            confidences.append(np.asarray(scores).mean(axis=0))
    return np.concatenate(direct), np.concatenate(raster), np.concatenate(confidences)


def interpolate(base, update, amount):
    centre = base[:, :2] + amount * (update[:, :2] - base[:, :2])
    axes = np.exp(np.log(base[:, 2:4]) + amount * np.log(update[:, 2:4] / base[:, 2:4]))
    bias = (update[:, 4] - base[:, 4] + np.pi / 2) % np.pi - np.pi / 2
    return np.column_stack((centre, axes, base[:, 4] + amount[:, 0] * bias))


def match_matrix(proposals, targets):
    if not len(targets):
        return np.empty((len(proposals), 0))
    return np.asarray([[overlap(poly, truth) for truth in targets] for _, _, poly in proposals]).reshape(
        len(proposals), len(targets))


def match_summary(matrices, ranked, iou):
    matched = [np.zeros(m.shape[1], dtype=bool) for m in matrices]
    hits = np.zeros(len(ranked))
    for k, (_, i, j) in enumerate(ranked):
        values = matrices[i][j]
        if len(values):
            candidates = np.where(matched[i], 0, values)
            best = int(candidates.argmax())
            if candidates[best] >= iou:
                matched[i][best] = True
                hits[k] = 1
    count = max(1, sum(len(r) for r in matched))
    precision = hits.cumsum() / np.arange(1, len(hits) + 1)
    recall = hits.cumsum() / count
    ap = np.mean([precision[recall >= r].max(initial=0.) for r in np.linspace(0, 1, 101)])
    return float(ap)


class Cohort:
    def __init__(self, dataset, split, proposals, bank):
        self.rows = [row for row in scene_records(dataset) if row["split"] == split]
        by_id, self.side = stored_proposals(proposals)
        self.patches = np.load(bank / "patches.npy", mmap_mode="r")
        with np.load(bank / "positions.npz") as metadata:
            self.indices = metadata["indices"]
            self.extents = metadata["extents"]
            self.frames = metadata["frames"] if "frames" in metadata else None
            if list(metadata["ids"]) != [str(row["id"]) for row in self.rows]:
                raise ValueError("The refinement crop order differs from the split manifest")
        self.base = [by_id[str(row["id"])] for row in self.rows]
        self.point = np.stack([self.base[i][j, 1:] for i, j in self.indices])
        self.masks = [score_pixels(dataset, row) for row in self.rows]
        self.references = [[polygons(label_geometry(obj) * np.array(
            [self.side / row.get("width", self.side)] * 4 + [1])) for obj in row["objects"]] for row in self.rows]
        self.unrefined = [[(float(score), shape, polygons(shape)) for score, *coords in proposals
                           for shape in [np.asarray(coords)]] for proposals in self.base]

    def project(self, predicted):
        if self.frames is not None:
            return ellipse_map(predicted, self.frames, self.point[:, :2])
        raw = predicted.copy()
        raw[:, :4] *= self.extents[:, None]
        raw[:, :2] += self.point[:, :2]
        return raw

    def restrict(self, updates):
        for (i, _), geometry, original in zip(self.indices, updates, self.point):
            h, w = self.masks[i].shape
            x, y = np.rint(geometry[:2] * np.array([w, h]) / self.side).astype(int)
            if not (0 <= x < w and 0 <= y < h and self.masks[i][y, x]):
                geometry[:] = original

    def replacement(self, updates, reliability, power):
        refined = [items.copy() for items in self.unrefined]
        for (i, j), g, conf in zip(self.indices, updates, reliability):
            score = float(self.base[i][j, 0]) * float(max(.22, conf))**power
            refined[i][j] = (score, g, polygons(g))
        return refined

    def overlaps(self, groups):
        return [match_matrix(batch, expected) for batch, expected in zip(groups, self.references)]

    @staticmethod
    def ranking(groups):
        return sorted([(-item[0], i, j) for i, batch in enumerate(groups) for j, item in enumerate(batch)])

    def fast_report(self, groups, matrices):
        order = self.ranking(groups)
        return dict(ap50=match_summary(matrices, order, .5), ap75=match_summary(matrices, order, .75))

    def test_report(self, groups):
        return dict(ap50=metrics(self.rows, groups, self.side),
                    ap75=metrics(self.rows, groups, self.side, min_iou=.75))


def trained_predictions(checkpoint, bank, flip_count):
    model = Refiner()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    flips = [(), (2,), (1,), (1, 2)][:flip_count]
    a, b, confidence = run_refiner(model, bank, flips)
    return dict(direct=a, raster=b, combined=axial_average(np.stack((a, b)))), confidence


def candidate_geometry(cohort, prediction, confidence, strength):
    amount = np.full((len(prediction), 1), strength)
    amount *= np.clip((confidence[:, None] - .12) / .45, .05, 1.)
    update = interpolate(cohort.point, cohort.project(prediction), amount)
    cohort.restrict(update)
    return update


def validate(cohort, checkpoints, flip_count, search):
    baseline = cohort.fast_report(cohort.unrefined, cohort.overlaps(cohort.unrefined))
    print("Baseline", baseline, flush=True)
    records = []
    for checkpoint in checkpoints:
        predictions, confidence = trained_predictions(checkpoint, cohort.patches, flip_count)
        for method in METHODS:
            for strength in ((.60, 1.) if search else (.80,)):
                update = candidate_geometry(cohort, predictions[method], confidence, strength)
                groups = cohort.replacement(update, confidence, 0)
                matrices = cohort.overlaps(groups)
                for power in ((0., .6, 1.2) if search else (0., .6)):
                    scores = cohort.fast_report(cohort.replacement(update, confidence, power), matrices)
                    records.append(dict(checkpoint=checkpoint.name, method=method, strength=strength,
                                        confidence_power=power, tta=flip_count, **scores))
        latest = [r for r in records if r["checkpoint"] == checkpoint.name]
        print(max(latest, key=lambda row: row["ap75"]), flush=True)
    usable = [row for row in records if row["ap50"] >= .95 * baseline["ap50"]]
    if not usable:
        usable = records
    best = max(usable, key=lambda row: row["ap75"] + .25 * row["ap50"])
    return dict(baseline=baseline, selected=best, candidates=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("proposals", type=Path)
    parser.add_argument("bank", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--epochs", type=int, nargs="+")
    parser.add_argument("--tta", type=int, choices=(1, 2, 4), default=2)
    parser.add_argument("--select", type=Path)
    parser.add_argument("--search", action="store_true")
    parser.add_argument("--export-proposals", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    cohort = Cohort(args.data, args.split, args.proposals, args.bank)
    if args.select:
        frozen = json.loads(args.select.read_bytes())["selected"]
        path = args.weights / frozen["checkpoint"]
        method, weight, power = frozen["method"], frozen["strength"], frozen["confidence_power"]
        predicted, confidence = trained_predictions(path, cohort.patches, frozen["tta"])
        updated = candidate_geometry(cohort, predicted[method], confidence, weight)
        refined = cohort.replacement(updated, confidence, power)
        outcome = dict(selection=frozen, original=cohort.test_report(cohort.unrefined),
                       refined=cohort.test_report(refined))
        if args.export_proposals:
            offsets = np.cumsum([0, *map(len, refined)])
            data = np.asarray([[conf, *shape] for batch in refined for conf, shape, _ in batch])
            np.savez_compressed(args.export_proposals, offsets=offsets, proposals=data,
                                ids=np.asarray([str(row["id"]) for row in cohort.rows]), side=cohort.side)
        print(outcome, flush=True)
    else:

        if args.epochs:
            paths = [args.weights / f"epoch_{epoch:02d}.pt" for epoch in args.epochs]
        else:
            paths = [args.weights] if args.weights.is_file() else sorted(args.weights.glob("epoch_*.pt"))
        if any(not path.is_file() for path in paths):
            raise FileNotFoundError("An explicitly selected checkpoint is incomplete")
        if args.split != "validation" or not paths:
            raise ValueError("Selection requires validation scenes and completed checkpoints")
        outcome = validate(cohort, paths, args.tta, args.search)
    args.output.write_text(json.dumps(outcome, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
