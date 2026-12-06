"""Freeze the final refinement configuration using validation scenes only."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from evaluate_phase7_ellipse_refiner import Cohort, axial_average, candidate_geometry, trained_predictions
from phase7_rgb_rim_refinement import apply_adjustments, source_adjustments
from train_phase7_ellipse_detector import cv2, metrics, overlap

FAMILIES = {
    "crop48": ("refiner", "", "validation_refiner48.json"),
    "crop80": ("refiner_proposal_80", "_80", "validation_refiner80.json"),
    "affine72": ("refiner_canonical", "_canonical", "validation_canonical.json"),
}


def family(cohort, root, name, selection):
    directory, _, _ = FAMILIES[name]
    weights = root / directory / selection["checkpoint"]
    predicted, confidence = trained_predictions(weights, cohort.patches, selection["tta"])
    update = candidate_geometry(cohort, predicted[selection["method"]], confidence, selection["strength"])
    score_multiplier = np.maximum(.22, confidence) ** selection["confidence_power"]
    return update, score_multiplier


def scale_axes(points, scales):
    update = points.copy()
    update[:, 2:4] *= scales
    switched = update[:, 2] < update[:, 3]
    update[switched, 2:4] = update[switched, 2:4][:, ::-1]
    update[switched, 4] += np.pi / 2
    return update


def suppress(groups, cut):
    if cut is None:
        return groups
    output = []
    for group in groups:
        ordered = sorted(group, key=lambda x: -x[0])
        retained = []
        minima = []
        maxima = []
        for record in ordered:
            polygon = record[2]
            origin, end = polygon.min(axis=0), polygon.max(axis=0)
            if minima:
                refers = (np.minimum(end, maxima) > np.maximum(origin, minima)).all(axis=1)
                cross = [retained[i][2] for i in np.flatnonzero(refers)]
                if any(overlap(polygon, prior) > cut for prior in cross):
                    continue
            retained.append(record)
            minima.append(origin)
            maxima.append(end)
        output.append(retained)
    return output


def combine(members, predictions):
    shapes, factors = zip(*(predictions[member] for member in members))
    shape = axial_average(np.stack(shapes)) if len(shapes) > 1 else shapes[0]
    factor = np.prod(np.stack(factors), axis=0) ** (1 / len(factors))
    return shape, factor


def update_groups(cohort, points, multiplier, scales):
    refined = cohort.replacement(scale_axes(points, scales), multiplier, 0)
    for (i, j), conf in zip(cohort.indices, multiplier):
        score, shape, contour = refined[i][j]
        refined[i][j] = (score * float(conf), shape, contour)
    return refined


def evaluation_cut(cohort, groups):
    best = [0., 0.]
    for cut in (.10, .15, .20, .25, .30, .40, .50, .60):
        subset = [[x for x in group if x[0] >= cut] for group in groups]
        stats = metrics(cohort.rows, subset, cohort.side, threshold=cut, measure=False)
        hits = stats["true_positives"]
        precision = hits / max(hits + stats["false_positives"], 1)
        recall = stats["recall"]
        f1 = 2 * precision * recall / max(precision + recall, 1e-8)
        best = max(best, [f1, cut])
    return best[1]


def select(dataset, root, activated):
    cohorts, predictions, selections = {}, {}, {}
    for name in activated:
        _, suffix, report = FAMILIES[name]
        freeze = json.loads((root / report).read_bytes())["selected"]
        selections[name] = freeze
        cohort = Cohort(dataset, "validation", root / "proposals_rgb/validation.npz",
                        root / f"validation_bank{suffix}")
        if cohorts and not np.array_equal(cohort.indices, next(iter(cohorts.values())).indices):
            raise ValueError("The refinement variants used different proposal rows")
        cohorts[name] = cohort
        predictions[name] = family(cohort, root, name, freeze)
    common = next(iter(cohorts.values()))
    del cohorts
    base = common.fast_report(common.unrefined, common.overlaps(common.unrefined))
    mixes = [[name] for name in activated]
    if len(activated) > 1:
        mixes.append(list(activated))
    if len(activated) > 2:
        mixes.extend([[activated[i], activated[j]] for i in range(len(activated)) for j in range(i+1, len(activated))])
    configs = []
    for mix in mixes:
        shape, multiplier = combine(mix, predictions)
        for scales in ((1., 1.), (.95, .95), (1.05, 1.05), (1.05, 1.), (1., 1.05), (.95, 1.), (1., .95)):
            result = update_groups(common, shape, multiplier, scales)
            measured = common.fast_report(result, common.overlaps(result))
            configs.append(dict(members=mix, axis_scales=scales, nms=None, **measured))
            if scales == (1., 1.):
                print("Validation", mix, measured, flush=True)
    threshold = .95 * base["ap50"]
    to_rank = lambda item: item["ap75"] + .25 * item["ap50"]
    initial = sorted((item for item in configs if item["ap50"] >= threshold), key=to_rank, reverse=True)[:3]
    if not initial:
        raise ValueError("The new configurations did not preserve the minimum AP50 on validation")
    for item in initial:
        shape, multiplier = combine(item["members"], predictions)
        result = update_groups(common, shape, multiplier, item["axis_scales"])
        for nms in (.52, .66):
            pruned = suppress(result, nms)
            measured = common.fast_report(pruned, common.overlaps(pruned))
            configs.append(dict(item, nms=nms, **measured))
    final = max((item for item in configs if item["ap50"] >= threshold), key=to_rank)
    shape, multiplier = combine(final["members"], predictions)
    candidates = update_groups(common, shape, multiplier, final["axis_scales"])
    rim, evidence = source_adjustments(dataset, common, candidates)
    for strength in (.50, 1.):
        observed = suppress(apply_adjustments(candidates, rim, strength), final["nms"])
        measured = common.fast_report(observed, common.overlaps(observed))
        configs.append(dict(final, rim_strength=strength, **measured))
    final = max((item for item in configs if item["ap50"] >= threshold), key=to_rank)
    if final.get("rim_strength"):
        candidates = apply_adjustments(candidates, rim, final["rim_strength"])
    output = suppress(candidates, final["nms"])
    cut = evaluation_cut(common, output)
    return dict(validation_base=base, selected=dict(final, cutoff=cut), family_selections=selections,
                candidates=configs, optional_rgb_rim_adjustment=evidence)


def write_predictions(path, cohort, output):
    offsets = np.cumsum([0, *map(len, output)])
    values = np.asarray([[confidence, *geometry] for group in output for confidence, geometry, _ in group])
    np.savez_compressed(path, offsets=offsets, proposals=values, ids=np.asarray([str(r["id"]) for r in cohort.rows]),
                        side=cohort.side)


def evaluate(dataset, root, selection):
    proposal_path = root / "proposals_rgb/test.npz"
    predictions = {}
    common = None
    for name in selection["selected"]["members"]:
        _, suffix, _ = FAMILIES[name]
        cohort = Cohort(dataset, "test", proposal_path, root / f"test_bank{suffix}")
        if common is not None and not np.array_equal(cohort.indices, common.indices):
            raise ValueError("The refinement variants used different test proposal rows")
        predictions[name] = family(cohort, root, name, selection["family_selections"][name])
        common = cohort if common is None else common
    settings = selection["selected"]
    points, multiplier = combine(settings["members"], predictions)
    unpruned = update_groups(common, points, multiplier, settings["axis_scales"])
    if settings.get("rim_strength"):
        adjustments, _ = source_adjustments(dataset, common, unpruned)
        unpruned = apply_adjustments(unpruned, adjustments, settings["rim_strength"])
    output = suppress(unpruned, settings["nms"])
    write_predictions(root / "test_refined_unpruned.npz", common, unpruned)
    write_predictions(root / "test_refined.npz", common, output)
    cut = settings["cutoff"]
    report = dict(original=common.test_report(common.unrefined), refined=common.test_report(output),
                  refined_at_validation_cutoff={str(iou): metrics(common.rows, output, common.side,
                                                                   threshold=cut, min_iou=iou)
                                                for iou in (.50, .75)}, selected=selection)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--families", nargs="+", choices=FAMILIES, default=list(FAMILIES))
    parser.add_argument("--frozen", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    if args.frozen:
        selection = json.loads(args.frozen.read_bytes())
        result = evaluate(args.data, args.root, selection)
        print({name: result[name] for name in ("original", "refined")}, flush=True)
    else:
        result = select(args.data, args.root, args.families)
        print(result["selected"], flush=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
