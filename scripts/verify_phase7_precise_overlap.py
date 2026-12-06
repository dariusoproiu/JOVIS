"""Independently verify ellipse overlap and report localization on common detections."""
import argparse
import json
from pathlib import Path

import numpy as np
import shapely

from build_phase7_ellipse_patches import label_geometry
from build_phase7_refinement_eval_bank import score_pixels, stored_proposals
from evaluate_phase7_ellipse_refiner import match_summary
from train_phase7_detector import scene_records

ANGLES = np.linspace(0, 2 * np.pi, 96, endpoint=False)
CIRCLE = np.column_stack((np.cos(ANGLES), np.sin(ANGLES)))


def vertices(geometry):
    shape = np.asarray(geometry).reshape(-1, 5)
    cosine, sine = np.cos(shape[:, 4]), np.sin(shape[:, 4])
    matrix = np.stack((cosine, sine, -sine, cosine), axis=1).reshape(-1, 2, 2)
    return (CIRCLE[None] * shape[:, None, 2:4]) @ matrix + shape[:, None, :2]


def exact_matrix(predicted, truth):
    if not len(truth) or not len(predicted):
        return np.zeros((len(predicted), len(truth)))
    a, b = vertices(predicted), vertices(truth)
    high_a, low_a = a.max(axis=1), a.min(axis=1)
    high_b, low_b = b.max(axis=1), b.min(axis=1)
    nonempty = (np.minimum(high_a[:, None], high_b[None]) > np.maximum(low_a[:, None], low_b[None])).all(axis=-1)
    i, j = np.nonzero(nonempty)
    result = np.zeros(nonempty.shape)
    if len(i):
        first, second = shapely.polygons(a), shapely.polygons(b)
        common = shapely.area(shapely.intersection(first[i], second[j]))
        union = shapely.area(first[i]) + shapely.area(second[j]) - common
        result[i, j] = common / np.maximum(union, 1e-10)
    return result


def centres_scored(detections, mask, side):
    if not len(detections):
        return detections, np.array([], dtype=int)
    coords = np.rint(detections[:, 1:3] * np.array(mask.shape[::-1]) / side).astype(int)
    x, y = coords.T
    valid = (0 <= x) & (x < mask.shape[1]) & (0 <= y) & (y < mask.shape[0])
    active = np.flatnonzero(valid)
    accepted = active[mask[y[active], x[active]]]
    return detections[accepted], accepted


def order(groups):
    return sorted((-g[j, 0], i, j) for i, g in enumerate(groups) for j in range(len(g)))


def aggregate(predictions, tables):
    ranked = order(predictions)
    return {f"ap{int(iou * 100)}": match_summary(tables, ranked, iou)
            for iou in (.50, .60, .70, .75, .80, .85, .90)}


def errors_for_same_candidate(references, proposals, refined, reference_overlap, refined_overlap,
                              source_indices, refined_indices, factor):
    refined_by_id = {i: k for k, i in enumerate(refined_indices)}
    comparable = []
    for j, truth in enumerate(references):
        if not len(proposals):
            continue
        i = int(reference_overlap[:, j].argmax())
        strict_base = reference_overlap[i, j]
        if strict_base < .50 or proposals[i, 0] < .20 or source_indices[i] not in refined_by_id:
            continue
        k = refined_by_id[source_indices[i]]
        result = []
        for shape, iou in ((proposals[i, 1:], strict_base), (refined[k, 1:], refined_overlap[k, j])):
            delta = (shape[4] - truth[4] + np.pi/2) % np.pi - np.pi/2
            result.append((iou, np.linalg.norm(shape[:2] - truth[:2]) / factor,
                           abs(shape[2] - truth[2]) / factor, abs(shape[3] - truth[3]) / factor,
                           float(abs(np.rad2deg(delta))) if truth[2] / truth[3] >= 1.15 else np.nan))
        comparable.append(result)
    return comparable


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("original", type=Path)
    parser.add_argument("refined", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--same-candidate", type=Path,
                        help="refined candidates in unchanged original proposal order")
    args = parser.parse_args()
    base, side = stored_proposals(args.original)
    refined, refined_side = stored_proposals(args.refined)
    if refined_side != side:
        raise ValueError("Both runs must use the same coordinate system")
    comparable = None
    if args.same_candidate:
        comparable, comparison_side = stored_proposals(args.same_candidate)
        if comparison_side != side:
            raise ValueError("The matched-candidate report uses a different coordinate system")
    records = [r for r in scene_records(args.data) if r["split"] == args.split]
    groups = [[], []]
    exact = [[], []]
    comparisons = []
    objects = 0
    for row in records:
        ident = str(row["id"])
        factor = side / row.get("width", side)
        truth = np.asarray([label_geometry(o) * np.array([factor] * 4 + [1]) for o in row["objects"]]).reshape(-1, 5)
        objects += len(truth)
        mask = score_pixels(args.data, row)
        old, old_indices = centres_scored(base[ident], mask, side)
        new, _ = centres_scored(refined[ident], mask, side)
        groups[0].append(old)
        groups[1].append(new)
        original_iou, refined_iou = exact_matrix(old[:, 1:], truth), exact_matrix(new[:, 1:], truth)
        exact[0].append(original_iou)
        exact[1].append(refined_iou)
        if comparable is not None:
            if len(base[ident]) != len(comparable[ident]):
                raise ValueError(f"{ident} changed its raw proposal count before matching")
            updated, index = centres_scored(comparable[ident], mask, side)
            updated_iou = exact_matrix(updated[:, 1:], truth)
            comparisons.extend(errors_for_same_candidate(truth, old, updated, original_iou, updated_iou,
                                                          old_indices, index, factor))
    fields = ("iou", "centre_error_original_px", "major_error_original_px", "minor_error_original_px", "angle_error_degrees")
    result = dict(scenes=len(records), reference_objects=objects, polygon_vertices=len(ANGLES),
                  original=aggregate(groups[0], exact[0]), refined=aggregate(groups[1], exact[1]))
    if comparisons:
        paired = np.asarray(comparisons)
        medians = np.nanmedian(paired, axis=0)
        clean = lambda vector: {key: (float(value) if np.isfinite(value) else None)
                                for key, value in zip(fields, vector)}
        result["same_candidate_matches"] = dict(instances=len(comparisons), original=clean(medians[0]),
                                                  refined=clean(medians[1]))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(result, flush=True)


if __name__ == "__main__":
    main()
