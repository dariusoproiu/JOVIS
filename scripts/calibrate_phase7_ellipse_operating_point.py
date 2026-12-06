"""Choose an operating point on RGB validation scenes and score it on the frozen test."""
import json

import torch

from package_phase7_training_results import REPORT, RGB, get_predictions, test_rows
from train_phase7_detector import scene_records
from train_phase7_ellipse_detector import metrics


def threshold_scores(rows, predictions, threshold, iou):
    active = [[entry for entry in batch if entry[0] >= threshold] for batch in predictions]
    scores = metrics(rows, active, 192, threshold=threshold, measure=False, min_iou=iou)
    hits, false = scores["true_positives"], scores["false_positives"]
    precision = hits / max(hits + false, 1)
    recall = scores["recall"]
    return dict(cutoff=threshold, iou=iou, precision=precision, recall=recall, true_positives=hits,
                false_positives=false, f1=2 * precision * recall / max(precision + recall, 1e-8))


def main():
    torch.set_num_threads(3)
    validation = [row for row in scene_records(RGB) if row["split"] == "validation"]
    test = test_rows(RGB)
    predictions = get_predictions("rgb_ellipse_run", RGB, validation, 192)
    print("Decoded full RGB validation split", flush=True)
    records = [threshold_scores(validation, predictions, threshold, .5)
               for threshold in (.15, .20, .25, .30, .40, .50, .60, .70, .80, .90)]
    best = max(records, key=lambda row: (row["f1"], row["cutoff"]))
    predicted = get_predictions("rgb_ellipse_run", RGB, test, 192)
    scored = {f"iou_{int(iou * 100)}": threshold_scores(test, predicted, best["cutoff"], iou) for iou in (.5, .75)}
    result = dict(validation_grid=records, selected=best, test=scored)
    (REPORT / "rgb_ellipse_operating_point.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(scored, flush=True)


if __name__ == "__main__":
    main()
