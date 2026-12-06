"""Freeze one paired shape refiner for both the RGB and methane-assisted proposals."""
import argparse
import json
from pathlib import Path

import torch

from evaluate_phase7_ellipse_refiner import Cohort, METHODS, candidate_geometry, trained_predictions
from run_phase7_precision_ellipse_pipeline import write_predictions

ARMS = ("rgb", "methane")


def load_cohorts(dataset, root, split):
    return {arm: Cohort(dataset, split, root / f"paired_proposals_{arm}/{split}.npz",
                        root / f"paired_{arm}_{split}_bank") for arm in ARMS}


def baseline_metrics(cohorts):
    return {arm: c.fast_report(c.unrefined, c.overlaps(c.unrefined)) for arm, c in cohorts.items()}


def validation(dataset, root):
    cohorts = load_cohorts(dataset, root, "validation")
    baseline = baseline_metrics(cohorts)
    refs = [root / "refiner_proposal_80/epoch_03.pt",
            *(root / f"refiner_paired/epoch_{number:02d}.pt" for number in (4, 8, 12))]
    logging = [dict(checkpoint=None, arms=baseline)]
    for checkpoint in refs:
        predictions = {arm: trained_predictions(checkpoint, cohort.patches, 2) for arm, cohort in cohorts.items()}
        for name in METHODS:
            for strength in (.50, .80, 1.):
                for confidence_power in (0., .6):
                    stats = {}
                    for arm, c in cohorts.items():
                        choices, confidence = predictions[arm]
                        updated = candidate_geometry(c, choices[name], confidence, strength)
                        adjusted = c.replacement(updated, confidence, confidence_power)
                        stats[arm] = c.fast_report(adjusted, c.overlaps(adjusted))
                    logging.append(dict(checkpoint=checkpoint.relative_to(root).as_posix(), method=name,
                                        strength=strength, confidence_power=confidence_power, arms=stats))
    baseline_ap50 = sum(value["ap50"] for value in baseline.values())
    acceptable = [item for item in logging if sum(v["ap50"] for v in item["arms"].values()) >= .90 * baseline_ap50]
    selected = max(acceptable, key=lambda row: sum(x["ap75"] + .35 * x["ap50"] for x in row["arms"].values()))
    return dict(selected=selected, validation_baseline=baseline, validation_search=logging)


def test(dataset, root, final):
    cohorts = load_cohorts(dataset, root, "test")
    selected = final["selected"]
    report = {}
    for arm, c in cohorts.items():
        adjusted = c.unrefined
        if selected["checkpoint"] is not None:
            weights = root / selected["checkpoint"]
            choices, confidence = trained_predictions(weights, c.patches, 2)
            updated = candidate_geometry(c, choices[selected["method"]], confidence, selected["strength"])
            adjusted = c.replacement(updated, confidence, selected["confidence_power"])
        report[arm] = dict(original=c.test_report(c.unrefined), refined=c.test_report(adjusted))
        write_predictions(root / f"paired_refined_{arm}.npz", c, adjusted)
    return dict(selection=selected, arms=report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--frozen", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(3)
    if args.frozen:
        summary = test(args.data, args.root, json.loads(args.frozen.read_bytes()))
        print({arm: {k: (v["ap50"]["ellipse_ap"], v["ap75"]["ellipse_ap"]) for k, v in report.items()}
               for arm, report in summary["arms"].items()}, flush=True)
    else:
        summary = validation(args.data, args.root)
        print(summary["selected"], flush=True)
    args.output.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
