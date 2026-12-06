"""Reproduce the paired test scores and package checkpoints, metrics and review images."""
import csv
import hashlib
import json
import zipfile

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import DataLoader

from build_phase7_rgb_geometry import DEST
from phase7_geometry import rgb_preview, stretch
from train_phase7_detector import (
    Scenes, VortexDetector, evaluate as box_evaluate, metrics as box_metrics, scene_records,
)
from train_phase7_ellipse_detector import (
    EllipseDetector, evaluate as shape_evaluate, metrics as shape_metrics,
)

REPORT = DEST / "results"
CPU = torch.device("cpu")
PAIR_DATA = {
    "expanded": DEST / "paired_geometry_expanded",
    "transfer": DEST / "paired_geometry_expanded",
    "extension": DEST / "paired_geometry_augmented_train",
    "rotation": DEST / "paired_holdout_pj31",
}
RGB = DEST / "rgb_geometry"
LABEL = "#ffe843"
PREDICTION = "#55eaff"
RGB_RUNS = ("rgb_box_run", "rgb_ellipse_run", "rgb_shape_quality_run")
PAIRED_RUNS = tuple(f"{protocol}_{kind}_{channel}" for protocol in PAIR_DATA
                    for kind in ("box", "ellipse") for channel in ("rgb", "methane"))
RUNS = RGB_RUNS + PAIRED_RUNS


def test_rows(path):
    return [row for row in scene_records(path) if row["split"] == "test"]


def get_predictions(run, data, records, side=None):
    oriented = "ellipse" in run or run == "rgb_shape_quality_run"
    model = EllipseDetector() if oriented else VortexDetector()
    model.load_state_dict(torch.load(DEST / run / "best.pt", map_location=CPU, weights_only=True))
    inputs = Scenes(data, records, run.endswith("_methane"), rgb_size=side, geometry=oriented,
                    paired_stretch=run.split("_", 1)[0] in {"transfer", "extension", "rotation"})
    predict = shape_evaluate if oriented else box_evaluate
    return predict(model, DataLoader(inputs, batch_size=8), CPU)


def polygon(draw, coordinates, color, factor, width=2):
    points = [tuple(np.asarray(point) * factor) for point in coordinates]
    draw.line(points + points[:1], fill=color, width=width)


def paired_images(dataset, record):
    with np.load(dataset / record["tensor"]) as bands:
        raw = bands["observed"]
        valid = bands["input_valid_mask"]
        rgb = rgb_preview(raw[1:], valid)
        methane = np.repeat(stretch(raw[0], valid)[:, :, None], 3, axis=2)
        methane[~valid] = (52, 59, 70)
        return rgb, Image.fromarray(methane)


def annotate(photo, record, predictions, threshold, mode):
    factor = photo.width / record.get("width", 128)
    painter = ImageDraw.Draw(photo)
    if "score_box_xyxy" in record:
        painter.rectangle((np.asarray(record["score_box_xyxy"]) * factor).tolist(), outline="#fffafa")
    for obj in record["objects"]:
        if mode == "box":
            painter.rectangle((np.asarray(obj["box_xyxy"]) * factor).tolist(), outline=LABEL, width=2)
        else:
            polygon(painter, obj["polygon"], LABEL, factor)
    for entry in predictions:
        if entry[0] < threshold:
            continue
        if mode == "box":
            painter.rectangle((np.asarray(entry[1]) * factor).tolist(), outline=PREDICTION, width=2)
            centre = entry[1][:2]
        else:
            polygon(painter, entry[2], PREDICTION, factor)
            centre = entry[1][:2]
        painter.text(tuple(np.asarray(centre) * factor), f'{entry[0]:.2f}', fill=PREDICTION, stroke_width=1,
                     stroke_fill="black")


def paired_sheet(records, outputs, reports, kind, protocol):
    columns = ("Reviewed RGB", "Measured methane / shared pixels", "RGB model", "RGB + methane model")
    tile, gap = 220, 12
    sheet = Image.new("RGB", ((tile + gap) * 4 + gap, (tile + gap + 18) * len(records) + 52), "#17202a")
    draw = ImageDraw.Draw(sheet)
    draw.text((gap, 8), "Yellow = annotation   Cyan = prediction   White = reviewed region", fill="white")
    for k, title in enumerate(columns):
        draw.text((gap + (tile + gap) * k, 28), title, fill="white")
    for i, record in enumerate(records):
        rgb, methane = paired_images(PAIR_DATA[protocol], record)
        y = 52 + i * (tile + gap + 18)
        for k, image in enumerate((rgb, methane, rgb, rgb)):
            card = image.resize((tile, tile), Image.Resampling.BICUBIC)
            model = f"{protocol}_{kind}_{'rgb' if k == 2 else 'methane'}"
            predictions = outputs[model][i] if k >= 2 else []
            cut = reports[model].get("threshold", .2)
            # Predictions live on the original 128-pixel grid, so the common scale applies.
            annotate(card, record, predictions, cut, kind)
            sheet.paste(card, (gap + (tile + gap) * k, y))
        label = "ellipse" if record["objects"] else "background"
        draw.text((gap, y + tile + 2), f'{record["id"]}  PJ{record["orbit"]}  {label}', fill="white")
    sheet.save(REPORT / f"{protocol}_{kind}_test_overlays.png")


def paired_annotation_sheet():
    folder = PAIR_DATA["extension"] / "review"
    sections = []
    for split in ("train", "validation", "test"):
        with Image.open(folder / f"{split}.png") as file:
            sections.append((split.title(), file.convert("RGB")))
    width = max(panel.width for _, panel in sections) + 32
    height = sum(panel.height + 38 for _, panel in sections) + 38
    sheet = Image.new("RGB", (width, height), "#17202a")
    draw = ImageDraw.Draw(sheet)
    draw.text((16, 10), "All 40 paired regions   RGB and measured methane   Yellow = ellipse   Cyan = reviewed bounds",
              fill="white")
    y = 31
    for name, panel in sections:
        draw.text((16, y + 3), name, fill="white")
        sheet.paste(panel, (16, y + 21))
        y += panel.height + 38
    sheet.save(REPORT / "all_paired_annotations.png")


def stats_equal(first, second, fields):
    if any(not np.isclose(first[key], second[key], atol=1e-10) for key in fields):
        raise ValueError(f"Unable to reproduce benchmark: {first} versus {second}")


def verify_and_render_paired(reports):
    tests = {protocol: test_rows(dataset) for protocol, dataset in PAIR_DATA.items()}
    outputs = {}
    row_log = []
    for run in PAIRED_RUNS:
        protocol = run.split("_", 1)[0]
        records = tests[protocol]
        predictions = get_predictions(run, PAIR_DATA[protocol], records)
        outputs[run] = predictions
        report = reports[run]
        if "ellipse" in run:
            observed = shape_metrics(records, predictions, None)
            strict = shape_metrics(records, predictions, None, min_iou=.75)
            for estimate, key in ((observed, "test_ap50"), (strict, "test_ap75")):
                stats_equal(estimate, report[key], ("ellipse_ap", "true_positives", "false_positives"))
        else:
            observed = box_metrics(records, predictions, report["threshold"])
            stats_equal(observed, report["test"], ("ap50", "tp", "fp"))
        for record, group in zip(records, predictions):
            for entry in group:
                row_log.append((run, record["id"], record["orbit"], entry[0],
                                json.dumps(np.asarray(entry[1]).round(6).tolist())))
    with (REPORT / "paired_test_predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("run", "scene", "flyby", "score", "box_xyxy_or_cx_cy_a_b_theta_radians"))
        writer.writerows(row_log)
    for protocol, records in tests.items():
        for kind in ("box", "ellipse"):
            paired_sheet(records, outputs, reports, kind, protocol)


def representative_rgb(reports):
    rows = test_rows(RGB)
    selected = []
    for orbit in sorted({r["orbit"] for r in rows}):
        cohort = [r for r in rows if r["orbit"] == orbit]
        selected.extend([r for r in cohort if r["objects"]][::max(1, sum(bool(r["objects"]) for r in cohort) // 3)][:3])
        selected.extend([r for r in cohort if not r["objects"]][:1])
    boxes = get_predictions("rgb_box_run", RGB, selected, 192)
    shapes = get_predictions("rgb_ellipse_run", RGB, selected, 192)
    shape_cut = json.loads((REPORT / "rgb_ellipse_operating_point.json").read_bytes())["selected"]["cutoff"]
    sheet = Image.new("RGB", (4 * 398, 218 * ((len(selected) + 3) // 4) + 30), "#17202a")
    draw = ImageDraw.Draw(sheet)
    draw.text((10, 8), "Held-out RGB scenes   Panels show the box model and oriented ellipse model   Yellow = label   Cyan = prediction", fill="white")
    for i, (row, box, shape) in enumerate(zip(selected, boxes, shapes)):
        scaled = dict(row, width=192, objects=[])
        for obj in row["objects"]:
            scale = 192 / row["width"]
            scaled["objects"].append(dict(box_xyxy=(np.asarray(obj["box_xyxy"]) * scale).tolist(),
                                          polygon=(np.asarray(obj["polygon"]) * scale).tolist()))
        with Image.open(RGB / row["image"]) as image:
            photo = image.convert("RGB").resize((192, 192), Image.Resampling.BICUBIC)
        x, y = 4 + i % 4 * 398, 30 + i // 4 * 218
        for offset, mode, predictions, cut in (
            (0, "box", box, reports["rgb_box_run"]["threshold"]), (196, "ellipse", shape, shape_cut)
        ):
            card = photo.copy()
            annotate(card, scaled, predictions, cut, mode)
            sheet.paste(card, (x + offset, y))
        draw.text((x, y + 195), f'PJ{row["orbit"]}  {row["id"]}  {len(row["objects"])} labels', fill="white")
    sheet.save(REPORT / "rgb_test_overlays.png")


def write_summary(reports):
    descriptions = {
        "rgb_box_run": "Original RGB / boxes",
        "rgb_ellipse_run": "Original RGB / oriented ellipses",
        "rgb_shape_quality_run": "RGB / filtered training and filtered test",
        "rgb_full_on_filtered_test": "RGB / full training on the same filtered test",
    }
    filtered_reference = json.loads((REPORT / "rgb_full_training_on_shape_quality_test.json").read_bytes())
    operating = json.loads((REPORT / "rgb_ellipse_operating_point.json").read_bytes())
    comparison = dict(reports, rgb_full_on_filtered_test=filtered_reference)
    stats = []
    for run, report in comparison.items():
        name = descriptions.get(run, run.replace("_", " "))
        if "test_ap50" in report:
            result = report["test_ap50"]
            row = (name, result["scenes"], result["instances"], f'{result["ellipse_ap"]:.3f}',
                   f'{report["test_ap75"]["ellipse_ap"]:.3f}', result["true_positives"], result["false_positives"])
        else:
            result = report["test"]
            row = (name, result["scenes"], result["labelled_objects"], f'{result["ap50"]:.3f}',
                   "-", result["tp"], result["fp"])
        stats.append("| " + " | ".join(map(str, row)) + " |")
    table = "\n".join(stats)
    matched = reports["rgb_ellipse_run"]["test_ap50"]["matched_shape_medians"]
    (REPORT / "RESULTS.md").write_text(f"""# JOVIS held-out results

The data ZIP dated 2026-12-05 supplies the benchmark inputs and training scripts. The detectors here are a convolutional baseline and its oriented-ellipse variant. The proposed full MGV-DETR architecture remains a subsequent experiment. The paired supervised sample is below the project's original broad-fusion feasibility gate of roughly 2,000 labels across at least 15 flybys. Full RGB uses original 384-pixel JVH subjects processed at 192 pixels and splits by flyby and catalogue ID. The paired benchmark evaluates the same reviewed regions and seven directly drawn test vortices in PJ33 and PJ34 in both input arms. Box counts use each run's validation-selected threshold. Ellipse counts use a fixed score cutoff of 0.2. Average precision uses the full ranked detection list after model decoding.

| Run | Test scenes or regions | Reference objects | AP50 | AP75 | Hits | False positives |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{table}

The median IoU among matched RGB ellipses was {matched["iou"]:.3f}. Median centre error was {matched["centre_original_px"]:.2f} original 384-pixel image pixels, median absolute aspect-ratio error was {matched["aspect_ratio_error"]:.3f}, and median absolute orientation error was {matched["orientation_error_deg"]:.1f} degrees on matched ellipses with reference aspect ratio at least 1.15. The metrics JSON files include all computed shape errors and performance by held-out flyby. On the full RGB run, a separate score cutoff of {operating["selected"]["cutoff"]:.2f} chosen to maximize F1 on validation produced {operating["test"]["iou_50"]["precision"]:.1%} test precision and {operating["test"]["iou_50"]["recall"]:.1%} test recall at 50% ellipse overlap. The table retains the original logged ellipse cutoff of 0.2 across runs.

The original RGB ellipse benchmark measures reproduction of the JVH subject labels. The optional shape-quality run excludes near-exact 2:1 labels, withholds affected scenes or masks their regions and uses two training epochs. The full-training checkpoint was also scored on the same filtered test scenes to make the comparison auditable. Those two rows share a test set and differ in training samples and schedule. Within the 5,197-object subset, 1,864 representative subject labels lie within 0.00003 of 2:1. None of the corresponding published aggregate physical aspect ratios do. Use the cross-check CSV and plot for descriptive morphology. The published apparent shape median aspect ratio is 1.458 and the major diameter median is 1,347 km.

The expanded rows use the earlier shared small RGB initialization. The transfer rows use the corresponding first-epoch full RGB checkpoint for both inputs and masked per-channel 2nd to 98th percentile scaling. The pairwise change inside either protocol is the inclusion of measured methane. The two protocols also differ in initialization, preprocessing and schedule. Both are included because the direction and size of the result depend on the protocol. The seven paired test objects give a pilot result and leave generalization to other flybys uncertain. Paired scores apply inside the reviewed regions shown in white on the overlays. A full-paired-frame detector would need more exhaustive scoring coverage.

The extension rows add five independently redrawn training targets and retain PJ31 for validation and PJ33 and PJ34 for test. The rotation rows share that expanded training set, use PJ33 and PJ34 for validation, and use PJ31 as the test flyby. The rotation is a sensitivity check on data already used during the study. Adding five training cases or rotating the held-out flyby changes the ellipse outcome. In both of those checks RGB plus methane has higher box AP50 and lower ellipse AP50 than RGB alone. The transfer ellipse improvement remains an exploratory result.

## Reproduce the transfer rows

Extract the data and results ZIPs to the same folder to access scripts, paired samples and initialization weights. Use a fresh output directory for each run. Run each command with both `--mode rgb` and `--mode rgb-methane`, changing the output directory between modes.

    python scripts/train_phase7_detector.py paired_geometry output_box --mode rgb --epochs 20 --batch-size 8 --threads 2 --augment --paired-stretch --init-checkpoint cross_dataset_initialization/rgb_box_first_epoch.pt
    python scripts/train_phase7_ellipse_detector.py paired_geometry output_ellipse --mode rgb --epochs 20 --batch-size 8 --threads 2 --paired-stretch --init-checkpoint cross_dataset_initialization/rgb_ellipse_first_epoch.pt

To reproduce the extension, point the same commands to the expanded dataset from the separate paired expansion ZIP. For the rotation, substitute the included manifest in a copy of the expansion directory, then run the same commands. Its underlying NPZ files are identical to the expansion.

All paired metrics were reproduced from the saved model weights and frozen test manifests. The cyan overlays show predictions at the operating thresholds, the yellow overlays show the targets, and the white outlines mark the paired scoring regions. The RGB overlay sheet uses the selected 0.4 score cutoff for the ellipse model.
""", encoding="utf-8")


def package():
    output = DEST.parents[3] / "JOVIS_TRAINING_RESULTS_2026-12-05.zip"
    paths = [(file, file.name) for file in sorted(REPORT.iterdir()) if file.is_file()]
    for run in RUNS:
        paths.extend((DEST / run / name, f"runs/{run}/{name}") for name in ("best.pt", "metrics.json"))
    paths.extend((path, path.relative_to(DEST).as_posix()) for path in
                 sorted((DEST / "cross_dataset_initialization").glob("*.pt")))
    paths.append((PAIR_DATA["rotation"] / "manifest.jsonl", "pj31_rotation/manifest.jsonl"))
    for name in ("morphology_summary.json", "morphology_crosscheck.json", "rgb_catalogue_morphology_crosscheck.csv",
                 "rgb_catalogue_shape_distribution.png"):
        paths.append((DEST / name, name))
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
        for path, target in paths:
            archive.write(path, target)
    with zipfile.ZipFile(output) as archive:
        if archive.testzip() is not None or len(archive.infolist()) != len(paths):
            raise ValueError("ZIP verification failed")
    with output.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    output.with_suffix(".zip.sha256").write_text(f"{digest}  {output.name}\n", encoding="ascii")
    print(f"{output} {len(paths)} files {output.stat().st_size} bytes {digest}", flush=True)


def main():
    torch.set_num_threads(2)
    REPORT.mkdir(exist_ok=True)
    reports = {run: json.loads((DEST / run / "metrics.json").read_text(encoding="utf-8")) for run in RUNS}
    verify_and_render_paired(reports)
    paired_annotation_sheet()
    representative_rgb(reports)
    write_summary(reports)
    package()


if __name__ == "__main__":
    main()
