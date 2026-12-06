"""Package the frozen, manually annotated detector data and evaluated checkpoints."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import DataLoader

from phase7_geometry import ROOT, SOURCES, rgb_preview
from train_phase7_detector import Scenes, VortexDetector, evaluate, metrics, scene_records

WORK = SOURCES / "detector_manual_training"
DATA = WORK / "paired"
ARMS = (("RGB", "matched_rgb", False), ("RGB + methane", "matched_rgb_methane", True),
        ("RGB (pretrained)", "warm_rgb", False), ("RGB + methane (pretrained)", "warm_rgb_methane", True))


def predictions(ready):
    held_out = [r for r in scene_records(DATA) if r["split"] == "test"]
    torch.set_num_threads(2)
    canvas = Image.new("RGB", (148 * len(ready), 153 * len(held_out)), "white")
    draw = ImageDraw.Draw(canvas)
    table = []
    for side, (name, folder, methane) in enumerate(ready):
        run = WORK / folder
        result = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
        model = VortexDetector()
        model.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=True))
        decoded = evaluate(model, DataLoader(Scenes(DATA, held_out, methane), batch_size=4), torch.device("cpu"))
        threshold = result["threshold"]
        checked = metrics(held_out, decoded, threshold)
        if any(not np.isclose(checked[key], result["test"][key]) for key in ("ap50", "tp", "fp")):
            raise RuntimeError(f"Unreproducible metrics for {name}")
        table.append(dict(arm=name, threshold=threshold, **checked))
        for index, (scene, detections) in enumerate(zip(held_out, decoded)):
            with np.load(DATA / scene["tensor"]) as bands:
                photo = rgb_preview(bands["observed"][1:], bands["input_valid_mask"])
            image_draw = ImageDraw.Draw(photo)
            image_draw.rectangle(scene["score_box_xyxy"], outline="#eeeeee")
            for obj in scene["objects"]:
                ellipse = [tuple(p) for p in obj["polygon"]]
                image_draw.line(ellipse + [ellipse[0]], fill="#ffe42a", width=1)
            for probability, bounds in detections:
                if probability >= threshold:
                    image_draw.rectangle(bounds.tolist(), outline="#50efff")
            x, y = 148 * side, 153 * index
            canvas.paste(photo, (x, y))
            draw.text((x+1, y+129), name, fill="black")
            draw.text((x+1, y+141), f'{scene["id"]}  PJ{scene["orbit"]}', fill="black")
    canvas.save(WORK / "held_out_predictions.png")
    with (WORK / "held_out_results.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch-only", action="store_true")
    args = parser.parse_args()
    ready = ARMS[:2] if args.scratch_only else ARMS
    table = predictions(ready)
    report = [
        "# JOVIS manually annotated paired detector", "",
        "This pilot compares the same detector on identical measured scenes with RGB and with RGB plus methane.",
        "The 15 scenes from 11 source pairs contain eight manually drawn vortices and seven background regions.",
        "The training, validation and test splits contain 5, 1 and 2 vortices respectively.",
        "Flybys and source exposures are disjoint between splits.",
        "Only the reviewed regions are scored. Scored pixels also pass the shared measurement mask.", "",
        "Each ellipse has a measured centre, at least 90% valid area and at least 75% valid perimeter samples.",
        "Those thresholds include explicitly masked gaps. An uncovered pixel stays excluded.",
        "The ellipses are directly drawn on the RGB measurements. The detector predicts centres and bounding boxes derived from those outlines.", "",
        "## Held-out results", "",
        "| Input | AP50 | Matched vortices | False positives |",
        "| --- | ---: | ---: | ---: |",
    ]
    report.extend(f'| {r["arm"]} | {r["ap50"]:.3f} | {r["tp"]}/{r["labelled_objects"]} | {r["fp"]} |' for r in table)
    report.extend(["", "The held-out sample has two vortices and two reviewed background regions from PJ33 and PJ34.",
                   "Results describe this pilot. They do not establish which input generalizes better.",
                   "The same reviewed regions and validation checkpoint procedure apply to both inputs.",
                   "Yellow lines mark manual ellipses, cyan boxes mark predictions, and white rectangles bound reviewed areas.", "",
                   "## Run from the extracted archive", "", "```powershell",
                   "python scripts/train_phase7_detector.py paired new_rgb --mode rgb --epochs 30 --batch-size 9 --threads 2 --augment",
                   "python scripts/train_phase7_detector.py paired new_rgb_methane --mode rgb-methane --epochs 30 --batch-size 9 --threads 2 --augment",
                   "```", ""])
    if not args.scratch_only:
        report.extend(["Both warm-start runs use the supplied common RGB initialization. Its training and validation exclude PJ31, PJ33 and PJ34.", "",
                       "```powershell",
                       "python scripts/train_phase7_detector.py rgb_pretraining new_rgb_pretrain --mode rgb --epochs 6 --batch-size 6 --threads 7 --augment",
                       "python scripts/train_phase7_detector.py paired new_warm_rgb --mode rgb --epochs 30 --batch-size 9 --threads 2 --augment --init-checkpoint runs/rgb_pretrain_run/best.pt",
                       "python scripts/train_phase7_detector.py paired new_warm_rgb_methane --mode rgb-methane --epochs 30 --batch-size 9 --threads 2 --augment --init-checkpoint runs/rgb_pretrain_run/best.pt",
                       "```", ""])
    report.extend(["- [Scene manifests and annotations](paired/manifest.jsonl)",
                   "- [Ellipse support and annotation evidence](paired/annotation_evidence.csv)",
                   "- [The 153 candidate windows considered](paired/candidate_scope.csv)",
                   "- [Held-out prediction sheet](held_out_predictions.png)",
                   "- [Held-out results CSV](held_out_results.csv)", ""])
    (WORK / "START_HERE.md").write_text("\n".join(report), encoding="utf-8")
    archive = ROOT.parent / "JOVIS_MANUAL_PAIRED_DETECTOR_2026-12-05.zip"
    temporary = archive.with_suffix(".partial")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as zipped:
        for path in sorted(DATA.rglob("*")):
            if path.is_file():
                zipped.write(path, path.relative_to(WORK).as_posix())
        for name in ("START_HERE.md", "held_out_predictions.png", "held_out_results.csv"):
            zipped.write(WORK / name, name)
        for folder in [item[1] for item in ready] + ([] if args.scratch_only else ["rgb_pretrain_run"]):
            for name in ("metrics.json", "best.pt"):
                zipped.write(WORK / folder / name, f"runs/{folder}/{name}")
        if not args.scratch_only:
            pretraining = WORK / "rgb_pretraining"
            source_rows = scene_records(pretraining)
            for record in source_rows:
                for key, folder in (("image", "images"), ("score_mask", "masks")):
                    source = (pretraining / record[key]).resolve()
                    relative = f"{folder}/{source.name}"
                    zipped.write(source, f"rgb_pretraining/{relative}")
                    record[key] = relative
            zipped.writestr("rgb_pretraining/manifest.jsonl", "".join(
                json.dumps(row, separators=(",", ":")) + "\n" for row in source_rows))
        zipped.write(ROOT / "scripts/train_phase7_detector.py", "scripts/train_phase7_detector.py")
    with zipfile.ZipFile(temporary) as zipped:
        assert zipped.testzip() is None
        print(len(zipped.namelist()), "verified entries")
    temporary.replace(archive)
    with archive.open("rb") as file:
        sha = hashlib.file_digest(file, "sha256").hexdigest()
    archive.with_suffix(".sha256").write_text(f"{sha}  {archive.name}\n", encoding="ascii")
    print(json.dumps(table, indent=2), flush=True)


if __name__ == "__main__":
    main()
