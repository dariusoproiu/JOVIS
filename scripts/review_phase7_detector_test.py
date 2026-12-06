"""Reproduce the two matched detector pilots and render held-out predictions."""
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import DataLoader

from phase7_geometry import RELEASE, SOURCES, rgb_preview
from train_phase7_detector import Scenes, VortexDetector, evaluate, metrics, scene_records


def main():
    dataset = RELEASE / "detection_paired"
    output = SOURCES / "detector_test_review"
    output.mkdir(exist_ok=True)
    records = [r for r in scene_records(dataset) if r["split"] == "test" and not r["extended_gap"]]
    arms = (("rgb", False), ("rgb_methane", True))
    predictions = {}
    cutoffs = {}
    model = VortexDetector()
    torch.set_num_threads(4)
    for name, methane in arms:
        trained = SOURCES / f"matched_detector_{name}"
        prior = json.loads((trained / "metrics.json").read_text(encoding="utf-8"))
        model.load_state_dict(torch.load(trained / "best.pt", map_location="cpu", weights_only=True))
        loader = DataLoader(Scenes(dataset, records, methane), batch_size=8)
        predictions[name] = evaluate(model, loader, torch.device("cpu"))
        cutoffs[name] = prior["threshold"]
        reproduced = metrics(records, predictions[name], cutoffs[name])
        for key in ("scenes", "labelled_objects", "tp", "fp", "ap50"):
            if not np.isclose(reproduced[key], prior["test"][key]):
                raise ValueError(f"{name} held-out metric differs for {key}")
    summaries = []
    for group in ("all", *sorted({r["orbit"] for r in records})):
        selected = [i for i, r in enumerate(records) if group == "all" or r["orbit"] == group]
        for name, _ in arms:
            stats = metrics([records[i] for i in selected], [predictions[name][i] for i in selected], cutoffs[name])
            summaries.append(dict(flyby=group, arm=name, threshold=cutoffs[name], **stats))
    with (output / "heldout_scores.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    sheets = []
    for start in range(0, len(records), 6):
        group = records[start:start + 6]
        sheet = Image.new("RGB", (850, 150 * len(group)), "#f5f6f7")
        draw = ImageDraw.Draw(sheet)
        for offset, record in enumerate(group):
            i, y = start + offset, offset * 150
            with np.load(dataset / record["tensor"]) as bands:
                base = rgb_preview(bands["observed"][1:], bands["input_valid_mask"])
            for index, (name, _) in enumerate(arms):
                canvas = base.copy()
                marks = ImageDraw.Draw(canvas)
                for obj in record["objects"]:
                    marks.rectangle(obj["box_xyxy"], outline="#ffdb4d", width=1)
                count = 0
                for score, box in predictions[name][i]:
                    if score >= cutoffs[name]:
                        marks.rectangle(box.tolist(), outline="#55f2f2", width=1)
                        count += 1
                x = 138 * index
                sheet.paste(canvas, (x, y))
                draw.text((x, y + 130), name.replace("_", " + ") + f" ({count})", fill="black")
            draw.text((285, y + 7), f'{record["id"]}  PJ{record["orbit"]}  {record["kind"]}', fill="black")
            draw.text((285, y + 28), record["pair"], fill="black")
            draw.text((285, y + 50), "Yellow = transferred catalogue box     Cyan = predicted box", fill="black")
        name = f"heldout_{start + 1:02d}_{start + len(group):02d}.png"
        sheet.save(output / name)
        sheets.append(name)
    (output / "README.md").write_text(
        "# Held-out vortex detection pilot\n\n"
        "The original checkpoints reproduce the reported held-out scores. The 18 scenes "
        "come from two flybys. Yellow catalogue boxes were transferred from JVH and their "
        "absolute placement still requires independent confirmation. Cyan boxes are model "
        "predictions at the respective validation-selected threshold.\n\n"
        "- [Scores overall and by flyby](heldout_scores.csv)\n"
        + "".join(f"- [Held-out scenes {name[8:-4].replace('_', '–')}]({name})\n" for name in sheets),
        encoding="utf-8")
    print(json.dumps(summaries, indent=2), flush=True)


if __name__ == "__main__":
    main()
