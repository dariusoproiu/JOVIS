"""Render held-out original and refined ellipses and strict-overlap curves."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

from build_phase7_refinement_eval_bank import stored_proposals
from phase7_geometry import rgb_preview
from train_phase7_detector import scene_records
from train_phase7_ellipse_detector import polygons


def visible_image(directory, row):
    if "tensor" in row:
        with np.load(directory / row["tensor"]) as bands:
            return rgb_preview(bands["observed"][1:], bands["input_valid_mask"])
    with Image.open(directory / row["image"]) as image:
        return image.convert("RGB")


def draw_shape(draw, points, scale, hue):
    points = [tuple(x) for x in np.asarray(points) * scale]
    draw.line(points + points[:1], fill=hue, width=2)


def comparison_sheet(base, primary, result, destination, title, cutoff, columns):
    rows = [r for r in scene_records(base) if r["split"] == "test"]
    old, side = stored_proposals(primary)
    new, target_side = stored_proposals(result)
    if side != target_side:
        raise ValueError("Both runs must use the same coordinate system")
    if len(rows) > 40:
        selected = []
        for orbit in sorted({r["orbit"] for r in rows}):
            pos = [r for r in rows if r["orbit"] == orbit and r["objects"]]
            neg = [r for r in rows if r["orbit"] == orbit and not r["objects"]]
            selected.extend(pos[i] for i in np.linspace(0, len(pos)-1, 3, dtype=int))
            selected.append(neg[len(neg)//2])
        rows = selected
    tile = 175
    panel_width = tile * 2 + 9
    panel_height = tile + 20
    height = 43 + panel_height * ((len(rows) + columns - 1) // columns)
    sheet = Image.new("RGB", (panel_width * columns, height), "#19232d")
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 6), title, fill="white")
    draw.text((8, 22), "Each scene shows the original detector on the left and the refiner on the right. Yellow is the reviewed ellipse. Cyan is the prediction.", fill="white")
    for i, row in enumerate(rows):
        ident = str(row["id"])
        image = visible_image(base, row).resize((tile, tile))
        x, y = 2 + i % columns * panel_width, 42 + (i // columns) * panel_height
        for offset, pred, threshold in ((0, old, .2), (tile+4, new, cutoff)):
            card = image.copy()
            ink = ImageDraw.Draw(card)
            if "score_box_xyxy" in row:
                window = (np.asarray(row["score_box_xyxy"]) * (tile / 128)).tolist()
                ink.rectangle(window, outline="#fffcf4")
            for obj in row["objects"]:
                draw_shape(ink, obj["polygon"], tile / row.get("width", 128), "#ffe347")
            for conf, *shape in pred[ident]:
                if conf >= threshold:
                    draw_shape(ink, polygons(shape), tile / side, "#45e6fa")
            sheet.paste(card, (x + offset, y))
        draw.text((x, y + tile + 2), f'{ident}  PJ{row["orbit"]}  {len(row["objects"])} reviewed ellipses', fill="white")
    sheet.save(destination)


def chart(curves, destination):
    fig, axes = plt.subplots(1, len(curves), figsize=(4.5 * len(curves), 3.8), layout="constrained")
    thresholds = (50, 60, 70, 75, 80, 85, 90)
    for axis, (label, performance) in zip(axes, curves):
        for run, parameters in (("original", dict(color="#798e9f", marker="o")),
                                ("refined", dict(color="#0b789a", marker="s"))):
            values = [performance[run][f"ap{n}"] for n in thresholds]
            axis.plot(thresholds, values, label=run.title(), **parameters)
        axis.axvline(75, ls=":", lw=1, color="#86694e")
        axis.set(xlabel="Ellipse overlap threshold (%)", ylabel="Average precision",
                 title=label, xticks=thresholds, ylim=(0, 1))
        axis.grid(axis="y", alpha=.2)
    axes[0].legend(frameon=False)
    fig.savefig(destination, dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    output = args.work / "precision_figures"
    output.mkdir(exist_ok=True)
    paired = []
    for arm in ("rgb", "methane"):
        title = "Paired RGB input" if arm == "rgb" else "Paired RGB + measured methane input"
        comparison_sheet(args.data / "paired_precision", args.work / f"paired_proposals_{arm}/test.npz",
                         args.work / f"paired_refined_{arm}.npz", output / f"paired_{arm}_test_shapes.png",
                         title, .2, 2)
        paired.append((title, json.loads((args.work / f"paired_exact_{arm}.json").read_bytes())))
    cutoff = json.loads((args.work / "global_validation.json").read_bytes())["selected"]["cutoff"]
    comparison_sheet(args.data / "rgb_geometry", args.work / "proposals_rgb/test.npz",
                     args.work / "test_refined.npz", output / "rgb_heldout_fitting.png",
                     "RGB ellipse fitting on four held-out flybys", cutoff, 4)
    for group, label in (("rgb_frozen_exact.json", "Frozen RGB test"),
                         ("rgb_precise_exact.json", "Consensus RGB shapes")):
        paired.insert(0 if group == "rgb_frozen_exact.json" else 1,
                      (label, json.loads((args.work / group).read_bytes())))
    chart(paired, output / "precision_overlaps.png")


if __name__ == "__main__":
    main()
