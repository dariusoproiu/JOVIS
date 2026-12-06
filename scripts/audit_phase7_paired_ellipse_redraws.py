"""Audit paired outlines against a second contour-blind fit of the visible cloud boundary."""
import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from build_phase7_ellipse_patches import label_geometry
from build_phase7_redrawn_ellipses import outline as sample_outline
from export_phase7_training_geometry import coco_export
from phase7_geometry import poly_mask, rgb_preview
from train_phase7_detector import scene_records
from train_phase7_ellipse_detector import overlap, polygons


def read_edits(file):
    with file.open(encoding="utf-8-sig", newline="") as stream:
        return {r["id"]: r for r in csv.DictReader(stream)}


def fit(row):
    return np.array([float(row[key]) for key in ("cx", "cy", "major", "minor")] +
                    [np.deg2rad(float(row["angle"])) % np.pi])


def compare(value, truth):
    delta = (value[4] - truth[4] + np.pi/2) % np.pi - np.pi/2
    return dict(iou=round(overlap(polygons(value), polygons(truth)), 5),
                centre_delta_px=round(float(np.linalg.norm(value[:2] - truth[:2])), 4),
                major_delta_px=round(float(abs(value[2] - truth[2])), 4),
                minor_delta_px=round(float(abs(value[3] - truth[3])), 4),
                orientation_delta_deg=round(float(abs(np.rad2deg(delta))), 3))


def supported(geometry, valid):
    outline = polygons(geometry)
    corners = np.rint(sample_outline(*geometry[:4], np.rad2deg(geometry[4]))).astype(int).clip(0, 127)
    cx, cy = np.rint(geometry[:2]).astype(int)
    pixels = poly_mask(outline, 128, 128)
    interior = float(valid[pixels].mean()) if pixels.any() else 0
    boundary = float(valid[corners[:, 1], corners[:, 0]].mean())
    in_frame = (outline >= 1).all() and (outline < 127).all()
    return bool(in_frame and valid[cy, cx] and interior >= .95 and boundary >= .80), interior, boundary


def consensus(old, new):
    centre = (old[:2] + new[:2]) / 2
    axes = np.sqrt(old[2:4] * new[2:4])
    delta = (new[4] - old[4] + np.pi/2) % np.pi - np.pi/2
    return np.array([*centre, *axes, (old[4] + delta / 2) % np.pi])


def label(prior, shape, evidence, coverage, rim):
    cx, cy, a, b, angle = map(float, shape)
    ellipse = dict(center_xy=[round(cx, 4), round(cy, 4)], semiaxes=[round(a, 4), round(b, 4)],
                   clockwise_degrees=round(float(np.rad2deg(angle)), 4), aspect_ratio=round(float(a / b), 5),
                   orientation_sin2=round(float(np.sin(2 * angle)), 6),
                   orientation_cos2=round(float(np.cos(2 * angle)), 6),
                   apparent_area_px2=round(float(np.pi * a * b), 4))
    old = prior["ellipse"]
    for axis, radius in (("major", a), ("minor", b)):
        name = f"nominal_{axis}_semiaxis_km"
        if name in old:
            scale = old[name] / old["semiaxes"][0 if axis == "major" else 1]
            ellipse[name] = round(radius * scale, 2)
    boundary = polygons(shape)
    return dict(prior, ellipse=ellipse, polygon=boundary.round(4).tolist(),
                box_xyxy=np.round([*boundary.min(axis=0), *boundary.max(axis=0)], 4).tolist(),
                pixel_coverage=coverage, outline_coverage=rim,
                label_origin="manual_paired_two_pass_review", review=evidence)


def render(out, previews, name="comparison"):
    for offset in range(0, len(previews), 6):
        group = previews[offset:offset+6]
        sheet = Image.new("RGB", (824, 586), "#1c222b")
        draw = ImageDraw.Draw(sheet)
        draw.text((8, 5), "Yellow = first fit   Magenta = second fit   Cyan = adjudicated ellipse", fill="white")
        for i, (row, pixels, old, new, chosen, audit) in enumerate(group):
            photo = pixels.resize((256, 256), Image.Resampling.NEAREST)
            annotation = ImageDraw.Draw(photo)
            for shape, color in ((old, "#fce749"), (new, "#f74aeb"), (chosen, "#3ceef8")):
                if shape is None:
                    continue
                points = [tuple(x) for x in 2 * polygons(shape)]
                annotation.line(points + points[:1], fill=color, width=2)
            x, y = 8 + i % 3 * 274, 24 + i // 3 * 278
            sheet.paste(photo, (x, y))
            note = f'{row["id"]}  {row["split"]}  two-pass IoU {audit["iou"]:.2f}  {audit.get("decision", "")}'
            draw.text((x, y + 257), note, fill="white")
        sheet.save(out / f"{name}_{offset // 6:02d}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("drawings", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--adjudications", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    records = scene_records(args.data)
    draws = read_edits(args.drawings)
    if set(draws) != {r["id"] for r in records if r["objects"]}:
        raise ValueError("The audit must include every retained positive paired image")
    edits = read_edits(args.adjudications) if args.adjudications else {}
    if args.adjudications and set(edits) != set(draws):
        raise ValueError("Every second-review result needs a disposition")
    findings = []
    previews = []
    final = []
    if edits:
        (args.output / "windows").mkdir(exist_ok=True)
    for r in records:
        if not r["objects"] and edits:
            shutil.copyfile(args.data / r["tensor"], args.output / r["tensor"])
            final.append(r)
        if not r["objects"]:
            continue
        old = label_geometry(r["objects"][0])
        second = fit(draws[r["id"]])
        disp = draws[r["id"]]["visibility"]
        with np.load(args.data / r["tensor"]) as bands:
            observed = bands["observed"]
            valid = bands["input_valid_mask"]
        accepted, area, rim = supported(second, valid)
        evidence = dict(id=r["id"], split=r["split"], visibility=disp, **compare(second, old),
                        second_fit_area_coverage=round(area, 5), second_fit_boundary_coverage=round(rim, 5),
                        second_fit_coverage_pass=accepted, decision="", chosen_area_coverage="",
                        chosen_boundary_coverage="", notes="")
        findings.append(evidence)
        choice = None
        if edits:
            row = edits[r["id"]]
            rule = row["decision"]
            evidence.update(decision=rule, notes=row["notes"])
            choices = {"keep": old, "blend": consensus(old, second), "redraw": second, "withhold": None}
            choice = fit(row) if rule == "adjust" else choices[rule]
            if choice is not None:
                admissible, a, b = supported(choice, valid)
                if not admissible:
                    raise ValueError(f"{r['id']} final geometry crosses the measured coverage gate")
                evidence.update(chosen_area_coverage=round(a, 5), chosen_boundary_coverage=round(b, 5))
                item = label(r["objects"][0], choice, evidence, a, b)
                outline = polygons(choice)
                x0, y0 = np.floor(outline.min(axis=0)).astype(int) - 3
                x1, y1 = np.ceil(outline.max(axis=0)).astype(int) + 4
                x0, y0, x1, y1 = map(int, np.clip([x0, y0, x1, y1], 0, 128))
                mask = np.zeros_like(valid)
                mask[y0:y1, x0:x1] = valid[y0:y1, x0:x1]
                np.savez_compressed(args.output / r["tensor"], observed=observed, input_valid_mask=valid, score_mask=mask)
                source_provenance = r.get("provenance", {})
                refined = dict(r, score_box_xyxy=[x0, y0, x1, y1], objects=[item],
                               source_provenance=source_provenance,
                               provenance=dict(ellipse_area_coverage=round(a, 6), ellipse_rim_coverage=round(b, 6),
                                               review=evidence, nominal_km_per_px=source_provenance.get("nominal_km_per_px")))
                final.append(refined)
        previews.append((r, rgb_preview(observed[1:], valid), old, second, choice, evidence))
    render(args.output, previews)
    with (args.output / "paired_precision_audit.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(findings[0]))
        writer.writeheader()
        writer.writerows(findings)
    if edits:
        (args.output / "manifest.jsonl").write_text(
            "".join(json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n" for r in final), encoding="utf-8")
        for split in ("train", "validation", "test"):
            selected = [r for r in final if r["split"] == split]
            (args.output / f"instances_{split}.json").write_text(
                json.dumps(coco_export(args.output, selected), separators=(",", ":"), allow_nan=False), encoding="utf-8")
        report = {split: [sum(r["split"] == split for r in final),
                         sum(len(r["objects"]) for r in final if r["split"] == split)]
                  for split in ("train", "validation", "test")}
        (args.output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(report, flush=True)
    for item in findings:
        print(item["id"], item["iou"], item["centre_delta_px"], item["second_fit_area_coverage"],
              item["second_fit_coverage_pass"], item["visibility"], flush=True)


if __name__ == "__main__":
    main()
