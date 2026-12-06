"""Build the paired detection pilot with manually reviewed, region-limited supervision."""
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from build_phase7_redrawn_ellipses import outline
from phase7_geometry import RELEASE, SOURCES, poly_mask, rgb_preview, stretch
from train_phase7_detector import scene_records

ROOT = SOURCES / "detector_manual_training"
DATA = ROOT / "paired"
# One rendering per directly inspected physical feature.
# Pixel positions are on the original paired RGB tile, clockwise in image coordinates.
POSITIVES = [
    ("S00009", 76, 26, 25, 16, -16, (46, 3, 106, 52), "Dark oval enclosed by a bright curved rim."),
    ("S00013", 84, 100, 25, 17, 15, (54, 75, 114, 125), "Bright spiral surrounding the local core."),
    ("S00016", 35, 88, 26, 15, -18, (5, 65, 66, 111), "Dark eye with a closed bright oval rim."),
    ("S00028", 34, 67, 24, 34, -14, (5, 29, 65, 105), "Bright oval that curls around an identifiable centre."),
    ("S00053", 88, 59, 18, 16, -15, (64, 37, 112, 82), "Compact spiral with a light core."),
    ("S00065", 86, 29, 15, 11, 30, (65, 10, 106, 49), "Compact dark oval and surrounding curved edge."),
    ("S00075", 57, 102, 19, 21, 6, (32, 75, 82, 127), "Bright elliptical spiral in the lower left."),
    ("S00089", 27, 38, 19, 19, -12, (2, 13, 53, 63), "Round vortex with a dark core beside the bright rim."),
]
BACKGROUNDS = [
    ("S00014", (7, 45, 50, 70), "Broad curving band above the bright edge."),
    ("S00018", (85, 73, 125, 97), "Open uniform band in the lower right."),
    ("S00026", (45, 93, 88, 113), "Part of a bright diagonal band."),
    ("S00027", (37, 87, 89, 106), "Open bright band below the shear region."),
    ("S00051", (62, 100, 113, 121), "Open bands below the curved feature."),
    ("S00070", (76, 103, 106, 124), "Lower right open cloud field."),
    ("S00073", (40, 104, 85, 121), "Open pale lower band below the swirl."),
]
MIN_INTERIOR = .90
MIN_RIM = .75


def main():
    (DATA / "windows").mkdir(parents=True, exist_ok=True)
    (DATA / "review").mkdir(exist_ok=True)
    source = RELEASE / "detection_paired"
    records = {r["id"]: r for r in scene_records(source)}
    annotations = {r[0]: r[1:] for r in POSITIVES}
    backgrounds = {r[0]: r[1:] for r in BACKGROUNDS}
    rows, verification = [], []
    for ident in sorted(annotations.keys() | backgrounds.keys()):
        old = records[ident]
        if old.get("extended_gap"):
            raise ValueError(f"{ident} exceeds the main acquisition gap")
        with np.load(source / old["tensor"]) as bands:
            observed = bands["observed"].copy()
            mask = bands["input_valid_mask"].astype(bool)
            original_scoring = bands["score_mask"].astype(bool)
        if observed.shape != (4, 128, 128) or not np.isfinite(observed[:, mask]).all():
            raise ValueError(f"Ill-formed measured data for {ident}")
        limits = np.array([4000, 30000, 30000, 30000])[:, None]
        if (observed[:, mask] <= 0).any() or (observed[:, mask] >= limits).any():
            raise ValueError(f"Unusable measured pixels for {ident}")
        objects, coverage, rim_coverage = [], None, None
        if ident in annotations:
            cx, cy, rx, ry, angle, rectangle, note = annotations[ident]
            points = outline(cx, cy, rx, ry, angle)
            polygon = poly_mask(points, 128, 128)
            bounds = [*points.min(axis=0), *points.max(axis=0)]
            xy = np.rint(points).astype(int)
            if np.any(xy < 1) or np.any(xy >= 127):
                raise ValueError(f"Clipped polygon for {ident}")
            coverage = float(mask[polygon].mean())
            rim_coverage = float(mask[xy[:, 1], xy[:, 0]].mean())
            if not mask[cy, cx] or coverage < MIN_INTERIOR or rim_coverage < MIN_RIM:
                raise ValueError(f"Insufficient measured ellipse support for {ident}")
            objects.append(dict(catalogue_id=None, box_xyxy=np.round(bounds, 3).tolist(),
                                polygon=np.round(points, 3).tolist(), pixel_coverage=coverage,
                                outline_coverage=rim_coverage, label_origin="manual_rgb",
                                ellipse=dict(center_xy=[cx, cy], semiaxes=[rx, ry], clockwise_degrees=angle)))
        else:
            rectangle, note = backgrounds[ident]
            mask_for_scoring = mask & original_scoring
        x0, y0, x1, y1 = rectangle
        score = np.zeros_like(mask)
        score[y0:y1, x0:x1] = True
        score &= mask if objects else mask_for_scoring
        if int(score.sum()) < 128 or (objects and not score[cy, cx]):
            raise ValueError(f"Insufficient reviewed score pixels for {ident}")
        if objects and (polygon & mask & ~score).any():
            raise ValueError(f"{ident} clips a manually labelled object in its reviewed region")
        observed[:, ~mask] = 0
        file = f"windows/{ident}.npz"
        np.savez_compressed(DATA / file, observed=observed, input_valid_mask=mask, score_mask=score)
        rows.append(dict(id=ident, orbit=old["orbit"], split=old["split"], pair=old["pair"], tensor=file,
                         objects=objects, kind="manual_positive" if objects else "reviewed_background",
                         score_box_xyxy=list(rectangle), extended_gap=False))
        verification.append(dict(id=ident, split=old["split"], orbit=old["orbit"], pair=old["pair"],
                                 scored_pixels=int(score.sum()), ellipse_support=coverage,
                                 outline_support=rim_coverage, visual_evidence=note))
    splits = {key: [r for r in rows if r["split"] == key] for key in ("train", "validation", "test")}
    orbit_groups = {key: {r["orbit"] for r in group} for key, group in splits.items()}
    exposures = {key: {part for r in group for part in r["pair"].split("__")} for key, group in splits.items()}
    for key, group in splits.items():
        if not any(r["objects"] for r in group) or not any(not r["objects"] for r in group):
            raise ValueError(f"{key} lacks positive or negative supervision")
        for other in splits.keys() - {key}:
            if orbit_groups[key] & orbit_groups[other] or exposures[key] & exposures[other]:
                raise ValueError(f"Split overlap between {key} and {other}")
        review(group, key)
    with (DATA / "manifest.jsonl").open("w", encoding="utf-8") as file:
        for record in rows:
            file.write(json.dumps(record, separators=(",", ":")) + "\n")
    with (DATA / "annotation_evidence.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(verification[0]))
        writer.writeheader()
        writer.writerows(verification)
    counts = {key: dict(scenes=len(group), labels=sum(len(r["objects"]) for r in group),
                        background=sum(not r["objects"] for r in group),
                        pairs=len({r["pair"] for r in group}), orbits=sorted(orbit_groups[key]))
              for key, group in splits.items()}
    (DATA/"summary.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    print(json.dumps(counts), flush=True)


def review(records, split):
    sheet = Image.new("RGB", (4 * 266, 151 * ((len(records) + 3) // 4)), "white")
    write = ImageDraw.Draw(sheet)
    for i, record in enumerate(records):
        with np.load(DATA / record["tensor"]) as bands:
            observed = bands["observed"]
            mask = bands["input_valid_mask"]
            score = bands["score_mask"]
        left = rgb_preview(observed[1:], mask)
        v = stretch(observed[0], mask)
        right_pixels = np.repeat(v[:, :, None], 3, axis=2)
        right_pixels[~mask] = (52, 59, 70)
        right = Image.fromarray(right_pixels)
        for panel in (left, right):
            draw = ImageDraw.Draw(panel)
            draw.rectangle(record["score_box_xyxy"], outline="#70d6ff")
            for obj in record["objects"]:
                poly = [tuple(p) for p in obj["polygon"]]
                draw.line(poly + [poly[0]], fill="#ffe42a", width=1)
        x, y = 266 * (i % 4), 151 * (i // 4)
        sheet.paste(left, (x, y))
        sheet.paste(right, (x + 130, y))
        write.text((x, y + 129), f"{record['id']}  PJ{record['orbit']}  {score.sum()} scored px", fill="black")
    sheet.save(DATA / "review" / f"{split}.png")


if __name__ == "__main__":
    main()
