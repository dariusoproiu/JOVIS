"""Validate manually redrawn outlines against the exact paired inputs."""
import csv
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image, ImageDraw

from phase7_geometry import RELEASE, ROOT, SOURCES, poly_mask, rgb_preview
from train_phase7_detector import scene_records

SOURCE = RELEASE / "detection_paired"
OUTPUT = SOURCES / "ellipse_visual_review" / "redraw"
# Centre (x, y), two semiaxes, and clockwise angle on the 128-pixel image.
# Catalogue association is retained only for an apparent matching feature.
ANNOTATIONS = [
    ("S00009", 14023, 76, 26, 25, 16, -16, "Dark oval enclosed by the bright curved rim."),
    ("S00013", 10939, 84, 100, 25, 17, 15, "Bright spiral surrounding the visible core."),
    ("S00006", None, 45, 43, 34, 20, -23, "Large dark oval with a closed bright rim."),
    ("S00037", None, 89, 87, 22, 17, -8, "Ochre oval with a curved outer boundary."),
    ("S00052", None, 56, 90, 18, 17, -15, "Compact bright spiral visible in the RGB image."),
    ("S00053", None, 88, 59, 18, 16, -15, "Compact bright spiral visible in the RGB image."),
    ("S00054", None, 55, 27, 16, 13, -12, "Compact spiral above the broad bright band."),
    ("S00087", None, 69, 81, 31, 22, -9, "Large dark vortex with a surrounding bright rim."),
]


def outline(cx, cy, rx, ry, angle):
    t = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    h = np.deg2rad(angle)
    x = cx + rx * np.cos(t) * np.cos(h) - ry * np.sin(t) * np.sin(h)
    y = cy + rx * np.cos(t) * np.sin(h) + ry * np.sin(t) * np.cos(h)
    return np.column_stack((x, y))


def main():
    scenes = {r["id"]: r for r in scene_records(SOURCE)}
    results = []
    paired_records = []
    (OUTPUT / "paired_examples").mkdir(exist_ok=True)
    review = Image.new("RGB", (4 * 266, 166 * 2), "#f6f7f8")
    draw = ImageDraw.Draw(review)
    for i, (ident, catalogue_id, cx, cy, rx, ry, angle, note) in enumerate(ANNOTATIONS):
        scene = scenes[ident]
        with np.load(SOURCE / scene["tensor"]) as bands:
            observed, common = bands["observed"], bands["input_valid_mask"]
            rgb = observed[1:]
        raw_valid = ((rgb > 0) & (rgb < 30000)).all(axis=0)
        points = outline(cx, cy, rx, ry, angle)
        pixels = poly_mask(points, 128, 128)
        support = float(common[pixels].mean())
        rgb_support = float(raw_valid[pixels].mean())
        in_frame = bool((points >= 1).all() and (points < 127).all())
        accept = in_frame and common[cy, cx] and support >= .95 and rgb_support >= .95
        status = "passes_paired_pixel_support" if accept else "rgb_outline_only"
        results.append(dict(scene_id=ident, orbit=scene["orbit"], split=scene["split"],
                            pair=scene["pair"], catalogue_id=catalogue_id,
                            center_x=cx, center_y=cy, semiaxis_x=rx, semiaxis_y=ry, angle_degrees=angle,
                            rgb_pixel_fraction=round(rgb_support, 5), paired_pixel_fraction=round(support, 5),
                            status=status, visual_note=note,
                            polygon=np.round(points, 3).tolist()))
        if accept:
            tensor = f"paired_examples/{ident}.npz"
            scoring = common & pixels
            np.savez_compressed(OUTPUT / tensor, observed=observed, input_valid_mask=common, score_mask=scoring)
            bbox = [*points.min(axis=0), *points.max(axis=0)]
            obj = dict(catalogue_id=catalogue_id, box_xyxy=np.round(bbox, 3).tolist(),
                       polygon=np.round(points, 3).tolist(), pixel_coverage=round(support, 5))
            paired_records.append(dict(id=ident, orbit=scene["orbit"], split=scene["split"],
                                       pair=scene["pair"], kind="manual_positive", tensor=tensor, objects=[obj]))
            if not scoring[cy, cx] or (scoring & ~common).any():
                raise RuntimeError(f"Incorrect scoring support for {ident}")
        for j, mask in enumerate((raw_valid, common)):
            panel = rgb_preview(rgb, mask)
            marks = ImageDraw.Draw(panel)
            if catalogue_id is not None:
                old = next(obj["polygon"] for obj in scene["objects"] if obj["catalogue_id"] == catalogue_id)
                marks.line([tuple(p) for p in old + [old[0]]], fill="#ffdb4d", width=1)
            new = [tuple(p) for p in points]
            marks.line(new + [new[0]], fill="#50efff", width=1)
            x, y = i % 4 * 266 + j * 130, i // 4 * 166
            review.paste(panel, (x, y))
        x, y = i % 4 * 266, i // 4 * 166
        draw.text((x, y+129), f"{ident} PJ{scene['orbit']}  {support:.1%} paired support", fill="black")
        draw.text((x, y+145), "RGB                       Common measured area", fill="black")
    review.save(OUTPUT / "redrawn_review.png")
    with (OUTPUT / "redrawn_ellipses.json").open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)
    with (OUTPUT / "redrawn_ellipses.csv").open("w", newline="", encoding="utf-8") as file:
        keys = [k for k in results[0] if k != "polygon"]
        writer = csv.DictWriter(file, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    admitted = [r for r in results if r["status"] == "passes_paired_pixel_support"]
    with (OUTPUT / "paired_examples/manifest.jsonl").open("w", encoding="utf-8") as file:
        for record in paired_records:
            file.write(json.dumps(record) + "\n")
    (OUTPUT / "README.md").write_text(
        "# Ellipses drawn on the paired RGB images\n\n"
        f"Redrew {len(results)} visible vortices. {len(admitted)} passed the paired pixel-support check. "
        "The check requires a complete in-frame ellipse, a measured centre, and at least 95% measured "
        "pixels inside the ellipse in each view. These are first-pass manual annotations. "
        "The admitted subset contains positives only. Unreviewed regions and prior uncertain labels "
        "are excluded from this correction set.\n\n"
        "Cyan outlines are the redraws. Yellow outlines are the old catalogue transfers where the apparent "
        "same feature was identified. A blank catalogue ID identifies a vortex drawn as a separate visible "
        "feature without assigning a catalogue identity. The right pane shows the common measured mask.\n\n"
        "- [Before and after image sheet](redrawn_review.png)\n"
        "- [Redrawn ellipse measurements](redrawn_ellipses.csv)\n"
        "- [Pixel coordinates and polygons](redrawn_ellipses.json)\n"
        "- [Paired example manifest](paired_examples/manifest.jsonl)\n", encoding="utf-8")
    archive = ROOT.parent / "JOVIS_PAIRED_ELLIPSE_REDRAWS_2026-12-04.zip"
    temporary = archive.with_suffix(".partial")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as zipped:
        for name in ("README.md", "redrawn_review.png", "redrawn_ellipses.csv", "redrawn_ellipses.json"):
            zipped.write(OUTPUT / name, name)
        for name in ("paired_examples/manifest.jsonl", *(r["tensor"] for r in paired_records)):
            zipped.write(OUTPUT / name, name)
    with zipfile.ZipFile(temporary) as zipped:
        assert zipped.testzip() is None
    temporary.replace(archive)
    print([(r["scene_id"], r["paired_pixel_fraction"], r["status"]) for r in results], flush=True)


if __name__ == "__main__":
    main()
