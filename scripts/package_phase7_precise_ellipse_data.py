"""Package precise ellipse targets with audited, portable image and mask references."""
import hashlib
import json
from pathlib import Path
import posixpath
import zipfile

from PIL import Image, ImageDraw

from phase7_geometry import ROOT, SOURCES
from train_phase7_detector import scene_records

BASE = SOURCES / "training_ready_2026-12-05"
WORK = BASE / "ellipse_refinement"
OUTPUT = ROOT.parent / "JOVIS_PRECISE_ELLIPSE_DATA_2026-12-05.zip"
PREVIOUS = ROOT.parent / "JOVIS_TRAINING_DATA_2026-12-05.zip"


def concise_shape_atlas():
    tiles = []
    for path in sorted((BASE / "paired_precision").glob("comparison_*.png")):
        with Image.open(path) as field:
            tiles.append(field.convert("RGB"))
    sheet = Image.new("RGB", (max(x.width for x in tiles), sum(x.height for x in tiles) + 35), "#1c222b")
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 10), "Paired ellipse review   26 retained shapes and 3 withheld boundaries", fill="white")
    top = 35
    for tile in tiles:
        sheet.paste(tile, (0, top))
        top += tile.height
    path = WORK / "paired_precision_review.png"
    sheet.save(path)
    return path


def portable_rows(folder, items):
    if folder == "rgb_precise_consensus":
        return [dict(row, image="../rgb_geometry/images/" + Path(row["image"]).name) for row in items]
    return items


def verify(archive, reference, datasets):
    if archive.testzip() is not None:
        raise ValueError("The precision data ZIP failed CRC verification")
    main_assets = set(reference.namelist())
    new_assets = set(archive.namelist())

    def exists(folder, relative):
        member = posixpath.normpath(f"{folder}/{relative}")
        return member in new_assets or member in main_assets

    for folder in datasets:
        entries = [json.loads(line) for line in archive.read(f"{folder}/manifest.jsonl").splitlines()]
        for row in entries:
            if "tensor" in row:
                if not exists(folder, row["tensor"]):
                    raise ValueError(f"{row['id']} is missing its measured tensor")
            elif not all(exists(folder, row[key]) for key in ("image", "score_mask")):
                raise ValueError(f"{row['id']} is missing its image or score mask")
        for split in ("train", "validation", "test"):
            coco = json.loads(archive.read(f"{folder}/instances_{split}.json"))
            selected = [r for r in entries if r["split"] == split]
            if len(coco["images"]) != len(selected) or len(coco["annotations"]) != sum(len(r["objects"]) for r in selected):
                raise ValueError(f"{folder} has a disagreement between COCO and manifest files")
            for image in coco["images"]:
                if not exists(folder, image["file_name"]):
                    raise ValueError("A rendered COCO asset cannot be found")
                if folder != "paired_precision" and not exists(folder, image["score_mask"]):
                    raise ValueError("A COCO score mask cannot be found")


def main():
    atlas = concise_shape_atlas()
    description = """# JOVIS precision ellipse data

Extract the original JOVIS_TRAINING_DATA_2026-12-05.zip and this archive into the same folder. The RGB precision directory shares the original RGB image files and may reuse an original score mask. The paired directory includes all of its measured NPZ data. These are additional datasets. The original frozen benchmark and its masks remain available under their original names.

| Dataset | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| RGB precision ellipse annotations | 4,714 | 892 | 1,034 |
| Paired precision ellipse annotations | 15 | 4 | 7 |
| Paired reviewed background regions | 5 | 2 | 4 |

An RGB consensus ellipse combines at least three distinct agreeing original subject extracts, after excluding near-exact 2:1 controls and checking location, axes, visible coverage and shape agreement. The optional uncertainty fields give observed annotation dispersion, including centre, axes and orientation where meaningful. RGB scenes and catalogue identities are segregated across splits. The filtered 6,640 observations are useful for supervising apparent cloud geometry. Their selection favours well-supported outlines, so use the published aggregate physical measurements for population summaries.

Each paired positive received a second fit with the prior contour hidden, then a visual adjudication. Three uncertain boundaries were withheld from this version. All 26 retained ellipses have at least 95% of their filled area and 80% of sampled boundary points supported by the common measured-pixel mask. Each tensor preserves the methane, red, green and blue order. A common measured mask and separate scored region accompany the inputs. Stretching for display does not fill missing regions.

The paired shapes describe the cloud outlines visible to this review. Their dispositions and both fits are included. In comparison sheets, yellow is the first fit, magenta is the second fit and cyan is the adjudicated fit. The reviewed paired test contains seven positive regions on PJ33 and PJ34.

To start training from the unpacked directories with the original scripts:

    python scripts/train_phase7_ellipse_detector.py rgb_precise_consensus rgb_precision_run --rgb-size 192 --epochs 3 --threads 4 --batch-size 16 --init-checkpoint initialization/best.pt
    python scripts/train_phase7_ellipse_detector.py paired_precision paired_precision_run --mode rgb-methane --paired-stretch --epochs 20 --threads 2 --batch-size 8 --init-checkpoint initialization/best.pt

The COCO-style files expose polygons, image-space ellipses and the score masks. Paired file names point to NPZs and require a compatible paired reader. Catalogue source and image attribution are recorded in the original START_HERE.md and [JVH catalogue](https://zenodo.org/records/11659728).
"""
    (WORK / "PRECISION_DATA.md").write_text(description, encoding="utf-8")
    datasets = ("rgb_precise_consensus", "paired_precision")
    pending = OUTPUT.with_suffix(".partial")
    with zipfile.ZipFile(pending, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as archive:
        for directory in datasets:
            folder = BASE / directory
            records = portable_rows(directory, scene_records(folder))
            manifest = "".join(json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n" for r in records)
            archive.writestr(directory + "/manifest.jsonl", manifest)
            for path in sorted(folder.rglob("*")):
                if path.is_file() and path.name != "manifest.jsonl":
                    archive.write(path, f"{directory}/{path.relative_to(folder).as_posix()}")
        archive.write(WORK / "PRECISION_DATA.md", "PRECISION_DATA.md")
        archive.write(atlas, "review/paired_precision_review.png")
        for path in sorted((WORK / "data_audit").glob("*")):
            archive.write(path, "review/" + path.name)
        for file in ("blind_drawings.csv", "adjudications.csv"):
            path = WORK / "paired_second_review" / file
            archive.write(path, "review/" + file)
    with zipfile.ZipFile(pending) as archive, zipfile.ZipFile(PREVIOUS) as reference:
        verify(archive, reference, datasets)
        members = len(archive.infolist())
    pending.replace(OUTPUT)
    with OUTPUT.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    OUTPUT.with_suffix(".zip.sha256").write_text(f"{digest}  {OUTPUT.name}\n", encoding="ascii")
    print(OUTPUT, members, OUTPUT.stat().st_size, digest, flush=True)


if __name__ == "__main__":
    main()
