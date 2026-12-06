"""Build the RGB detection corpus directly from the original JVH subject images."""
import argparse
from collections import Counter
import csv
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageDraw
import pyarrow.parquet as pq
from scipy import ndimage

from phase7_geometry import (CATALOG, RELEASE, SOURCES, Catalogue, degrees_per_pixel, draw_labels,
                             json_write, longitude_delta, rows, scene_labels, splits)

BASE = RELEASE / "detection_rgb"
SIZE = 384


def jpeg_or_png(value):
    path = Path(value["path"]).name
    m = re.fullmatch(r"(\d+)\.(png|jpe?g)", path, flags=re.IGNORECASE)
    if m is None:
        raise ValueError(f"No original Zooniverse subject ID in {path}")
    return int(m[1]), m[2].lower(), value["bytes"]


def source_mask(pixels):
    black = np.max(pixels, axis=2) <= 3
    missing = ndimage.binary_opening(black, structure=np.ones((5, 5)))
    clean = ~ndimage.binary_dilation(missing, iterations=4)
    for axis in (0, 1):
        brightness = pixels.astype(np.float32).mean(axis=2)
        differences = np.diff(brightness, axis=axis)
        edges = np.median(differences, axis=1 - axis)
        baseline = np.median(edges)
        scale = max(1.0, 1.4826 * np.median(np.abs(edges - baseline)))
        for outlier in np.where(np.abs(edges - baseline) > max(18, 8 * scale))[0]:
            affected = [slice(None), slice(None)]
            affected[axis] = slice(max(0, outlier - 2), outlier + 4)
            clean[tuple(affected)] = False
    return clean


def crop_shapes(catalogue, orbit, lon, lat):
    sx, sy = degrees_per_pixel(lat)
    candidates = catalogue.near(orbit, lon, lat, np.hypot(sx, sy) * SIZE / 2)
    for index, positive, subjects, outline in candidates:
        x = SIZE / 2 - longitude_delta(outline[:, 0], lon) / sx
        y = SIZE / 2 - (outline[:, 1] - lat) / sy
        yield index, positive, subjects, np.column_stack((x, y))


def render_examples(records):
    for split in ("train", "validation", "test"):
        cohort = [r for r in records if r["split"] == split]
        selection = []
        for name in ("positive", "consensus_background"):
            group = [r for r in cohort if r["kind"] == name]
            if group:
                selection.extend(group[i] for i in np.linspace(0, len(group) - 1, min(12, len(group)), dtype=int))
        if not selection:
            continue
        sheet = Image.new("RGB", (192 * 6, 216 * ((len(selection) + 5) // 6)), "#f3f4f4")
        draw = ImageDraw.Draw(sheet)
        for i, record in enumerate(selection):
            with Image.open(BASE / record["image"]) as source:
                image = source.convert("RGB")
            with Image.open(BASE / record["score_mask"]) as source:
                valid = np.array(source) > 0
            pixels = np.array(image)
            pixels[~valid] = (52, 59, 70)
            sample = draw_labels(Image.fromarray(pixels), record["objects"])
            x, y = 192 * (i % 6), 216 * (i // 6)
            sheet.paste(sample.resize((192, 192)), (x, y))
            draw.text((x + 2, y + 193), f"PJ{record['orbit']} {record['id']}  {len(record['objects'])} labels", fill="black")
        sheet.save(BASE / f"review_{split}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    args = parser.parse_args()
    shards = sorted((SOURCES / "jvh").glob("*.parquet"))
    if len(shards) != 16:
        raise ValueError(f"Expected all official RGB shards, got {len(shards)}")
    expected = "cb34ae792ace8d2c184f62c0f5cd6cf0"
    with (CATALOG / "consensus.csv").open("rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != expected:
            raise ValueError("Consensus checksum does not match the Zenodo release")
    consensus = {int(r["subject_id"]): r for r in rows(CATALOG / "consensus.csv")}
    catalogue = Catalogue()
    for folder in ("images", "masks"):
        (BASE / folder).mkdir(parents=True, exist_ok=True)
    split_for = splits()
    held = set()
    records = []
    counts = Counter()
    extract_subjects = 0
    extract_flyby_agreement = 0
    seen = set()
    output = BASE / "manifest.partial"
    with output.open("w", encoding="utf-8") as manifest:
        for parquet in shards:
            for batch in pq.ParquetFile(parquet).iter_batches(batch_size=128):
                for row in batch.to_pylist():
                    subject, ext, encoded = jpeg_or_png(row["image"])
                    if subject in seen or subject not in consensus:
                        raise ValueError(f"Duplicated or unmatched subject {subject}")
                    seen.add(subject)
                    c = consensus[subject]
                    for hk, zk in (("vortex.consensus", "vortex.consensus"),
                                   ("ffr.consensus", "turbulent.consensus"),
                                   ("cloudbands.consensus", "cloudbands.consensus")):
                        if not np.isclose(row[hk], float(c[zk]), rtol=0, atol=1e-7):
                            raise ValueError(f"Consensus mismatch for {subject} ({hk})")
                    orbit = int(row["perijove"])
                    lat, lon = row["latitude"], -row["longitude"]
                    extracts = catalogue.subject_extracts.get(subject, [])
                    if extracts:
                        extract_subjects += 1
                        if all(orbit == observation[0] for observation in extracts):
                            extract_flyby_agreement += 1
                        else:
                            raise ValueError(f"Catalogue flyby mismatch for subject {subject}")
                    confidence = float(c["vortex.consensus"])
                    blur = float(c["blurry.consensus"])
                    if int(c["extract_count"]) < 5 or blur > .2:
                        counts["insufficient_votes_or_blur"] += 1
                        continue
                    if 0 < confidence < .7 or (confidence >= .7 and not extracts):
                        counts["no_defensible_scene_label"] += 1
                        continue
                    with Image.open(BytesIO(encoded)) as source:
                        if source.size != (SIZE, SIZE):
                            raise ValueError(f"Unexpected image size for subject {subject}: {source.size}")
                        pixels = np.asarray(source.convert("RGB"))
                    valid = source_mask(pixels)
                    if valid.mean() < .9:
                        counts["excessive_image_defects"] += 1
                        continue
                    shapes = list(crop_shapes(catalogue, orbit, lon, lat))
                    objects, supervision, ignored = scene_labels(shapes, valid, 8, associated=subject)
                    if confidence == 0:
                        if objects or any(strong and (points.min(axis=0) >= 1).all()
                                          and (points.max(axis=0) < SIZE - 1).all()
                                          for _, strong, _, points in shapes):
                            counts["background_catalogue_conflict"] += 1
                            continue
                        kind = "consensus_background"
                    elif objects:
                        kind = "positive"
                    else:
                        counts["positive_without_full_screened_outline"] += 1
                        continue
                    if supervision.mean() < .8:
                        counts["insufficient_supervised_area"] += 1
                        continue
                    image_path = f"images/{subject}.{ext}"
                    mask_path = f"masks/{subject}.png"
                    (BASE / image_path).write_bytes(encoded)
                    Image.fromarray(supervision).save(BASE / mask_path)
                    record = dict(id=subject, orbit=orbit, split=split_for[orbit], kind=kind,
                                  image=image_path, score_mask=mask_path, objects=objects, ignored_catalogue_ids=ignored,
                                  latitude=lat, longitude_west=lon, vortex_consensus=confidence,
                                  turbulent_consensus=float(c["turbulent.consensus"]),
                                  cloudbands_consensus=float(c["cloudbands.consensus"]),
                                  blur_consensus=blur, votes=int(c["extract_count"]),
                                  valid_fraction=round(float(supervision.mean()), 5), width=SIZE, height=SIZE)
                    records.append({**record, "objects": [{"polygon": obj["polygon"]} for obj in objects]})
                    manifest.write(json.dumps(record, separators=(",", ":")) + "\n")
                    counts[f"{record['split']}/{kind}"] += 1
            print(parquet.name, len(seen), dict(counts), flush=True)
    if seen != set(consensus):
        raise ValueError("The subject IDs do not cover the full published consensus table")
    output.replace(BASE / "manifest.jsonl")
    render_examples(records)
    json_write(BASE / "summary.json", dict(tallies=counts, source_subjects=len(seen),
                                          catalogue_linked_subjects=extract_subjects,
                                          agreeing_flybys=extract_flyby_agreement, released=len(records),
                                          instances=sum(len(r["objects"]) for r in records)))
    print("Release complete", len(records), flush=True)


if __name__ == "__main__":
    main()
