"""Audit the catalogued 2:1 pile-up and offer alternate conservative shape targets."""
from collections import Counter
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from build_phase7_rgb_geometry import DEST
from export_phase7_training_geometry import coco_export, write
from phase7_geometry import CATALOG, poly_mask
from train_phase7_detector import scene_records

ORIGINAL = DEST / "rgb_geometry"
ALTERNATE = DEST / "rgb_shape_quality"
TOLERANCE = 0.00003


def near_two(value):
    return abs(float(value) - 2) <= TOLERANCE


def optional_targets():
    records = scene_records(ORIGINAL)
    (ALTERNATE / "masks").mkdir(parents=True, exist_ok=True)
    by_split = {}
    report = {}
    for split in ("train", "validation", "test"):
        kept = []
        counts = Counter()
        for row in (r for r in records if r["split"] == split):
            untouched = [obj for obj in row["objects"] if not near_two(obj["ellipse"]["aspect_ratio"])]
            excluded = [obj for obj in row["objects"] if near_two(obj["ellipse"]["aspect_ratio"])]
            counts["candidate_2_to_1_ellipses"] += len(excluded)
            image_path = os.path.relpath(ORIGINAL / row["image"], ALTERNATE).replace(os.sep, "/")
            mask_path = os.path.relpath(ORIGINAL / row["score_mask"], ALTERNATE).replace(os.sep, "/")
            if excluded:
                if not untouched:
                    counts["withheld_positive_scenes"] += 1
                    continue
                with Image.open(ORIGINAL / row["score_mask"]) as img:
                    mask = np.array(img, dtype=bool, copy=True)
                for obj in excluded:
                    mask &= ~poly_mask(np.asarray(obj["polygon"]), row["width"], row["height"])
                for obj in untouched:
                    outline = poly_mask(np.asarray(obj["polygon"]), row["width"], row["height"])
                    cx, cy = np.rint(obj["ellipse"]["center_xy"]).astype(int)
                    if not mask[cy, cx] or mask[outline].mean() < .95:
                        counts["withheld_conflicting_scenes"] += 1
                        break
                else:
                    mask_path = f'masks/{row["id"]}.png'
                    Image.fromarray(mask).save(ALTERNATE / mask_path)
                if mask_path.startswith(".."):
                    continue
            kept.append(dict(row, image=image_path, score_mask=mask_path, objects=untouched))
        owners = {obj["catalogue_id"] for row in kept for obj in row["objects"]}
        report[split] = dict(scenes=len(kept), ellipses=sum(len(r["objects"]) for r in kept),
                             backgrounds=sum(not r["objects"] for r in kept),
                             unique_catalogue_ids=len(owners), **counts)
        by_split[split] = kept
        exported = coco_export(ALTERNATE, kept)
        for image in exported["images"]:
            image["file_name"] = "../rgb_geometry/" + image["file_name"]
        (ALTERNATE / f"instances_{split}.json").write_text(
            json.dumps(exported, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    (ALTERNATE / "manifest.jsonl").write_text(
        "".join(json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n"
                for cohort in by_split.values() for r in cohort), encoding="utf-8")
    (ALTERNATE / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def quantiles(values):
    return np.percentile(values, [25, 50, 75]).round(4).tolist()


def morphology(report):
    with (DEST / "rgb_unique_catalogue_geometry.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    catalogue = json.loads((CATALOG / "JVH_vortices.json").read_bytes())
    independent = []
    for row in rows:
        number = int(row["catalogue_id"])
        entry = catalogue[number]
        major, minor = sorted((entry["physical_width"], entry["physical_height"]), reverse=True)
        published_ratio = major / minor
        independent.append(dict(catalogue_id=number, flyby=row["flyby"], colour=row["colour"],
                                planetographic_latitude=entry["lat"],
                                subject_label_aspect_ratio=float(row["aspect_ratio"]),
                                subject_label_near_exact_2_to_1=near_two(row["aspect_ratio"]),
                                published_aspect_ratio=round(published_ratio, 7),
                                published_major_diameter_km=round(major / 1e3, 5),
                                published_minor_diameter_km=round(minor / 1e3, 5)))
    write(DEST / "rgb_catalogue_morphology_crosscheck.csv", independent)
    subject = np.array([r["subject_label_aspect_ratio"] for r in independent])
    aggregate = np.array([r["published_aspect_ratio"] for r in independent])
    near = np.array([r["subject_label_near_exact_2_to_1"] for r in independent])
    diameter = np.array([r["published_major_diameter_km"] for r in independent])
    latitude = np.array([r["planetographic_latitude"] for r in independent])
    summary = dict(catalogue_objects=len(independent), near_two_tolerance=TOLERANCE,
                   subject_label_near_two=int(near.sum()),
                   published_near_two=int((abs(aggregate - 2) <= TOLERANCE).sum()),
                   subject_aspect_ratio_q25_median_q75=quantiles(subject),
                   published_aspect_ratio_q25_median_q75=quantiles(aggregate),
                   published_major_diameter_km_q25_median_q75=quantiles(diameter),
                   published_aspect_ratio_omitting_subject_near_two_q25_median_q75=quantiles(aggregate[~near]),
                   optional_targets=report)
    (DEST / "morphology_crosscheck.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.25), layout="constrained")
    ratio_bins = np.linspace(1., max(subject.max(), aggregate.max()), 66)
    axes[0].hist(subject, bins=ratio_bins, histtype="step", label="Selected RGB target", color="#a44931", linewidth=1.6)
    axes[0].hist(aggregate, bins=ratio_bins, histtype="step", label="Published aggregate", color="#32658c", linewidth=1.6)
    axes[0].axvline(2, color="#866454", ls=":", lw=1, zorder=0)
    axes[0].set(xlabel="Major / minor diameter", ylabel="Vortices per bin", title="Aspect-ratio cross-check")
    axes[0].legend(frameon=False, loc="upper right", fontsize=9)
    axes[1].hist(diameter, bins=np.geomspace(diameter.min(), diameter.max(), 28),
                 color="#32658c", ec="white", lw=.4)
    axes[1].axvline(np.median(diameter), color="#c25837", lw=1.5, ls="--")
    axes[1].set(xscale="log", xlabel="Published major diameter (km)", ylabel="Vortices per bin",
                title="Apparent major diameter")
    axes[1].set_xticks([300, 500, 1000, 2000, 4000, 6000], labels=["300", "500", "1,000", "2,000", "4,000", "6,000"])
    axes[1].tick_params(axis="x", labelsize=8)
    for lower in range(-75, 75, 15):
        group = aggregate[(latitude >= lower) & (latitude < lower + 15)]
        if not len(group):
            continue
        q25, median, q75 = quantiles(group)
        axes[2].errorbar(lower + 7.5, median, yerr=[[median - q25], [q75 - median]], color="#32658c",
                         fmt="o", capsize=3)
        axes[2].text(lower + 7.5, q75 + .025, f"{len(group):,}", fontsize=7, ha="center")
    axes[2].set(xlabel="Planetographic latitude (degrees)", ylabel="Published aspect ratio",
                title="Median and middle 50% by latitude", ylim=(1.03, 2.30))
    figure.suptitle("Apparent vortex shapes in the 5,197-object JOVIS catalogue subset")
    figure.savefig(DEST / "rgb_catalogue_shape_distribution.png", dpi=170)
    plt.close(figure)
    print(summary, flush=True)


if __name__ == "__main__":
    morphology(optional_targets())
