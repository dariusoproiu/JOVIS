"""Create matched RGB and RGB+measured-methane detection splits from audited scenes."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from pyproj import CRS, Transformer
import rasterio
from scipy.spatial import cKDTree

from phase7_geometry import (POLAR_RATIO, RELEASE, ROOT, SOURCES, Catalogue, degrees_per_pixel,
                             draw_labels, json_write, longitude_delta, radiance_quality, rgb_preview, rows, scene_labels, stretch)

DEST = RELEASE / "detection_paired"
SIZE = 128
YY, XX = np.mgrid[:SIZE, :SIZE]


class SubjectCoverage:
    def __init__(self):
        self.by_orbit = defaultdict(list)
        self.trees = {}
        self.root = RELEASE / "detection_rgb"
        with (self.root / "manifest.jsonl").open(encoding="utf-8") as source:
            for line in source:
                scene = json.loads(line)
                self.by_orbit[scene["orbit"]].append((scene["id"], scene["longitude_west"],
                    scene["latitude"], scene["score_mask"], scene["kind"]))
        for orbit, records in self.by_orbit.items():
            centres = np.array([(float(longitude_delta(lon, 0)), lat) for _, lon, lat, _, _ in records])
            wrap = np.array([360, 0])
            self.trees[orbit] = cKDTree(np.concatenate((centres - wrap, centres, centres + wrap)))

    @lru_cache(maxsize=256)
    def mask(self, path):
        with Image.open(self.root / path) as image:
            return np.asarray(image).astype(bool)

    def transfer(self, orbit, lon, lat, background_only):
        support = np.zeros(lon.shape, dtype=bool)
        subject_ids = []
        if orbit not in self.trees:
            return support, subject_ids
        x, y = float(longitude_delta(lon[64, 64], 0)), lat[64, 64]
        dx, dy = longitude_delta(lon, x), lat - y
        positions = self.trees[orbit].query_ball_point([x, y], np.hypot(dx, dy).max() + 10)
        records = self.by_orbit[orbit]
        for index in sorted({i % len(records) for i in positions}):
            subject, center_lon, center_lat, path, kind = records[index]
            if background_only and kind != "consensus_background":
                continue
            sx, sy = degrees_per_pixel(center_lat)
            px = np.rint(192 - longitude_delta(lon, center_lon) / sx).astype(int)
            py = np.rint(192 - (lat - center_lat) / sy).astype(int)
            contained = (px >= 4) & (px < 380) & (py >= 4) & (py < 380)
            if not (contained & ~support).any():
                continue
            support[contained] |= self.mask(path)[py[contained], px[contained]]
            subject_ids.append(subject)
        return support, subject_ids


def pc(latitude):
    return np.rad2deg(np.arctan(POLAR_RATIO**2 * np.tan(np.deg2rad(latitude))))


def pg(latitude):
    return np.rad2deg(np.arctan(np.tan(np.deg2rad(latitude)) / POLAR_RATIO**2))


@lru_cache(maxsize=10)
def projected_geometry(pair):
    path = ROOT / "data/phase4/products" / pair / "observed_rgb_methane.tif"
    with rasterio.open(path) as image:
        crs, transform = CRS.from_user_input(image.crs), image.transform
    proj = Transformer.from_crs(crs.geodetic_crs, crs, always_xy=True, force_over=True)
    inv = Transformer.from_crs(crs, crs.geodetic_crs, always_xy=True, force_over=True)
    return proj, inv, transform


def coordinates(record, cohort):
    if not cohort.startswith("scene_audit"):
        center_lon, center_lat, xscale, yscale = [float(record[key]) for key in
                                                 ("longitude_west", "latitude", "degree_x", "degree_y")]
        lon = center_lon - (XX - 64) * xscale
        lat = center_lat - (YY - 64) * yscale

        def to_pixel(points):
            return np.column_stack((64 - longitude_delta(points[:, 0], center_lon) / xscale,
                                    64 - (points[:, 1] - center_lat) / yscale))
    else:
        proj, inverse, grid = projected_geometry(record["pair"])
        x0, y0 = int(record["x"]), int(record["y"])
        px, py = grid * (XX + x0 + .5, YY + y0 + .5)
        east, lat_pc = inverse.transform(px, py)
        lon, lat = -np.asarray(east), pg(lat_pc)
        center_lon = lon[64, 64]
        center_x = px[64, 64]
        period = proj.transform(360, 0)[0] - proj.transform(0, 0)[0]

        def to_pixel(points):
            west = center_lon + longitude_delta(points[:, 0], center_lon)
            xs, ys = proj.transform(-west, pc(points[:, 1]))
            xs += np.rint((center_x - xs) / period) * period
            cols, rr = (~grid) * (xs, ys)
            return np.column_stack((cols - x0 - .5, rr - y0 - .5))
    return lon, lat, to_pixel


def audit_rows(cohorts=("native_scene_audit", "scene_audit", "scene_audit_shifted", "native_scene_audit_dense",
                         "scene_audit_dense", "extended_scene_audit")):
    for cohort in cohorts:
        base = SOURCES / cohort
        for ledger in sorted((base / "receipts").glob("*.csv")):
            for record in rows(ledger):
                if record["status"] == "verified_scene_pair":
                    yield cohort, base / "windows" / record["file"], record


def contact_sheets(records):
    for split in ("train", "validation", "test"):
        scenes = [r for r in records if r["split"] == split]
        for batch in range(0, len(scenes), 24):
            subset = scenes[batch:batch + 24]
            sheet = Image.new("RGB", (4 * 266, 151 * ((len(subset) + 3) // 4)), "#faf9f5")
            draw = ImageDraw.Draw(sheet)
            for i, record in enumerate(subset):
                with np.load(DEST / record["tensor"]) as data:
                    bands, mask = data["observed"], data["input_valid_mask"]
                rgb = draw_labels(rgb_preview(bands[1:], mask), record["objects"])
                methane = stretch(bands[0], mask)
                false_color = np.stack((methane, methane, methane), axis=-1)
                false_color[~mask] = (52, 59, 70)
                x, y = i % 4 * 266, i // 4 * 151
                sheet.paste(rgb, (x, y))
                sheet.paste(draw_labels(Image.fromarray(false_color), record["objects"]), (x + 130, y))
                draw.text((x + 1, y + 129), f"{record['id']}  PJ{record['orbit']}  {record['kind']}", fill="black")
            (DEST / "review").mkdir(exist_ok=True)
            sheet.save(DEST / "review" / f"{split}_{batch // 24:03}.png")


def main():
    global DEST
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provisional", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--mission-only", action="store_true")
    modes.add_argument("--new-raw-only", action="store_true")
    modes.add_argument("--new-catalogue-only", action="store_true")
    modes.add_argument("--wide-only", action="store_true")
    modes.add_argument("--long-only", action="store_true")
    args = parser.parse_args()
    selected = None
    if args.mission_only:
        DEST = SOURCES / "mission_search/detection_label_review"
        selected = ("mission_search/native_audit_local",)
    if args.new_raw_only:
        DEST = SOURCES / "mission_search/detection_label_review_new"
        selected = ("mission_search/native_audit_new",)
    if args.new_catalogue_only:
        DEST = SOURCES / "mission_search/detection_label_review_new_catalogue"
        selected = ("mission_search/native_audit_new_catalogue",)
    if args.wide_only:
        DEST = ROOT / "data/phase7_followup/detection_wide"
        selected = ("wide_scene_audit",)
    if args.long_only:
        DEST = ROOT / "data/phase7_followup/detection_long"
        selected = ("long_scene_audit",)
    required_sources = selected or ("scene_audit", "scene_audit_shifted", "scene_audit_dense",
                                    "native_scene_audit", "native_scene_audit_dense", "extended_scene_audit")
    if not args.provisional:
        for folder in required_sources:
            if not (SOURCES / folder / "summary.json").is_file():
                raise RuntimeError(f"Awaiting {folder}")
    catalogue = Catalogue()
    subjects = SubjectCoverage()
    (DEST / "windows").mkdir(parents=True, exist_ok=True)
    records = []
    review_path = SOURCES / "background_review/review_decisions.csv"
    reviewed = {(r["source"], r["file"]): r for r in rows(review_path) if r["decision"] == "accepted"} if review_path.is_file() else {}
    rejected = Counter()
    retained_centres = defaultdict(list)
    receipts = audit_rows(selected) if selected else audit_rows()
    for cohort, path, record in receipts:
        if (args.mission_only or args.new_raw_only) and float(record["gap_seconds"]) > 180:
            continue
        lon, lat, to_pixel = coordinates(record, cohort)
        orbit = int(record["orbit"])
        if args.new_raw_only and orbit not in catalogue.orbit_tree:
            rejected["outside_vortex_catalogue"] += 1
            continue
        midpoint = [lon[64, 64], lat[64, 64]]
        radius = float(np.hypot(longitude_delta(lon, midpoint[0]), lat - midpoint[1]).max())
        shapes = [(idx, confident, subjects, to_pixel(points))
                  for idx, confident, subjects, points in catalogue.near(orbit, *midpoint, radius)]
        with np.load(path) as source:
            bands, valid = source["observed"], source["valid_mask"].astype(bool)
        noise, support_fraction = radiance_quality(bands[0], valid)
        if noise > .18 or support_fraction < .65:
            rejected["methane_noise_or_fragmentation"] += 1
            continue
        objects, score, ignored = scene_labels(shapes, valid, 8)
        review = reviewed.get((cohort, path.name)) if not objects else None
        support, linked_subjects = subjects.transfer(orbit, lon, lat, background_only=not objects)
        if review:
            x0, y0, x1, y1 = [int(review[key]) for key in ("x0", "y0", "x1", "y1")]
            inspected = np.zeros_like(score)
            inspected[y0:y1, x0:x1] = True
            score &= inspected
            required = .35
        else:
            score &= support
            required = .7 if objects else .80
        if np.count_nonzero(score) < max(3600, required * valid.sum()):
            rejected["inadequate_subject_coverage"] += 1
            continue
        # The catalogue centre itself must stay in the usable input and scoring support.
        for obj in objects:
            x0, y0, x1, y1 = obj["box_xyxy"]
            if not score[round((y0 + y1) / 2), round((x0 + x1) / 2)]:
                break
        else:
            sets = retained_centres[record["pair"]]
            if any(np.hypot(longitude_delta(midpoint[0], lon0), midpoint[1] - lat0) < .33 * min(r0, radius)
                   and max(r0, radius) < 1.8 * min(r0, radius) for lon0, lat0, r0 in sets):
                rejected["near_duplicate_view"] += 1
                continue
            sets.append((*midpoint, radius))
            scene_id = f"S{len(records) + 1:05d}"
            filename = f"windows/{path.name}"
            np.savez_compressed(DEST / filename, observed=bands, input_valid_mask=valid, score_mask=score)
            kind = "positive" if objects else "reviewed_background" if review else "consensus_background"
            records.append(dict(id=scene_id, orbit=orbit, split=record["split"], source=cohort,
                                pair=record["pair"], kind=kind, tensor=filename, width=SIZE, height=SIZE,
                                extended_gap=cohort in ("extended_scene_audit", "wide_scene_audit", "long_scene_audit"),
                                objects=objects, ignored_catalogue_ids=ignored, source_subjects=linked_subjects,
                                longitude_west=float(longitude_delta(midpoint[0], 0)), latitude=float(midpoint[1]),
                                valid_pixels=int(valid.sum()), scored_pixels=int(score.sum()),
                                methane_noise_ratio=noise, core_fraction=support_fraction,
                                background_review_id=review["id"] if review else None,
                                correction_xy=[int(record["dx"]), int(record["dy"])]))
            continue
        rejected["label_centre_unsupported"] += 1
    staged = DEST / "manifest.partial"
    with staged.open("w", encoding="utf-8") as stream:
        for r in records:
            stream.write(json.dumps(r, separators=(",", ":")) + "\n")
    staged.replace(DEST / "manifest.jsonl")
    contact_sheets(records)
    summary = {}
    for split in ("train", "validation", "test"):
        cohort = [r for r in records if r["split"] == split]
        summary[split] = dict(scenes=len(cohort), scene_types=Counter(r["kind"] for r in cohort),
                              pairs=len({r["pair"] for r in cohort}),
                              orbits=sorted({r["orbit"] for r in cohort}),
                              instances=sum(len(r["objects"]) for r in cohort),
                              extended_gap=sum(r["extended_gap"] for r in cohort),
                              catalogue_ids=len({v["catalogue_id"] for r in cohort for v in r["objects"]}))
    json_write(DEST / "summary.json", dict(splits=summary, rejected=rejected, provisional=args.provisional))
    print(summary, dict(rejected), flush=True)


if __name__ == "__main__":
    main()
