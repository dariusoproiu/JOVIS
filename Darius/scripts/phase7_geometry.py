"""Catalogue outlines and image-quality helpers for the Phase 7 datasets."""
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "data/phase7_sources"
CATALOG = ROOT / "data/phase5/catalog"
SPLIT_FILE = ROOT / "phase5_split_summary.json"
RELEASE = ROOT / "data/phase7_release"
EQUATORIAL_RADIUS = 71492000.0
POLAR_RATIO = 1 - 0.06487
CROP_SCALE = 7000000 / 384
ANGLES = np.linspace(0, 2 * np.pi, 65)[:-1]


def rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def csv_write(path, records, fields=None):
    if fields is None:
        fields = list(records[0])
    temporary = path.with_suffix(".partial")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    temporary.replace(path)


def json_write(path, payload):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def splits():
    groups = json.loads(SPLIT_FILE.read_text())["split_orbits"]
    split = {orbit: key for key, orbits in groups.items() for orbit in orbits}
    # PJ19 has no assignment in the older paired phase.
    split[19] = "train"
    return split


def longitude_delta(lon, reference):
    return (np.asarray(lon) - reference + 180) % 360 - 180


def degrees_per_pixel(latitude, scale=CROP_SCALE):
    phi = np.deg2rad(latitude)
    horiz = EQUATORIAL_RADIUS / np.sqrt(1 + (POLAR_RATIO * np.tan(phi)) ** 2)
    vert = horiz / (np.cos(phi) * (np.sin(phi) ** 2 + (np.cos(phi) / POLAR_RATIO) ** 2))
    return np.rad2deg(scale / horiz), np.rad2deg(scale / vert)


def outline(entry):
    theta = np.deg2rad(entry["angle"])
    x, y = entry["rx"] * np.cos(ANGLES), entry["ry"] * np.sin(ANGLES)
    horiz, vert = degrees_per_pixel(entry["lat"])
    longitudes = entry["lon"] - horiz * (x * np.cos(theta) + y * np.sin(theta))
    latitudes = entry["lat"] - vert * (-x * np.sin(theta) + y * np.cos(theta))
    return np.column_stack((longitudes, latitudes))


def public_filter(entry):
    return ("subject_ids" in entry and len(entry["extracts"]) > 4
            and 1 - entry["sigma"] ** 2 > 0.7 ** 2)


class Catalogue:
    def __init__(self):
        raw = json.loads((CATALOG / "JVH_vortices.json").read_text(encoding="utf-8"))
        self.by_orbit = defaultdict(list)
        self.subject_extracts = defaultdict(list)
        self.orbit_tree = {}
        for index, entry in enumerate(raw):
            by_subject = defaultdict(list)
            for extract in entry["extracts"]:
                key = extract["subject_id"]
                self.subject_extracts[key].append((extract["perijove"], extract["lon"], extract["lat"]))
                by_subject[key].append(extract)
            coords = outline(entry)
            self.by_orbit[entry["perijove"]].append(
                (index, public_filter(entry), set(by_subject), coords))
        for orbit, entries in self.by_orbit.items():
            centres = np.stack([e[3].mean(axis=0) for e in entries])
            centres[:, 0] = longitude_delta(centres[:, 0], 0)
            extents = np.array([np.linalg.norm(e[3] - e[3].mean(axis=0), axis=1).max() for e in entries])
            wrap = np.array([360, 0])
            self.orbit_tree[orbit] = (cKDTree(np.concatenate((centres - wrap, centres, centres + wrap))),
                                      float(extents.max()), len(entries))

    def near(self, orbit, lon, lat, radius):
        tree, extra, count = self.orbit_tree[orbit]
        candidates = tree.query_ball_point([float(longitude_delta(lon, 0)), lat], radius + extra)
        return [self.by_orbit[orbit][index] for index in sorted({i % count for i in candidates})]


def loc_bounds(points):
    return (*points.min(axis=0), *points.max(axis=0))


def poly_mask(points, width, height):
    image = Image.new("1", (width, height))
    ImageDraw.Draw(image).polygon([tuple(point) for point in points], fill=1)
    return np.array(image, dtype=bool)


def scene_labels(shapes, valid, minimum_diameter, associated=None):
    height, width = valid.shape
    mask = valid.copy()
    boxes = []
    ignored = []
    for index, confident, subjects, points in shapes:
        x0, y0, x1, y1 = loc_bounds(points)
        if x1 < 0 or y1 < 0 or x0 >= width or y0 >= height:
            continue
        first_x, first_y = max(int(np.floor(x0)), 0), max(int(np.floor(y0)), 0)
        end_x, end_y = min(int(np.ceil(x1)) + 1, width), min(int(np.ceil(y1)) + 1, height)
        window = np.s_[first_y:end_y, first_x:end_x]
        raster = poly_mask(points - [first_x, first_y], end_x - first_x, end_y - first_y)
        complete = x0 >= 1 and y0 >= 1 and x1 < width - 1 and y1 < height - 1
        span_ok = min(x1 - x0, y1 - y0) >= minimum_diameter
        support = np.count_nonzero(raster & valid[window]) / max(np.count_nonzero(raster), 1)
        if (confident and complete and span_ok and support >= .95
                and (associated is None or associated in subjects)):
            boxes.append({"catalogue_id": index, "box_xyxy": [round(float(v), 3) for v in (x0, y0, x1, y1)],
                          "polygon": np.round(points, 3).tolist(), "pixel_coverage": round(support, 5)})
        else:
            ignored.append(index)
            mask[window] &= ~raster
    mask &= ~ndimage.binary_dilation(valid & ~mask, iterations=3)
    # Defensible labelled centres remain available when a lower-confidence outline overlaps.
    for obj in boxes:
        x0, y0, x1, y1 = obj["box_xyxy"]
        x, y = round((x0 + x1) / 2), round((y0 + y1) / 2)
        mask[y, x] = valid[y, x]
    return boxes, mask, ignored


def stretch(band, valid):
    if not valid.any():
        return np.zeros(band.shape, dtype=np.uint8)
    lo, hi = np.percentile(band[valid], (1, 99))
    return np.uint8(np.clip((band - lo) / max(hi - lo, 1), 0, 1) * 255)


def rgb_preview(bands, valid):
    image = np.stack([stretch(band, valid) for band in bands], axis=-1)
    image[~valid] = (52, 59, 70)
    return Image.fromarray(image)


def draw_labels(image, objects):
    draw = ImageDraw.Draw(image)
    for obj in objects:
        points = [tuple(point) for point in obj["polygon"]]
        draw.line(points + points[:1], fill="#ffc143", width=2)
    return image


def radiance_quality(methane, usable):
    """Measure high-frequency noise and availability of one contiguous context patch."""
    interior = ndimage.binary_erosion(usable, iterations=2)
    if interior.sum() < 128:
        return float("inf"), 0.0
    low, high = np.percentile(methane[interior], (10, 90))
    residual = (methane - ndimage.gaussian_filter(methane, .9))[interior]
    noise = 1.4826 * np.median(np.abs(residual - np.median(residual)))
    support = ndimage.uniform_filter(usable.astype(np.float32), 32)[16:113:16, 16:113:16].max()
    return float(noise / max(high - low, 1)), float(support)
