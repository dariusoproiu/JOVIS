"""Audit grid-selected scenes on the native projected JunoCam RDR products."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from pathlib import Path
import time

import numpy as np
from pyproj import CRS, Transformer
import rasterio
from rasterio.windows import Window
from scipy import ndimage
from scipy.signal import correlate
from scipy.spatial import ConvexHull, QhullError

from assess_local_registration import locate
from audit_restored_reconstruction import layers_at, rebuild
from phase7_geometry import ROOT, SOURCES, csv_write, json_write, rows, splits
from restore_periodic_methane import DEST as RESTORED, STAGE, OUT

DEST = SOURCES / "scene_audit"
SIZE = 128
RESIDUAL_LIMIT = 2


def match(first, second, method=locate):
    ahead, behind = method(first, second), method(second, first)
    if ahead is None or behind is None or np.linalg.norm(ahead[0] + behind[0]) > 1.5:
        return None
    return (ahead[0] - behind[0]) / 2


def quadrant_match(first, second):
    margin = 12
    first = ndimage.gaussian_filter(first, 1.2) - ndimage.gaussian_filter(first, 6)
    search = ndimage.gaussian_filter(second, 1.2) - ndimage.gaussian_filter(second, 6)
    template = first[margin:-margin, margin:-margin].astype(float)
    template -= template.mean()
    conv = lambda a, b: correlate(a, b, mode="valid", method="fft")
    ones = np.ones_like(template)
    variance = conv(search**2, ones) - conv(search, ones)**2 / template.size
    surface = np.abs(conv(search, template)) / np.sqrt(np.maximum(variance * np.sum(template**2), 1e-8))
    y, x = np.unravel_index(surface.argmax(), surface.shape)
    peak = float(surface[y, x])
    rivals = surface.copy()
    rivals[max(0, y - 4):y + 5, max(0, x - 4):x + 5] = 0
    if peak < .45 or peak - rivals.max() < .045 or max(abs(x - margin), abs(y - margin)) >= 11:
        return None
    return np.array([x - margin, y - margin], dtype=float), peak


def full_window_valid(band, maximum):
    return band.shape == (SIZE, SIZE) and np.isfinite(band).all() and band.min() > 0 and band.max() < maximum


def independent_shift(x, y, samples):
    relevant = [(cx, cy, dx, dy) for cx, cy, dx, dy in samples
                if max(abs(cx - x), abs(cy - y)) >= SIZE
                and np.hypot(cx - x, cy - y) <= 460]
    if len(relevant) < 4:
        return None
    array = np.asarray(relevant)
    relevant = array[np.argsort(np.linalg.norm(array[:, :2] - [x, y], axis=1))[:12]]
    xy = relevant[:, :2] - [x, y]
    shifts = relevant[:, 2:]
    center = np.median(shifts, axis=0)
    agree = np.linalg.norm(shifts - center, axis=1) <= 1.75
    if agree.sum() < 4:
        return None
    try:
        if np.max(ConvexHull(xy[agree]).equations[:, -1]) > 1e-6:
            return None
    except QhullError:
        return None
    return np.rint(np.median(shifts[agree], axis=0)).astype(int)


def artifact_mask(observed, frames):
    valid = (frames > 0) & (ndimage.minimum_filter(frames, 9) == ndimage.maximum_filter(frames, 9))
    valid &= ((observed > 0) & (observed < np.array([4000, 30000, 30000, 30000])[:, None, None])).all(axis=0)
    defects = np.zeros_like(valid)
    for channel, floor in zip(observed, (2., 4., 4., 4.)):
        residual = channel - ndimage.median_filter(channel, 5)
        values = residual[valid]
        if len(values) < 512:
            return np.zeros_like(valid)
        bias = np.median(values)
        scale = max(floor, 1.4826 * np.median(np.abs(values - bias)))
        defects |= np.abs(residual - bias) > 7 * scale
        for direction in (0, 1):
            # A broad same-sign edge is a possible scan seam; preserve its measured samples in the audit.
            edges = np.diff(channel, axis=direction)
            boundaries = np.median(edges, axis=1 - direction)
            level = np.median(boundaries)
            dev = max(floor, 1.4826 * np.median(np.abs(boundaries - level)))
            hits = np.where(np.abs(boundaries - level) > 8 * dev)[0]
            for i in hits:
                if direction == 0:
                    defects[i:i + 2, :] = True
                else:
                    defects[:, i:i + 2] = True
    return valid & ~ndimage.binary_dilation(defects, iterations=2)


def corrected_visible(colors, x, y, checks, controls):
    green = colors[1, y:y + SIZE, x:x + SIZE]
    bands = []
    offsets = []
    for index, direct, field in zip((0, 2), checks, controls):
        if direct is not None and np.linalg.norm(direct) <= RESIDUAL_LIMIT:
            shift = (0, 0)
        else:
            shift = independent_shift(x, y, field)
            if shift is None:
                return None
        dx, dy = map(int, shift)
        left, top = x - dx, y - dy
        if min(left, top) < 0:
            return None
        color = colors[index, top:top + SIZE, left:left + SIZE]
        delta = match(color, green) if full_window_valid(color, 30000) else None
        if delta is None or np.linalg.norm(delta) > RESIDUAL_LIMIT:
            return None
        bands.append(color)
        offsets.extend((dx, dy))
    return np.stack((bands[0], green, bands[1])).astype(np.float32), offsets


def process(job):
    pair, orbit, strips_folder, reference, rgb_path, destination, origin, *override = job
    split = override[0] if override else splits()[orbit]
    allow_rgb_correction = len(override) >= 2 and override[1]
    ledger = destination / "receipts" / f"{pair}.csv"
    if ledger.exists():
        return pair, Counter(r["status"] for r in rows(ledger))
    fields = ("pair", "orbit", "split", "x", "y", "dx", "dy", "status", "valid_pixels",
              "aligned_quadrants", "residual_max", "file")
    if allow_rgb_correction:
        fields += ("red_dx", "red_dy", "blue_dx", "blue_dy")
    records = []
    with ExitStack() as stack:
        def opened(path):
            return stack.enter_context(rasterio.open(path))
        methane = opened(reference)
        rgb = opened(rgb_path)
        if not (methane.crs == rgb.crs and methane.shape == rgb.shape and methane.transform.almost_equals(rgb.transform)):
            raise ValueError(f"Mismatched projected grids for {pair}")
        crs = CRS.from_user_input(rgb.crs)
        projection = Transformer.from_crs(crs.geodetic_crs, crs, always_xy=True, force_over=True)
        period = (projection.transform(360, 0)[0] - projection.transform(0, 0)[0]) / rgb.transform.a
        strips = []
        for i, done in enumerate(sorted(strips_folder.glob("*/success")), 1):
            source = opened(done.parent / "map.cub")
            col, row = (~rgb.transform) * (source.transform.c, source.transform.f)
            if source.crs != rgb.crs or not np.allclose(source.res, rgb.res):
                raise ValueError(f"Framelet projection mismatch for {pair}")
            strips.append((i, source, round(col), round(row), period))
        if not strips:
            raise ValueError(f"Missing framelet provenance for {pair}")
        target = methane.read(1)
        colors = rgb.read([2, 3, 4])
        picks = []
        controls = []
        visible_controls = [[], []]
        if origin is None:
            regions = set()
            seeds = override[2] if len(override) >= 3 else (SOURCES / "scene_audit", SOURCES / "scene_audit_shifted")
            for prior in seeds:
                candidate = prior / "receipts" / f"{pair}.csv"
                if not candidate.is_file():
                    continue
                for r in rows(candidate):
                    if r["status"] != "verified_scene_pair":
                        continue
                    cx, cy = int(r["x"]), int(r["y"])
                    for i in range(-96, 97, 32):
                        for j in range(-96, 97, 32):
                            if 0 <= cx + i <= rgb.width - SIZE and 0 <= cy + j <= rgb.height - SIZE:
                                if (cx + i) % SIZE != (cy + j) % SIZE or (cx + i) % SIZE not in (0, 64):
                                    regions.add((cy + j, cx + i))
            grid = sorted(regions)
        else:
            grid = [(y, x) for y in range(origin, rgb.height - SIZE + 1, SIZE)
                    for x in range(origin, rgb.width - SIZE + 1, SIZE)]
        for y, x in grid:
            bands = colors[:, y:y + SIZE, x:x + SIZE]
            a = target[y:y + SIZE, x:x + SIZE]
            if not all(full_window_valid(b, 30000) for b in bands) or not full_window_valid(a, 4000):
                continue
            rec = dict(pair=pair, orbit=orbit, split=split, x=x, y=y, dx=0, dy=0,
                       status="rgb_alignment_unverified", valid_pixels=0, aligned_quadrants=0,
                       residual_max="", file="")
            records.append(rec)
            checks = [match(b, bands[1]) for b in (bands[0], bands[2])]
            if allow_rgb_correction:
                for field, measured in zip(visible_controls, checks):
                    if measured is not None:
                        field.append((x, y, *measured))
            elif any(d is None or np.linalg.norm(d) > RESIDUAL_LIMIT for d in checks):
                continue
            shift = match(a, bands[1])
            rec["status"] = "methane_alignment_unverified"
            if shift is not None:
                controls.append((x, y, *shift))
            picks.append((rec, shift, checks))
        for rec, delta, checks in picks:
            x, y = rec["x"], rec["y"]
            if allow_rgb_correction:
                corrected = corrected_visible(colors, x, y, checks, visible_controls)
                if corrected is None:
                    rec["status"] = "rgb_alignment_unverified"
                    continue
                bands, offsets = corrected
                rec.update(zip(("red_dx", "red_dy", "blue_dx", "blue_dy"), offsets))
            else:
                bands = colors[:, y:y + SIZE, x:x + SIZE].astype(np.float32)
            if delta is not None and np.linalg.norm(delta) <= RESIDUAL_LIMIT:
                dx = dy = 0
            else:
                predicted = independent_shift(x, y, controls)
                if predicted is None:
                    continue
                dx, dy = map(int, predicted)
            mx, my = x - dx, y - dy
            if min(mx, my) < 0 or mx + SIZE > rgb.width or my + SIZE > rgb.height:
                continue
            a = target[my:my + SIZE, mx:mx + SIZE].astype(np.float32)
            shift = match(a, bands[1]) if full_window_valid(a, 4000) else None
            if shift is None or np.linalg.norm(shift) > RESIDUAL_LIMIT:
                continue
            rec.update(dx=dx, dy=dy, status="spatial_alignment_unverified")
            approved = np.zeros((SIZE, SIZE), dtype=bool)
            residuals = []
            contradiction = False
            for top in (0, 64):
                for left in (0, 64):
                    q = np.s_[top:top + 64, left:left + 64]
                    measured = match(a[q], bands[1][q], quadrant_match)
                    if measured is None:
                        continue
                    residual = float(np.linalg.norm(measured))
                    if allow_rgb_correction:
                        color = [match(b[q], bands[1][q], quadrant_match) for b in (bands[0], bands[2])]
                        measured_color = [float(np.linalg.norm(value)) for value in color if value is not None]
                        if any(value > RESIDUAL_LIMIT for value in measured_color):
                            contradiction = True
                            break
                        if len(measured_color) != 2:
                            continue
                        residual = max(residual, *measured_color)
                    if residual > RESIDUAL_LIMIT:
                        contradiction = True
                        break
                    residuals.append(residual)
                    approved[q] = True
                if contradiction:
                    break
            rec["aligned_quadrants"] = len(residuals)
            if contradiction or len(residuals) < 2:
                continue
            rec["residual_max"] = max(residuals)
            remade, frames = rebuild(layers_at(strips, mx, my))
            if not np.array_equal(a, remade):
                rec["status"] = "framelet_provenance_mismatch"
                continue
            observed = np.concatenate((a[None], bands))
            valid = artifact_mask(observed, frames) & approved
            rec["valid_pixels"] = int(valid.sum())
            if valid.sum() < 4096:
                rec["status"] = "insufficient_artifact_free_overlap"
                continue
            filename = f"{pair}_{x}_{y}.npz"
            np.savez_compressed(destination / "windows" / filename, observed=observed, valid_mask=valid,
                                source_methane_framelet=frames, aligned_quadrants=approved)
            rec.update(status="verified_scene_pair", file=filename)
    csv_write(ledger, records, fields)
    histogram = Counter(row["status"] for row in records)
    print(pair, dict(histogram), flush=True)
    return pair, histogram


def jobs():
    products = ROOT / "data/phase4/products"
    split = splits()
    for row in rows(ROOT / "phase4b_final_manifest.csv"):
        pair = row["pair"]
        orbit = int(row["orbit"])
        if orbit not in split:
            continue
        rgb = products / pair / "observed_rgb_methane.tif"
        options = [(STAGE / "framelets" / pair, STAGE / "products" / pair / "methane_label_geometry.tif"),
                   (OUT / "geometry_products" / pair, OUT / "geometry_products" / pair / "labelled_methane.tif")]
        if "27M00022" in pair:
            options.append((OUT / "geometry_pilot", OUT / "geometry_pilot/labelled_methane.tif"))
        for strips, alternate in options:
            ref = RESTORED / f"{pair}.tif"
            if not ref.is_file():
                ref = alternate
            if rgb.is_file() and ref.is_file() and any(strips.glob("*/success")):
                yield pair, orbit, strips, ref, rgb
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    layouts = parser.add_mutually_exclusive_group()
    layouts.add_argument("--shifted", action="store_true")
    layouts.add_argument("--dense", action="store_true")
    args = parser.parse_args()
    destination = SOURCES / "scene_audit_shifted" if args.shifted else DEST
    origin = 64 if args.shifted else 0
    if args.dense:
        destination = SOURCES / "scene_audit_dense"
        origin = None
    for directory in ("receipts", "windows"):
        (destination / directory).mkdir(exist_ok=True, parents=True)
    candidates = list(jobs())
    began = time.monotonic()
    summed = Counter()
    failures = {}
    print(f"Scanning {len(candidates)} ready source-provenance pairs", flush=True)
    with ProcessPoolExecutor(args.workers) as executor:
        pending = {executor.submit(process, (*job, destination, origin)): job[0] for job in candidates}
        for task in as_completed(pending):
            try:
                _, counts = task.result()
                summed.update(counts)
            except (OSError, ValueError, rasterio.errors.RasterioError) as error:
                failures[pending[task]] = str(error)
                print(pending[task], error, flush=True)
    json_write(destination / "summary.json", dict(source_pairs=len(candidates), counts=summed,
                                           failed_sources=failures, seconds=round(time.monotonic() - began)))
    print(dict(summed), failures, flush=True)


if __name__ == "__main__":
    main()
