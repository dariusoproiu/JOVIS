"""Sample a fixed planetary grid and audit native JunoCam RGB and methane scene tiles."""
import argparse
import ast
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import time

import numpy as np
from scipy import ndimage

import audit_phase7_native as native
from phase7_geometry import ROOT, SOURCES, csv_write, json_write, longitude_delta, rows, splits
from screen_phase7_scene_pairs import artifact_mask, full_window_valid, match, quadrant_match

DEST = SOURCES / "native_scene_audit"
SIZE = 128
STEPS = np.array([4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0])
FOCAL_PIXELS = 10.95637 / .0074
RADIUS = 71492.0
POLAR_SQUARED = (66854 / RADIUS) ** 2
YY, XX = np.mgrid[-64:64, -64:64]


def surface(lat, lon):
    radius = RADIUS / np.sqrt(1 - (1 - POLAR_SQUARED) * np.sin(lat) ** 2)
    return np.stack((radius * np.cos(lat) * np.cos(lon), -radius * np.cos(lat) * np.sin(lon),
                     radius * POLAR_SQUARED * np.sin(lat)), axis=-1)


def slopes(lat, scale):
    den = 1 - (1 - POLAR_SQUARED) * np.sin(lat) ** 2
    dy = scale / (RADIUS * POLAR_SQUARED / den**1.5)
    dx = scale / (RADIUS * max(np.cos(lat), .02) / np.sqrt(den))
    return dx, dy


def source_grid(lat, lon, scale, dx=0, dy=0):
    width, height = slopes(lat, scale)
    return surface(lat - (YY + dy) * height, lon - (XX + dx) * width)


def sample(observation, lat, lon, scale, dx=0, dy=0):
    xyz = source_grid(lat, lon, scale, dx, dy)
    centre = xyz[64, 64]
    if abs(lat) + 64 * slopes(lat, scale)[1] >= np.pi / 2:
        return None, None
    detector, bands, offsets, frames = observation
    # Cull poses that see the other side of Jupiter before the per-pixel reprojection.
    norm = centre.copy()
    norm[2] /= POLAR_SQUARED
    norm /= np.linalg.norm(norm)
    frames = [(pos, rot) if np.dot(pos - centre, norm) > .20 * np.linalg.norm(pos - centre)
              else (pos, np.zeros_like(rot)) for pos, rot in frames]
    return native.audit.rectify((detector, bands, offsets, frames), xyz, centre)


def grid_key(observation_rgb, observation_methane, entry, match_row):
    lat, lon = np.deg2rad([entry["lat"], entry["lon"]])
    centre = surface(lat, lon)
    line_g = json.loads(match_row["rgb_samples"])["GREEN"][1]
    line_m = ast.literal_eval(match_row["methane_xy"])[1]
    near_rgb = observation_rgb[3][line_g // (128 * len(observation_rgb[1]))][0]
    near_m = observation_methane[3][line_m // 128][0]
    native_scale = max(np.linalg.norm(centre - pos) for pos in (near_rgb, near_m)) / FOCAL_PIXELS
    step_index = min(len(STEPS) - 1, int(np.searchsorted(STEPS, native_scale)))
    scale = STEPS[step_index]
    # The integer geographic lattice is fixed before looking at any vortex shape.
    lat_step = slopes(0., scale)[1] * SIZE
    lat_index = int(np.rint(lat / lat_step))
    row_lat = lat_index * lat_step
    longitude_bins = max(1, round(2 * np.pi / (slopes(row_lat, scale)[0] * SIZE)))
    lon_index = round((lon % (2 * np.pi)) / (2 * np.pi) * longitude_bins) % longitude_bins
    return (step_index, lat_index, lon_index), (row_lat, lon_index * 2 * np.pi / longitude_bins, scale)


def assess(rgb, methane, lat, lon, scale):
    visible, color_frames = sample(rgb, lat, lon, scale)
    target, methane_frames = sample(methane, lat, lon, scale)
    if visible is None or target is None:
        return "polar_grid_limit", (), (), ()
    colors = np.stack([visible[b] for b in ("RED", "GREEN", "BLUE")])
    a = target["METHANE"]
    valid = np.logical_and.reduce([frames > 0 for frames in (*color_frames.values(), *methane_frames.values())])
    if valid.sum() < 8500:
        return "insufficient_joint_coverage", (), (), ()
    shifts = []
    observed_quadrants = []
    mismatch = False
    for y in (0, 64):
        for x in (0, 64):
            q = np.s_[y:y + 64, x:x + 64]
            if not valid[q].all():
                continue
            d = [match(c[q], colors[1][q], quadrant_match) for c in (colors[0], colors[2])]
            if any(v is None or np.linalg.norm(v) > 2 for v in d):
                continue
            spectral = match(a[q], colors[1][q], quadrant_match)
            if spectral is None:
                continue
            if np.linalg.norm(spectral) > 2:
                mismatch = True
            shifts.append(spectral)
            observed_quadrants.append((x, y))
    if len(shifts) < 2:
        return "insufficient_alignment_evidence", (), (), ()
    # Estimate only from spatially separate quadrants and validate on a third.
    dx = dy = 0
    if mismatch:
        if len(shifts) < 3 or np.max(np.linalg.norm(shifts[1:] - shifts[0], axis=1)) > 2:
            return "spatial_shift_disagrees", (), (), ()
        shift = np.rint(np.median(shifts[:2], axis=0)).astype(int)
        if np.linalg.norm(shifts[2] - shift) > 2:
            return "holdout_shift_disagrees", (), (), ()
        dx, dy = map(int, shift)
        shifted, methane_frames = sample(methane, lat, lon, scale, -dx, -dy)
        a = shifted["METHANE"]
        # The corrected check uses the two sectors withheld from the fit.
        for x, y in observed_quadrants[2:]:
            q = np.s_[y:y + 64, x:x + 64]
            check = match(a[q], colors[1][q], quadrant_match) if (methane_frames["METHANE"][q] > 0).all() else None
            if check is None or np.linalg.norm(check) > 2:
                return "correction_failed_holdout", (), (), ()
    proven = np.zeros((SIZE, SIZE), dtype=bool)
    for x, y in observed_quadrants:
        proven[y:y + 64, x:x + 64] = True
    obs = np.concatenate((a[None], colors))
    frames = np.stack([methane_frames["METHANE"], *[color_frames[b] for b in ("RED", "GREEN", "BLUE")]])
    clean = artifact_mask(obs, frames[0]) & proven
    for source in frames[1:]:
        clean &= (source > 0) & (ndimage.minimum_filter(source, 7) == ndimage.maximum_filter(source, 7))
    if clean.sum() < 4096:
        return "insufficient_clean_overlap", (), (), ()
    return "verified_scene_pair", (obs, clean, frames, proven), (dx, dy), tuple(observed_quadrants)


def process(job):
    pair, values, destination, resample = job
    ledger = destination / "receipts" / f"{pair}.csv"
    if ledger.exists():
        return Counter(r["status"] for r in rows(ledger))
    methane_id, rgb_id = pair.split("__")
    rgb = native.local_observation(rgb_id)
    methane = native.local_observation(methane_id)
    orbit = int(values[0]["orbit"])
    split = splits()[orbit]
    tiles = {}
    if resample:
        for record in values:
            lat, lon, scale = map(float, (record["latitude"], record["longitude_west"], record["scale_km"]))
            lat, lon = np.deg2rad([lat, lon])
            sx, sy = slopes(lat, scale)
            for dx in (-48, -24, 0, 24, 48):
                for dy in (-48, -24, 0, 24, 48):
                    if dx or dy:
                        point = (lat - dy * sy, lon - dx * sx, scale)
                        tiles[tuple(np.rint(np.array(point) * 1e5).astype(int))] = point
    else:
        for value in values:
            key, coordinates = grid_key(rgb, methane, native.CATALOGUE[int(value["catalog_index"])], value)
            tiles[key] = coordinates
    records = []
    for key, (lat, lon, scale) in sorted(tiles.items()):
        status, result, correction, sectors = assess(rgb, methane, lat, lon, scale)
        filename = ""
        if result:
            observed, clean, frames, proven = result
            filename = pair + "_" + "_".join(map(str, key)) + ".npz"
            np.savez_compressed(destination / "windows" / filename, observed=observed, valid_mask=clean,
                                source_frames=frames, aligned_quadrants=proven)
        sx, sy = slopes(lat, scale)
        records.append(dict(pair=pair, orbit=orbit, split=split, latitude=np.rad2deg(lat),
                            longitude_west=float(longitude_delta(np.rad2deg(lon), 0)), scale_km=scale,
                            degree_x=np.rad2deg(sx), degree_y=np.rad2deg(sy),
                            status=status, valid_pixels=int(clean.sum()) if result else 0,
                            dx=correction[0] if correction else 0, dy=correction[1] if correction else 0,
                            quadrants=len(sectors), file=filename))
    csv_write(ledger, records)
    counts = Counter(r["status"] for r in records)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--extended", action="store_true")
    selection.add_argument("--wide", action="store_true")
    selection.add_argument("--long-gap", action="store_true")
    selection.add_argument("--small-targets", action="store_true")
    selection.add_argument("--unresolved", action="store_true")
    selection.add_argument("--resample", action="store_true")
    args = parser.parse_args()
    destination = SOURCES / "extended_scene_audit" if args.extended else DEST
    if args.unresolved:
        destination = SOURCES / "unresolved_scene_audit"
    if args.resample:
        destination = SOURCES / "native_scene_audit_dense"
    input_path = SOURCES / "extended_pairs.csv" if args.extended else native.SOURCES / "camera_centre_samples.csv"
    if args.wide:
        destination = SOURCES / "wide_scene_audit"
        input_path = SOURCES / "wide_pairs.csv"
    if args.long_gap:
        destination = SOURCES / "long_scene_audit"
        input_path = SOURCES / "long_pairs.csv"
    if args.small_targets:
        destination = SOURCES / "small_target_scene_audit"
        input_path = SOURCES / "small_targets_pairs.csv"
    for folder in ("receipts", "windows"):
        (destination / folder).mkdir(parents=True, exist_ok=True)
    grouping = defaultdict(list)
    if args.resample:
        for ledger in sorted((DEST / "receipts").glob("*.csv")):
            for record in rows(ledger):
                if record["status"] == "verified_scene_pair":
                    grouping[record["pair"]].append(record)
    else:
        samples = rows(input_path)
        resolved_pairs = {(r["methane"], r["rgb"]) for r in samples if float(r["min_estimated_diameter_px"]) >= 8}
        for r in samples:
            key = (r["methane"], r["rgb"])
            include = (key not in resolved_pairs if args.unresolved or args.small_targets
                       else float(r["min_estimated_diameter_px"]) >= 8)
            if include:
                grouping["__".join(key)].append(r)
    counts = Counter()
    errors = {}
    began = time.monotonic()
    with ProcessPoolExecutor(args.workers, initializer=native.init) as executor:
        work = {executor.submit(process, (*job, destination, args.resample)): job[0] for job in sorted(grouping.items(), key=lambda job: -len(job[1]))}
        for done, task in enumerate(as_completed(work), 1):
            try:
                counts.update(task.result())
            except (OSError, ValueError, KeyError) as error:
                errors[work[task]] = str(error)
                print(work[task], error, flush=True)
            if done % 30 == 0:
                print(done, dict(counts), round(time.monotonic() - began), flush=True)
    json_write(destination / "summary.json", dict(pairs_attempted=len(grouping), counts=counts, errors=errors,
                                           seconds=round(time.monotonic() - began)))
    print(dict(counts), errors, flush=True)


if __name__ == "__main__":
    main()
