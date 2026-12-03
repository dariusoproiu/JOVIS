"""Audit projected paired labels against the original JVH image used by annotators."""
import argparse
from collections import Counter
import json

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.signal import correlate

from build_phase7_paired import coordinates
from phase7_geometry import (Catalogue, RELEASE, SOURCES, csv_write, degrees_per_pixel, longitude_delta,
                             rgb_preview, rows, draw_labels)
from screen_phase7_scene_pairs import match, quadrant_match

DEST = SOURCES / "absolute_labels"


def records(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def detail(band, mask, widths=(1.2, 6)):
    out = []
    for sigma in widths:
        num = ndimage.gaussian_filter(np.where(mask, band, 0), sigma)
        den = ndimage.gaussian_filter(mask.astype(np.float32), sigma)
        out.append(num / np.maximum(den, 1e-5))
    return np.where(mask, out[0] - out[1], 0)


def ncc(first, second, first_mask, second_mask, radius, minimum_support, suppression=4):
    # Positive same-band normalized cross correlation on measured overlapping pixels.
    ma = first_mask.astype(float)
    mb = second_mask.astype(float)
    ya, xa = (dim - 1 for dim in ma.shape)
    region = np.s_[ya-radius:ya+radius+1, xa-radius:xa+radius+1]
    def corr(b, a):
        return correlate(b, a, mode="full", method="fft")[region]
    count = corr(mb, ma)
    a, b = first, second
    sum_a, sum_b = corr(mb, a), corr(b, ma)
    count_safe = np.maximum(1, count)
    ss_a = corr(mb, a*a) - sum_a**2 / count_safe
    ss_b = corr(b*b, ma) - sum_b**2 / count_safe
    cov = corr(b, a) - sum_a * sum_b / count_safe
    valid = (count >= minimum_support) & (ss_a > 1e-6) & (ss_b > 1e-6)
    score = np.where(valid, cov / np.sqrt(np.maximum(1e-6, ss_a * ss_b)), 0)
    y, x = np.unravel_index(score.argmax(), score.shape)
    peak = score[y, x]
    score[max(0, y-suppression):y+suppression+1, max(0, x-suppression):x+suppression+1] = 0
    if peak < .45 or peak - score.max() < .05 or max(abs(x-radius), abs(y-radius)) >= radius:
        return None
    return np.array([x-radius, y-radius]), float(peak)


def estimate(visible, reference, color_valid, subject_valid):
    vis = detail(visible, color_valid)
    ref = detail(reference, subject_valid)
    estimate = ncc(ref, vis, subject_valid, color_valid, 22, 3800)
    if estimate is None:
        return None
    delta, strength = estimate
    controls = []
    for y in (0, 64):
        for x in (0, 64):
            box = np.s_[y:y+64, x:x+64]
            measurement = ncc(ref[box], vis[box], subject_valid[box], color_valid[box], 22, 850)
            if measurement is not None:
                controls.append(measurement[0])
    agreement = sum(np.linalg.norm(d-delta) <= 2.5 for d in controls)
    if agreement < 2:
        return None
    return delta, agreement


def coarse_to_fine(visible, reference, color_valid, subject_valid):
    # A full-scene displacement is a proposal. Each verifying sector is fit independently,
    # and sectors with larger incompatible residuals invalidate the proposal.
    proposals = []
    for widths in ((2., 9.), (3., 14.)):
        vis = detail(visible, color_valid, widths)
        ref = detail(reference, subject_valid, widths)
        global_match = ncc(ref, vis, subject_valid, color_valid, 48, 3600, suppression=9)
        if global_match is None:
            continue
        uv, strength = global_match
        warp = lambda a: ndimage.shift(a, shift=uv[::-1], order=0, prefilter=False, cval=0)
        shifted = warp(ref)
        valid = warp(subject_valid)
        controls = []
        for y in (0, 64):
            for x in (0, 64):
                box = np.s_[y:y+64, x:x+64]
                measurement = ncc(shifted[box], vis[box], valid[box], color_valid[box], 11, 900, suppression=5)
                if measurement is not None:
                    controls.append(measurement[0])
        if len(controls) >= 2 and max(np.linalg.norm(r) for r in controls) <= 3:
            proposals.append((uv + np.median(controls, axis=0), len(controls), strength))
    if not proposals:
        return None
    if len(proposals) > 1 and np.linalg.norm(proposals[0][0] - proposals[1][0]) > 3:
        return None
    shift, support, _ = max(proposals, key=lambda val: (val[1], val[2]))
    return shift, support


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coarse-to-fine", action="store_true")
    args = parser.parse_args()
    DEST.mkdir(exist_ok=True)
    check_method = coarse_to_fine if args.coarse_to_fine else estimate
    paired = RELEASE / "detection_paired"
    original = RELEASE / "detection_rgb"
    origins = {r["id"]: r for r in records(original / "manifest.jsonl")}
    catalogue = Catalogue()
    linked = {idx: subjects for batch in catalogue.by_orbit.values() for idx, _, subjects, _ in batch}
    source_ledgers = {}
    output = []
    for r in records(paired / "manifest.jsonl"):
        if not r["objects"]:
            continue
        group = r["source"]
        key = (group, r["pair"])
        if key not in source_ledgers:
            source_ledgers[key] = {v["file"]: v for v in rows(SOURCES / group / "receipts" / f"{r['pair']}.csv")}
        source = source_ledgers[key][r["tensor"].split("/")[-1]]
        lon, lat, _ = coordinates(source, group)
        with np.load(paired / r["tensor"]) as data:
            observed = data["observed"]
        color = observed[2]
        around = set(r["source_subjects"])
        for obj in r["objects"]:
            around.update(linked[obj["catalogue_id"]])
        efforts = []
        for subject in sorted(around):
            if subject not in origins:
                continue
            candidate = origins[subject]
            sx, sy = degrees_per_pixel(candidate["latitude"])
            p = 192 - longitude_delta(lon, candidate["longitude_west"]) / sx
            q = 192 - (lat - candidate["latitude"]) / sy
            within = (p >= 2) & (p < 382) & (q >= 2) & (q < 382)
            good_color = (color > 0) & (color < 30000)
            if (within & good_color).sum() < 4500:
                continue
            with Image.open(original / candidate["image"]) as image:
                value = np.asarray(image.convert("RGB"), dtype=np.float32)[:, :, 1]
            warped = ndimage.map_coordinates(value, [q, p], order=1, mode="constant", cval=0, prefilter=False)
            result = check_method(color, warped, good_color, within & (warped > 3))
            if result is None:
                continue
            delta, agreement = result
            efforts.append((agreement, int(any(subject in linked[obj["catalogue_id"]] for obj in r["objects"])),
                            subject, *map(float, delta)))
        options = sorted(efforts, reverse=True)
        status = "no_absolute_feature_match"
        evidence = {}
        if options:
            best = options[0]
            vals = [np.array(x[-2:]) for x in options if x[0] >= best[0]-1]
            if np.max(np.linalg.norm(np.stack(vals) - best[-2:], axis=1)) > 2.5:
                status = "absolute_controls_disagree"
            else:
                status = "absolute_geometry_agrees" if np.linalg.norm(best[-2:]) <= 2 else "absolute_shift_detected"
                evidence = dict(controls=best[0], source_subject=best[2], dx=best[3], dy=best[4])
        output.append(dict(scene_id=r["id"], source=group, file=r["tensor"].split("/")[-1],
                           orbit=r["orbit"], split=r["split"], status=status, **evidence))
    name = "absolute_coarse_to_fine.csv" if args.coarse_to_fine else "absolute_label_check.csv"
    csv_write(DEST / name, output,
              fields=("scene_id", "source", "file", "orbit", "split", "status", "controls", "source_subject", "dx", "dy"))
    print(Counter(r["status"] for r in output), flush=True)


if __name__ == "__main__":
    main()
