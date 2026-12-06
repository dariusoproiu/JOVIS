"""Prepare traceable JunoCam methane gap data with independent channel masks."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from phase7_geometry import RELEASE, ROOT, SOURCES, json_write, longitude_delta, rows
from train_phase7_detector import scene_records

DEST = SOURCES / "training_ready_2026-12-05"
COHORTS = ("native_scene_audit", "native_scene_audit_dense", "scene_audit", "scene_audit_shifted", "scene_audit_dense")
UPPER = np.array([4000, 30000, 30000, 30000], dtype=np.float32)


def source_receipts():
    path = SOURCES / "mission_search"
    gaps = {}
    for fname in ("footprint_pairs.csv", "footprint_pairs_local.csv", "footprint_pairs_new.csv",
                  "native_audit_local/pair_dispositions.csv", "time_candidates.csv"):
        if (path / fname).is_file():
            for record in rows(path / fname):
                if record.get("methane") and record.get("rgb") and record.get("gap_seconds"):
                    gaps[record["methane"] + "__" + record["rgb"]] = abs(float(record["gap_seconds"]))
    legacy = {row["pair"] for row in rows(ROOT / "phase4b_final_manifest.csv")
              if row["usable_for_phase5"].lower() == "true"}
    result = {}
    for cohort in COHORTS:
        folder = SOURCES / cohort
        for ledger in sorted((folder / "receipts").glob("*.csv")):
            for receipt in rows(ledger):
                if receipt["status"] != "verified_scene_pair" or not receipt["file"]:
                    continue
                pair = receipt["pair"]
                if pair not in gaps and pair not in legacy:
                    continue
                if gaps.get(pair, 0) > 180:
                    continue
                source = folder / "windows" / receipt["file"]
                if source.is_file():
                    result[source.relative_to(SOURCES).as_posix()] = (
                        receipt, cohort, gaps.get(pair))
    return result


def reviewed_sources():
    already = {str(r["id"]): r for r in scene_records(RELEASE / "detection_paired")}
    references = {}
    for dirname in ("paired_atlas", "second_atlas", "model_candidate_atlas"):
        for record in rows(DEST / dirname / "index.csv"):
            references[record["id"]] = record["relative_source"].replace(chr(92), "/")
    for key, row in already.items():
        references[key] = row["source"] + "/" + row["tensor"].replace(chr(92), "/")
    return references


def raw_spike_filter(band, physical, floor):
    # Detect extreme local residuals only where the complete median footprint is measured.
    complete = ndi.binary_erosion(physical, structure=np.ones((5, 5)), border_value=0)
    residual = band - ndi.median_filter(band, 5)
    samples = residual[complete]
    if len(samples) < 256:
        return physical.copy()
    center = np.median(samples)
    scale = max(floor, 1.4826 * np.median(abs(samples - center)))
    spike = complete & (abs(residual - center) > 7 * scale)
    return physical & ~ndi.binary_dilation(spike, iterations=2)


def split_masks(source):
    with np.load(source) as payload:
        raw = payload["observed"].astype(np.float32)
        frozen = payload["valid_mask"].astype(bool)
        aligned = payload["aligned_quadrants"].astype(bool)
        if "source_frames" in payload:
            frame = payload["source_frames"]
            footprint = frame > 0
            provenance = "per_band_framelet"
        else:
            frame = payload["source_methane_framelet"][None]
            footprint = np.ones_like(raw, dtype=bool)
            footprint[0] = frame[0] > 0
            provenance = "methane_framelet_rgb_projected_grid"
    if raw.shape != (4, 128, 128) or not np.isfinite(raw[:, frozen]).all():
        raise ValueError(f"{source.name} violates source shape or finite-value contract")
    physical = footprint & np.isfinite(raw) & (raw > 0) & (raw < UPPER[:, None, None])
    if not physical[:, frozen].all() or (frozen & ~aligned).any():
        raise ValueError(f"{source.name} violates the original joint validity receipt")
    raw = np.where(physical, raw, 0).astype(np.float32)
    usable = np.stack([raw_spike_filter(band, mask, floor)
                       for band, mask, floor in zip(raw, physical, (2., 4., 4., 4.))])
    for i, ids in enumerate(frame):
        stable = ndi.minimum_filter(ids, 9 if i == 0 else 7) == ndi.maximum_filter(ids, 9 if i == 0 else 7)
        usable[i] &= stable
    # Retain exactly the previously screened common pixels, and use separately screened
    # channel values in the locally verified alignment sectors.
    usable &= aligned
    usable |= frozen[None]
    # RGB registration is established on the colour channels independently of methane.
    # Near the verified boundary permit native RGB evidence, never clear a source QC exclusion.
    distance_to_joint = ndi.distance_transform_edt(~frozen)
    rgb_recovery = np.stack([raw_spike_filter(b, m, 4.) for b, m in zip(raw[1:], physical[1:])])
    if len(frame) == 4:
        for index, ids in enumerate(frame[1:]):
            rgb_recovery[index] &= ndi.minimum_filter(ids, 7) == ndi.maximum_filter(ids, 7)
    usable[1:] |= rgb_recovery & (distance_to_joint <= 8)[None]
    context = usable[0]
    rgb = usable[1:].all(axis=0)
    distance = ndi.distance_transform_edt(~context)
    eligible = rgb & ~context & (distance <= 12) & (distance_to_joint <= 12)
    # This layer distinguishes no-source gaps from gaps produced by the quality screen.
    missing = eligible & ~physical[0]
    qc = eligible & physical[0]
    target = frozen.copy()
    return dict(raw_observed=raw, source_valid_mask=physical, band_valid_mask=usable,
                joint_valid_mask=frozen, alignment_mask=aligned, target_valid_mask=target,
                candidate_gap_mask=eligible, source_missing_gap=missing, quality_gap=qc), provenance


def metric_point(receipt, cohort):
    if cohort.startswith("native"):
        return np.array([float(receipt["longitude_west"]), float(receipt["latitude"])]), float(receipt["degree_x"]), float(receipt["degree_y"]), True
    return np.array([int(receipt["x"]), int(receipt["y"])]), 1., 1., False


def prune(available, fixed):
    seen = defaultdict(list)
    selected = []
    # Prefer geographically less redundant windows after all detector-linked windows.
    order = sorted(available, key=lambda source: (source not in fixed, -int(available[source][0]["valid_pixels"]),
                                                  hashlib.sha256(source.encode()).hexdigest()))
    for source in order:
        receipt, cohort, gap_seconds = available[source]
        point, dx, dy, native = metric_point(receipt, cohort)
        duplicate = False
        group = seen[(receipt["pair"], native)]
        for old, sx, sy in group:
            separation = point - old
            if native:
                separation[0] = longitude_delta(point[0], old[0])
            if abs(separation[0]) < 88 * max(dx, sx) and abs(separation[1]) < 88 * max(dy, sy):
                duplicate = True
                break
        if duplicate and source not in fixed:
            continue
        selected.append((source, receipt, cohort, gap_seconds))
        group.append((point, dx, dy))
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "windows").mkdir(exist_ok=True)
    precision = scene_records(DEST / "paired_precision")
    refs = reviewed_sources()
    available = source_receipts()
    fixed = {refs[r["id"]]: r for r in precision}
    if set(fixed) - set(available):
        raise ValueError(f"Unresolved precision windows {sorted(set(fixed) - set(available))}")
    selected = prune(available, fixed)
    rows_out = []
    counts = defaultdict(Counter)
    orbits, exposures = defaultdict(set), defaultdict(set)
    for i, (source, receipt, cohort, gap_seconds) in enumerate(selected):
        assets, method = split_masks(SOURCES / source)
        truth, gap = assets["target_valid_mask"], assets["candidate_gap_mask"]
        if truth.sum() < 4096:
            raise ValueError(f"{source} lost its registered benchmark")
        row = fixed.get(source)
        if row:
            with np.load(DEST / "paired_precision" / row["tensor"]) as previous:
                scope = previous["score_mask"]
                frozen = previous["input_valid_mask"]
                prior = previous["observed"]
            if not np.array_equal(frozen, truth) or not np.array_equal(prior[:, frozen], assets["raw_observed"][:, frozen]):
                raise ValueError(f"Detector-linked crop {row['id']} differs from its measured source")
            assets["score_mask"] = scope
        window = f"windows/G{i+1:05d}.npz"
        np.savez_compressed(args.output / window, **assets)
        split = receipt["split"]
        orbit = int(receipt["orbit"])
        pair = receipt["pair"]
        if row and (split != row["split"] or orbit != row["orbit"] or pair != row["pair"]):
            raise ValueError(f"Linked crop {row['id']} has a split or exposure mismatch")
        if split not in ("train", "validation", "test"):
            raise ValueError(f"Unexpected split {split}")
        orbits[split].add(orbit)
        exposures[split].update(pair.split("__"))
        counts[split].update(windows=1, eligible_gap_windows=int(gap.any()), eligible_pixels=int(gap.sum()),
            actual_missing_pixels=int(assets["source_missing_gap"].sum()), quality_excluded_pixels=int(assets["quality_gap"].sum()),
            target_pixels=int(truth.sum()), detector_windows=int(row is not None))
        info = dict(id=f"G{i+1:05d}", split=split, orbit=orbit, pair=pair, tensor=window,
                    source=source, source_family=cohort, gap_seconds=gap_seconds,
                    masks_provenance=method, detector_id=row["id"] if row else None)
        rows_out.append(info)
        if i % 200 == 0:
            print(i, "of", len(selected), "windows processed", flush=True)
    groups = list(orbits)
    if any((orbits[s] & orbits[t]) or (exposures[s] & exposures[t]) for i,s in enumerate(groups) for t in groups[i+1:]):
        raise ValueError("Flyby or source product overlap between splits")
    (args.output / "manifest.jsonl").write_text("".join(json.dumps(x, separators=(",", ":"), allow_nan=False) + "\n"
        for x in rows_out), encoding="utf-8")
    summary = dict(source_windows=len(available), windows=len(rows_out), detector_linked=len(fixed), split_counts=counts,
                   flybys={split: sorted(orbit) for split, orbit in orbits.items()})
    json_write(args.output / "source_summary.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
