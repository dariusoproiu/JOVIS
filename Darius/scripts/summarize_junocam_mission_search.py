"""Record the disposition of every archived time candidate at release."""
from collections import Counter
import json
from pathlib import Path
import shutil

from build_junocam_mission_release import OUT, PARENT, SOURCE, STAGES, exposure_pair
from phase7_geometry import RELEASE, csv_write, json_write, rows


def prior_pairs():
    seen = {exposure_pair(row["pair"]) for row in rows(PARENT / "manifest.csv")}
    for root in (RELEASE, PARENT.parent):
        for manifest in root.glob("detection_*/manifest.jsonl"):
            if manifest.parent.name == "detection_rgb":
                continue
            with manifest.open(encoding="utf-8") as file:
                seen.update(exposure_pair(json.loads(line)["pair"]) for line in file)
    return seen


def existing_rows(path):
    return rows(path) if path.is_file() else []


def main():
    audit = OUT / "audit"
    known = prior_pairs()
    released = Counter(record["pair"] for record in rows(OUT / "pair_windows.csv"))
    raw = {}
    for path in SOURCE.glob("images*.csv"):
        raw.update({r["pid"]: r for r in rows(path) if r["status"] == "verified"})
    used = sorted({pid for pair in released for pid in pair.split("__")})
    checksums = [dict(product_id=pid, label_url=raw[pid]["label_url"], pds_label_md5=raw[pid]["label_md5"],
                      pds_image_md5=raw[pid]["image_md5"], image_bytes=raw[pid]["expected_bytes"]) for pid in used]
    csv_write(audit / "source_checksums.csv", checksums)
    labels = set()
    for path in SOURCE.glob("labels*.csv"):
        labels.update(r["pid"] for r in rows(path) if r["status"] == "verified")
    geometry = {}
    geometry_order = {"unavailable_footprint": 0, "no_sampled_footprint_overlap": 1, "overlapping": 2}
    for path in SOURCE.glob("footprint_dispositions*.csv"):
        for record in rows(path):
            key = record["methane"], record["rgb"]
            previous = geometry.get(key)
            if previous is None or geometry_order[record["status"]] > geometry_order[previous]:
                geometry[key] = record["status"]
    native = {}
    for stage in STAGES:
        for record in existing_rows(SOURCE / stage / "pair_dispositions.csv"):
            if record["disposition"] != "raw_source_unavailable" or record["pair"] not in native:
                native[record["pair"]] = record["disposition"]
    output = []
    for record in rows(SOURCE / "time_candidates.csv"):
        key = record["methane"], record["rgb"]
        pair = "__".join(key)
        geometric = geometry.get(key, "not_traced")
        checking = native.get(pair, "not_run")
        if released[pair]:
            status = "released"
        elif exposure_pair(pair) in known:
            status = "already_released"
        elif checking == "usable_measured_windows":
            status = "excluded_after_visual_review"
        elif checking == "no_windows_passed":
            status = checking
        elif geometric == "no_sampled_footprint_overlap":
            status = geometric
        elif checking == "source_or_geometry_error":
            status = checking
        elif geometric == "overlapping":
            status = "pixel_audit_pending"
        elif all(item in raw for item in key):
            status = "pointing_or_footprint_pending"
        else:
            status = "verified_raw_or_pointing_pending"
        output.append(dict(record, subset="close" if float(record["gap_seconds"]) <= 180 else "wider_gap_sensitivity",
                           labels_verified=sum(pid in labels for pid in key),
                           raw_products_verified=sum(pid in raw for pid in key),
                           geometric_screen=geometric, pixel_screen=checking, disposition=status,
                           released_windows=released[pair]))
    csv_write(audit / "archive_pair_dispositions.csv", output)
    summary = dict(total_candidates=len(output), verified_labels_in_cache=len(labels),
                   verified_raw_products_in_screen=len(raw),
                   by_subset={group: Counter(r["disposition"] for r in output if r["subset"] == group)
                              for group in ("close", "wider_gap_sensitivity")},
                   raw_downloads=dict(complete_files=len(list((SOURCE / "images").glob("*.IMG"))),
                                      incomplete_files=len(list((SOURCE / "images").glob("*.partial")))),
                   notes=[
                       "Time candidates cover the 36 indexed PDS volumes and include all same-orbit C/M combinations within 600 seconds.",
                       "The footprint stage samples grounded framelet rays. A zero sampled intersection is a geometric screen result.",
                       "For pairs remaining pending, this audit has no basis to accept or reject the source images.",
                       "Official PDS and NAIF transfers repeatedly stalled or returned HTTP errors. Partial image and kernel transfers were held back.",
                   ])
    json_write(audit / "archive_coverage.json", summary)
    for path in SOURCE.glob("footprint_*_local.csv"):
        shutil.copyfile(path, audit / path.name)
    detection = SOURCE / "detection_label_review"
    for filename in ("summary.json", "absolute_keypoints.csv"):
        shutil.copyfile(detection / filename, audit / f"detection_label_{filename}")
    metrics = SOURCE / "reconstruction_smoke_final/metrics.json"
    if metrics.is_file():
        shutil.copyfile(metrics, audit / "reconstruction_smoke.json")
    print(summary, flush=True)


if __name__ == "__main__":
    main()

