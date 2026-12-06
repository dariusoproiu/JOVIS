"""Crossmatch close alternate RDR exposures already present in the PDS source cache."""
import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone

from phase7_geometry import ROOT, SOURCES, csv_write, json_write, rows

BASE = ROOT / "data/phase5/annotation_first/native_collection"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--wide", action="store_true")
    modes.add_argument("--long", action="store_true")
    modes.add_argument("--small-targets", action="store_true")
    args = parser.parse_args()
    lower, upper, name = (300, 600, "wide") if args.wide else (180, 300, "extended")
    if args.long:
        lower, upper, name = 600, None, "long"
    if args.small_targets:
        lower, upper, name = 180, None, "small_targets"
    downloaded = {r["pid"]: r for r in rows(BASE / "downloaded.csv")}
    archive = {}
    seen_orbits = set()
    for path in sorted((ROOT / "data/phase3b/indexes").glob("*_INDEX.TAB")):
        with path.open(newline="") as stream:
            for r in csv.reader(stream):
                pid = r[3].strip()
                if pid in downloaded:
                    archive[pid] = datetime.fromisoformat(r[4].strip()).replace(tzinfo=timezone.utc)
                if pid.startswith("JNCR_") and len(pid.split("_")) == 4:
                    code = pid.split("_")[2]
                    if code[:2].isdigit():
                        seen_orbits.add(int(code[:2]))
    catalogue = defaultdict(lambda: {"rgb": {}, "methane": {}})
    for r in rows(BASE / "camera_centre_samples.csv"):
        key = (r["orbit"], r["catalog_index"])
        diameter = float(r["min_estimated_diameter_px"])
        for modality, samples in (("rgb", "rgb_samples"), ("methane", "methane_xy")):
            prior = catalogue[key][modality].get(r[modality], (0., ""))
            if diameter > prior[0]:
                catalogue[key][modality][r[modality]] = (diameter, r[samples])
    candidates = []
    matches = set()
    near_matched = set()
    for (orbit, index), views in catalogue.items():
        for methane, (ir_res, ir_coords) in views["methane"].items():
            for rgb, (rgb_res, rgb_coords) in views["rgb"].items():
                gap = abs((archive[methane] - archive[rgb]).total_seconds())
                if gap <= lower or (upper is not None and gap > upper):
                    continue
                near_matched.add((methane, rgb))
                diameter = min(rgb_res, ir_res)
                if diameter >= 8:
                    matches.add((methane, rgb))
                elif not args.small_targets:
                    continue
                candidates.append(dict(methane=methane, rgb=rgb, catalog_index=index, orbit=orbit,
                                       min_estimated_diameter_px=diameter, methane_xy=ir_coords,
                                       rgb_samples=rgb_coords, gap_seconds=gap))
    if args.small_targets:
        candidates = [r for r in candidates if (r["methane"], r["rgb"]) not in matches]
    target = SOURCES / f"{name}_pairs.csv"
    csv_write(target, candidates, fields=("methane", "rgb", "catalog_index", "orbit",
                                           "min_estimated_diameter_px", "methane_xy", "rgb_samples", "gap_seconds"))
    summary = dict(pds_indexed_orbits=sorted(seen_orbits),
                   cached_exposures=len(downloaded), exact_index_matches=len(archive),
                   gap_seconds=[lower, upper], cached_pairs_with_joint_sample=len(near_matched), resolved_pairs=len(matches),
                   written_associations=len(candidates),
                   method="Compose only independently sampled RGB and measured methane footprints; screen this longer-gap cohort separately.")
    json_write(SOURCES / f"{name}_pairs_summary.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
