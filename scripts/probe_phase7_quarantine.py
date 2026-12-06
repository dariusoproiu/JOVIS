"""Independently project the original PJ6 raw-saturation quarantine in isolated staging."""
from pathlib import Path
import os
import shutil
import sys

from phase7_geometry import ROOT, SOURCES, rows
import process_phase4_pair as phase4

DEST = SOURCES / "pj6_raw_quarantine_probe"
METHANE = "JNCR_2017139_06M00120_V02"


def screen():
    from collections import Counter
    from mosaic_limb_pilot import export
    from phase7_geometry import json_write
    from screen_phase7_scene_pairs import process

    key = METHANE + "__JNCR_2017139_06C00119_V01"
    phase = DEST / "data/phase4"
    source = phase / "work" / key / "projected"
    rgb = phase / "products" / key / "observed_rgb_methane.tif"
    if not rgb.is_file():
        raise FileNotFoundError(rgb)
    strips = DEST / "framelets"
    actual = sorted(path for path in source.glob("map_methane_*.cub"))
    if not actual:
        raise ValueError(f"No measured methane strips in {source}")
    for path in actual:
        directory = strips / path.stem
        directory.mkdir(parents=True, exist_ok=True)
        candidate = directory / "map.cub"
        if not candidate.is_file():
            os.link(path, candidate)
        (directory / "success").touch()
    target = DEST / "methane_reference.tif"
    if not target.is_file():
        export(strips, target, rgb)
    selections = (("grid_origin", 0), ("grid_shifted", 64),
                  ("grid_rgb", 0), ("grid_rgb_shifted", 64))
    summary = {}
    for kind, offset in selections:
        base = DEST / kind
        for folder in ("receipts", "windows"):
            (base / folder).mkdir(parents=True, exist_ok=True)
        _, summary[kind] = process((key, 6, strips, target, rgb, base, offset, "train", "rgb" in kind))
    json_write(DEST / "summary.json", dict(pair=key, methane_framelets=len(actual), stages=summary,
                                           verified_grid_windows=sum(v["verified_scene_pair"] for v in summary.values())))


def main():
    if "--screen" in sys.argv:
        screen()
        return
    source = next(r for r in rows(ROOT / "phase3b_quarantine.csv") if r["methane_rdr_pid"] == METHANE)
    verified = {r["pid"]: r for r in rows(SOURCES / "outside_catalogue_audit/source_checksums.csv")}
    for role in ("methane", "rgb"):
        pid = source[f"{role}_rdr_pid"]
        row = verified[pid]
        if row["status"] != "verified":
            raise ValueError(f"{pid} failed original checksum")
        label = ROOT / row["label"].replace(chr(92), "/")
        images = ROOT / row["image"].replace(chr(92), "/")
        target = DEST / "data/phase4/labels" / f"{pid}.LBL"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(label, target)
        source[f"{role}_path"] = str(images)
    target = DEST / "scripts"
    target.mkdir(exist_ok=True)
    shutil.copyfile(ROOT / "scripts/measure_phase4_alignment.py", target / "measure_phase4_alignment.py")
    phase4.read_pair = lambda _, __: source.copy()
    phase4.ISIS_RUN = []
    os.environ["ISISDATA"] = str(ROOT / "data/isisdata")
    sys.argv = [__file__, "--project", str(DEST), "--pair", METHANE, "--workers", "4", "--keep-work",
                "--projection-timeout", "85", "--spice-timeout", "90"]
    raise SystemExit(phase4.main())


if __name__ == "__main__":
    main()
