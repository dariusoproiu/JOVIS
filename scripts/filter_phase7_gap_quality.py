"""Exclude visually quarantined gap windows and their corresponding synthetic holdouts."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil

import numpy as np

from clean_phase7_spectral_artifacts import read_npz
from phase7_geometry import rows, csv_write, json_write
from train_phase7_detector import scene_records


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("decisions",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    gap=args.source/"gap_data"
    reviewed={row["id"]:row for row in rows(args.decisions)}
    manifest=scene_records(gap)
    known={row["id"]:row for row in manifest}
    if not reviewed.keys()<=known.keys():
        raise ValueError("A quarantined gap window is missing from source manifest")
    if any(known[ident].get("detector_id") for ident in reviewed):
        raise ValueError("A quarantined gap window is a supervised matched detector region")
    def skip_excluded(directory,names):
        source=Path(directory)
        if source in (gap/"windows",gap/"estimates"):
            return {name for name in names if Path(name).stem in reviewed}
        return set()
    shutil.copytree(args.source,args.output,ignore=skip_excluded)
    destination=args.output/"gap_data"
    retained=[row for row in manifest if row["id"] not in reviewed]
    with (destination/"manifest.jsonl").open("w",encoding="utf-8") as file:
        for record in retained:
            file.write(json.dumps(record,separators=(",",":"),allow_nan=False)+"\n")
    stats={}
    for split in ("train","validation","test"):
        original=read_npz(gap/f"holdout_{split}.npz")
        kept=~np.isin(original["ids"],list(reviewed))
        np.savez_compressed(destination/f"holdout_{split}.npz",**{k:v[kept] for k,v in original.items()})
        stats[split]=dict(windows=sum(row["split"]==split for row in retained),cases=int(kept.sum()),
                          originally_measured_target_pixels=int(np.unpackbits(original["targets"][kept]).sum()))
    csv_write(destination/"visual_quarantine.csv",list(reviewed.values()))
    status=dict(splits=stats,windows=len(retained),quarantined=len(reviewed),training_started=False)
    json_write(destination/"review_status.json",status)
    print(status,flush=True)


if __name__=="__main__":
    main()

