"""Freeze the audited RGB-only methane reconstruction dataset for the final data handoff."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import shutil

import numpy as np

from phase7_geometry import rows, csv_write, json_write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/"windows").mkdir()
    values = np.zeros(4)
    squares = np.zeros(4)
    n = 0
    kept, rejected = [], []
    counts = Counter()
    orbits, pairs, exposures = defaultdict(set),defaultdict(set),defaultdict(set)
    assets = set()
    for row in rows(args.source/"manifest.csv"):
        key=row["patch_path"]
        if key in assets:
            raise ValueError(f"{key} repeated in the source reconstruction cohort")
        assets.add(key)
        with np.load(args.source/key) as item:
            valid=item["valid_mask"].astype(bool)
            observed=item["observed"]
            roi=item["vortex_mask"].astype(bool)
        if observed.shape!=(4,128,128) or valid.shape!=roi.shape or valid.shape!=(128,128):
            raise ValueError(f"{key} has incompatible axes")
        band=observed[:,valid].astype(np.float64)
        if (roi&~valid).any() or not np.isfinite(band).all() or (band<=0).any() or (
            band>=np.array([4000,30000,30000,30000])[:,None]).any():
            raise ValueError(f"{key} violates verified measured targets")
        if valid.sum()<4096:
            if row["split"]!="train":
                raise ValueError(f"{key} would change the frozen evaluation cohort")
            rejected.append(dict(patch_path=key,split=row["split"],retained_pixels=int(valid.sum()),
                decision="withheld_below_4096_measured_target_pixels"))
            continue
        if row["split"]=="train":
            n+=band.shape[1]
            values+=band.sum(axis=1)
            squares+=np.square(band).sum(axis=1)
        shutil.copyfile(args.source/key,args.output/key)
        kept.append(dict(row,valid_pixels=str(valid.sum())))
        split=row["split"]
        counts[split]+=1
        orbits[split].add(int(row["orbit"]))
        pairs[split].add(row["pair"])
        exposures[split].update(row["pair"].split("__"))
    for groups in (orbits,exposures):
        if any(groups[a]&groups[b] for a,b in (("train","validation"),("train","test"),("validation","test"))):
            raise ValueError("RGB-only reconstruction shares exposures across splits")
    csv_write(args.output/"manifest.csv",kept)
    csv_write(args.output/"final_quality_exclusions.csv",rejected,
        fields=("patch_path","split","retained_pixels","decision"))
    mean=values/n
    std=np.sqrt(np.maximum(0,squares/n-mean**2))
    if (std<=0).any():
        raise ValueError("Degenerate training-band normalization")
    json_write(args.output/"normalization.json",
        dict(mean=mean.tolist(),std=std.tolist(),fit_split="train",valid_pixels=n))
    summary=dict(splits={k:dict(windows=counts[k],pairs=len(pairs[k]),flybys=sorted(orbits[k])) for k in counts},
        frozen_test_windows=sum(r["split"]=="test" and r["evaluation_set"]=="previous_74" for r in kept),
        excluded_training_windows=len(rejected),minimum_valid_target_pixels=4096)
    json_write(args.output/"summary.json",summary)
    print(summary,flush=True)


if __name__=="__main__":
    main()
