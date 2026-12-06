"""Mask reviewed peripheral methane dropouts while retaining raw measured values."""
import argparse
from pathlib import Path
import shutil

import numpy as np
from scipy import ndimage as ndi

from clean_phase7_spectral_artifacts import read_npz
from phase7_geometry import rows, csv_write, json_write


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("reviewed_masks",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--quarantine",type=Path)
    args=parser.parse_args()
    rejected={row["asset"]:row for row in rows(args.quarantine)} if args.quarantine else {}
    recon=args.source/"rgb_to_methane"
    def skip_excluded(dirpath,names):
        directory=Path(dirpath)
        if directory==recon/"windows":
            return {name for name in names if ("windows/"+name) in rejected}
        return set()
    shutil.copytree(args.source,args.output,ignore=skip_excluded)
    data=args.output/"rgb_to_methane"
    manifest=rows(data/"manifest.csv")
    repairs_path=data/"target_mask_repairs.csv"
    repaired=[row for row in rows(repairs_path) if row["asset"] not in rejected] if repairs_path.exists() else []
    already_repaired={row["asset"] for row in repaired}
    retained=[]
    exclusions=rows(data/"visual_quarantine.csv")
    values,squares=np.zeros(4),np.zeros(4)
    pixels=0
    with np.load(args.reviewed_masks,allow_pickle=False) as flagged:
        for record in manifest:
            key=record["patch_path"]
            if key in rejected:
                exclusions.append(dict(asset=key,split=record["split"],orbit=record["orbit"],reason=rejected[key]["reason"]))
                continue
            retained.append(record)
            sample=read_npz(data/key)
            m=sample["observed"][0]
            target=sample["valid_mask"].astype(bool)
            if key in flagged and key not in already_repaired:
                seed=flagged[key]
                ordinary=m[target&(m>=80)]
                fringe=ndi.binary_dilation(seed,iterations=6)&target&(m<.25*np.median(ordinary))
                bad=ndi.binary_propagation(seed,mask=(seed|fringe),structure=np.ones((3,3),bool))
                if (bad&~target).any() or (target&~bad).sum()<4096:
                    raise ValueError(f"{key} lacks enough measured target pixels after repair")
                sample["methane_target_artifact_mask"]=bad
                sample["valid_mask"]=target&~bad
                sample["vortex_mask"]=sample["vortex_mask"].astype(bool)&~bad
                np.savez_compressed(data/key,**sample)
                record["valid_pixels"]=str(sample["valid_mask"].sum())
                target=sample["valid_mask"]
                repaired.append(dict(asset=key,split=record["split"],orbit=record["orbit"],seed_pixels=int(seed.sum()),
                                     excluded_target_pixels=int(bad.sum()),scored_pixels=int(target.sum()),
                                     changed_measurements=0))
            if record["split"]=="train":
                values_at_target=sample["observed"][:,target].astype(np.float64)
                values+=values_at_target.sum(axis=1)
                squares+=np.square(values_at_target).sum(axis=1)
                pixels+=values_at_target.shape[1]
    csv_write(data/"manifest.csv",retained)
    csv_write(data/"visual_quarantine.csv",exclusions)
    mean=values/pixels
    std=np.sqrt(np.maximum(0,squares/pixels-mean**2))
    if (std<=0).any():
        raise ValueError("Degenerate normalization")
    json_write(data/"normalization.json",dict(mean=mean.tolist(),std=std.tolist(),fit_split="train",valid_pixels=pixels))
    csv_write(data/"target_mask_repairs.csv",repaired)
    status=dict(windows=len(retained),counts={name:sum(row["split"]==name for row in retained)
                for name in ("train","validation","test")},masked_methane_windows=len(repaired),
                withheld_windows=len(exclusions),training_started=False)
    json_write(data/"review_status.json",status)
    print(status,flush=True)
    print("Reviewed measured-target exclusions",repaired,flush=True)


if __name__=="__main__":
    main()


