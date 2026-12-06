"""Render every corrected reconstruction and gap window with independent risk ordering."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from clean_phase7_spectral_artifacts import read_npz
from phase7_geometry import rows
from render_phase7_frozen_photo_audit import gray,tile_sheet,visible
from scan_phase7_clean_photos import write_rows
from train_phase7_detector import scene_records


def single(item):
    root,kind,row = item
    if kind=="rgb_to_methane":
        asset=row["patch_path"]
        record=read_npz(root/kind/asset)
        raw=record["observed"]
        valid=(raw>0)&(raw<np.array([4000,30000,30000,30000])[:,None,None])
        target=record["valid_mask"].astype(bool)
        b,_=gray(raw[0],target)
        panels=(visible(raw[1:],valid[1:]),b)
    else:
        asset=row["tensor"]
        record=read_npz(root/kind/asset)
        raw=record["raw_observed"]
        valid=record["band_valid_mask"]
        result=read_npz(root/kind/"estimates"/f'{row["id"]}.npz')
        b,scale=gray(raw[0],valid[0])
        predicted=result["methane_estimated_mask"]
        after,_=gray(result["methane_completed"],valid[0]|predicted,scale,predicted)
        panels=(visible(raw[1:],valid[1:]),b,after)
        target=record["target_valid_mask"]
    normalized=np.log1p(raw[1:].clip(0,30000))
    safe=ndi.minimum_filter(valid[1:].all(axis=0),size=5)
    median=ndi.median_filter(normalized,size=(1,3,3),mode="nearest")
    residual=normalized-median
    color_grain=np.std(residual,axis=0)[safe]
    risk=float(np.quantile(color_grain,.90)) if color_grain.size else 1.
    detail = dict(dataset=kind,id=row.get("id",Path(asset).stem),asset=asset,
                  split=row["split"],orbit=row["orbit"],colour_grain=round(risk,6),target_pixels=int(target.sum()))
    return panels,detail


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    on_disk={
        "rgb_to_methane":rows(args.data/"rgb_to_methane/manifest.csv"),
        "gap_data":scene_records(args.data/"gap_data"),
    }
    for kind,current in on_disk.items():
        dest=args.output/kind
        dest.mkdir()
        with ThreadPoolExecutor(max_workers=6) as pool:
            outcomes=list(pool.map(single,((args.data,kind,row) for row in current)))
        outcomes.sort(key=lambda packed:-packed[1]["colour_grain"])
        limit=24 if kind=="rgb_to_methane" else 18
        n=2 if kind=="rgb_to_methane" else 3
        cols=4 if n==2 else 3
        head=("RGB input","Measured target") if n==2 else ("RGB input","Measured methane","Estimated pixels in cyan")
        manifest=[]
        for start in range(0,len(outcomes),limit):
            batch=[]
            page=f"{start//limit+1:03d}.png"
            for index,(panels,row) in enumerate(outcomes[start:start+limit],start+1):
                name=f'{index} PJ{row["orbit"]} {row["split"][:3]} {row["id"][-17:]}'
                batch.append((panels,name))
                manifest.append(dict(row,index=index,sheet=f"{kind}/{page}"))
            tile_sheet(batch,dest/page,n,cols,104,"Corrected data ordered by RGB colour grain",head)
        write_rows(dest/"index.csv",manifest)
        print(kind,len(outcomes),flush=True)


if __name__=="__main__":
    main()

