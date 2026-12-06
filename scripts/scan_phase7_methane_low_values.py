"""Audit unusually low positive methane values within measured-scoring masks."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw
from scipy import ndimage as ndi

from clean_phase7_spectral_artifacts import read_npz
from phase7_geometry import rows
from render_phase7_frozen_photo_audit import gray,tile_sheet,visible
from scan_phase7_clean_photos import write_rows
from train_phase7_detector import scene_records


def floor_dropout(methane,valid,score):
    bright=valid & (methane>=80)
    if bright.sum()<256:
        return np.zeros_like(score)
    high=np.median(methane[bright])
    # Look for signals under one twentieth of the window's normal measurements.
    if high<120:
        return np.zeros_like(score)
    low=score & (methane<min(.05*high,22))
    # Require nearby physical high-signal data and a compact or sharply bounded low plateau.
    strong=ndi.maximum_filter(np.where(bright,methane,0),size=9)>max(80,.35*high)
    labels,_=ndi.label(low,np.ones((3,3),bool))
    keep=np.bincount(labels[strong].ravel(),minlength=int(labels.max())+1)>0
    keep[0]=False
    return keep[labels]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    cards,findings=[],[]
    for name in ("rgb_to_methane","gap_data","detector_natural","detector_hidden_strip"):
        root=args.data/name if name in {"rgb_to_methane","gap_data"} else args.data/"gap_data"/name
        index=rows(root/"manifest.csv") if name=="rgb_to_methane" else scene_records(root)
        masks={}
        for row in index:
            key=row.get("patch_path",row.get("tensor"))
            a=read_npz(root/key)
            raw=a["raw_observed"] if name=="gap_data" else a["observed"]
            mask=a.get("band_valid_mask", (raw>0)&(raw<np.array([4000,30000,30000,30000])[:,None,None]))
            field={"rgb_to_methane":"valid_mask","gap_data":"target_valid_mask"}.get(name,"score_mask")
            score=a[field].astype(bool)
            target=score&mask[0]
            suspect=floor_dropout(raw[0],mask[0],target)
            if not suspect.any():
                continue
            masks[key]=suspect
            old,scale=gray(raw[0],target)
            additional=np.asarray(old).copy()
            additional[suspect]=(255,66,128)
            note=f'{len(cards)+1} {name[:3]} PJ{row["orbit"]} {row["split"][:3]} {suspect.sum()} pixels'
            cards.append(((visible(raw[1:],mask[1:]),old,Image.fromarray(additional)),note))
            findings.append(dict(dataset=name,asset=key,split=row["split"],orbit=row["orbit"],index=len(cards),
                                 id=row.get("id",""),pixels=int(suspect.sum()),before=int(target.sum()),
                                 after=int((target&~suspect).sum()),sheet=f'{(len(cards)-1)//12+1:03d}.png'))
        np.savez_compressed(args.output/f"{name}_dropouts.npz",**masks)
    for start in range(0,len(cards),12):
        tile_sheet(cards[start:start+12],args.output/f'{start//12+1:03d}.png',3,2,112,
                   "Unusually low positive methane in scoring scope",("RGB","Scored methane","Low positive values in magenta"))
    write_rows(args.output/"findings.csv",findings,
               ("dataset","asset","split","orbit","index","id","pixels","before","after","sheet"))
    print(Counter(r["dataset"] for r in findings),"measurements flagged",sum(r["pixels"] for r in findings),flush=True)


if __name__=="__main__":
    main()

