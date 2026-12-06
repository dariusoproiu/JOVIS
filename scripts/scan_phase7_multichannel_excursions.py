"""Locate compact, single-channel RGB excursions for visual screening."""
import argparse
from collections import Counter
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from clean_phase7_spectral_artifacts import read_npz
from phase7_geometry import rows
from render_phase7_frozen_photo_audit import gray, tile_sheet, visible
from train_phase7_detector import scene_records


def defects(rgb,valid):
    good=valid.all(axis=0)
    interior=ndi.minimum_filter(good,size=5)
    background=ndi.median_filter(rgb,size=(1,7,7),mode="nearest")
    ratio=rgb / np.maximum(background,1)
    output=[]
    for band in range(3):
        others=[i for i in range(3) if i!=band]
        steady=(np.abs(ratio[others]-1)<.22).all(axis=0)
        base=interior & steady & (background>75).all(axis=0)
        for bright,candidates in ((True,ratio[band]>1.85),(False,ratio[band]<.60)):
            labels,_=ndi.label(base&candidates,np.ones((3,3),bool))
            for lab,box in enumerate(ndi.find_objects(labels),1):
                component=labels[box]==lab
                local=ratio[band][box][component]
                peak=float(local.max() if bright else local.min())
                if not 1<=component.sum()<=40 or max(component.shape)>12:
                    continue
                if (bright and peak<2.45) or (not bright and peak>.36):
                    continue
                mask=np.zeros(good.shape,dtype=bool)
                mask[box]=component
                ys,xs=np.where(mask)
                output.append((band,peak,mask,round(xs.mean()),round(ys.mean())))
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    args.output.mkdir(exist_ok=False)
    cards,findings=[],[]
    ceiling=np.array([4000,30000,30000,30000])[:,None,None]
    for name in ("rgb_to_methane","gap_data","detector_natural","detector_hidden_strip"):
        dest=args.source/name if name in {"rgb_to_methane","gap_data"} else args.source/"gap_data"/name
        index=rows(dest/"manifest.csv") if name=="rgb_to_methane" else scene_records(dest)
        for row in index:
            asset=row.get("patch_path",row.get("tensor"))
            archive=read_npz(dest/asset)
            raw=archive["raw_observed"] if name=="gap_data" else archive["observed"]
            valid=archive.get("band_valid_mask", (raw>0)&(raw<ceiling))
            score=archive[{"rgb_to_methane":"valid_mask","gap_data":"target_valid_mask"}.get(name,"score_mask")].astype(bool)
            annotations=defects(raw[1:].astype(np.float32),valid[1:])
            if not annotations:
                continue
            rgb=visible(raw[1:],valid[1:])
            marked=rgb.copy()
            pen=ImageDraw.Draw(marked)
            for band,peak,mask,x,y in annotations:
                pen.rectangle((x-5,y-5,x+5,y+5),outline="#ffe321",width=1)
                findings.append(dict(family=name,split=row["split"],orbit=row["orbit"],asset=asset,
                                     band="RGB"[band],ratio=round(peak,3),x=x,y=y,
                                     pixels=int(mask.sum()),scored_pixels=int((mask&score).sum()),
                                     sheet=f"{len(cards)//12+1:03d}.png"))
            cards.append(((rgb,marked),f'{len(cards)+1} {name[:3]} PJ{row["orbit"]} {row["split"][:3]}'))
    for i in range(0,len(cards),12):
        tile_sheet(cards[i:i+12],args.output/f"{i//12+1:03d}.png",2,3,118,
                   "Compact single-channel excursions",("RGB", "Candidates in yellow"))
    with (args.output/"findings.csv").open("w",newline="",encoding="utf-8") as file:
        fields=("family","split","orbit","asset","band","ratio","x","y","pixels","scored_pixels","sheet")
        writer=csv.DictWriter(file,fieldnames=fields)
        writer.writeheader()
        writer.writerows(findings)
    print("Candidate components",Counter((r["family"],r["band"]) for r in findings),"image cards",len(cards),flush=True)


if __name__=="__main__":
    main()

