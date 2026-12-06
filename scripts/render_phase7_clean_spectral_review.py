"""Render full-color quality-control evidence beside the proposed masks."""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw

from clean_phase7_spectral_artifacts import read_npz
from phase7_geometry import rows
from render_phase7_frozen_photo_audit import gray, tile_sheet, visible
from scan_phase7_clean_photos import write_rows


def marks(image,mask):
    painter=ImageDraw.Draw(image)
    yy,xx=np.nonzero(mask)
    for x,y in zip(xx,yy):
        painter.rectangle((x-2,y-2,x+2,y+2),outline="#ffe800",width=1)
    return image


def spectral(source,audit,output):
    output.mkdir(parents=True,exist_ok=False)
    cases=rows(audit/"chroma_findings.csv")
    cases=sorted(cases,key=lambda row:(row["previous_review_centres"]!="0",row["family"],row["split"],row["asset"]))
    cards, records=[],[]
    for family in {r["family"] for r in cases}:
        archive=np.load(audit/f"{family}_candidate_masks.npz",allow_pickle=False)
        for row in [r for r in cases if r["family"]==family]:
            key=row["asset"]
            a=read_npz(source/family/key)
            roi=a["valid_mask"].astype(bool) if family=="rgb_to_methane" else a["target_valid_mask"].astype(bool)
            raw=a["observed"] if family=="rgb_to_methane" else a["raw_observed"]
            mask=a.get("band_valid_mask", (raw>0)&(raw<np.array([4000,30000,30000,30000])[:,None,None]))
            candidate=archive[key]
            before=visible(raw[1:],mask[1:])
            after=visible(raw[1:],mask[1:]&~candidate)
            actual,_=gray(raw[0],roi)
            records.append(dict(row,index=len(cards)+1,sheet=f"{(len(cards)//12)+1:03d}.png"))
            name=Path(key).stem[-17:]
            label=f'{len(cards)+1} PJ{row["orbit"]} {row["split"][:3]} {name}'
            cards.append(((marks(before,candidate),after,actual),label))
        archive.close()
    for start in range(0,len(cards),12):
        tile_sheet(cards[start:start+12],output/f"{start//12+1:03d}.png",3,2,112,
                   "Compact red-channel dropout review",("RGB and location","RGB if masked","Scored methane"))
    write_rows(output/"index.csv",records)
    print("Rendered",len(cards),"affected windows",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("scan",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    spectral(args.source,args.scan,args.output)


if __name__=="__main__":
    main()

