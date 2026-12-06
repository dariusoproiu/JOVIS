"""Review measured pixels, withheld targets, and gap estimates on common scales."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from freeze_phase7_gap_holdouts import FAMILIES, unpack
from materialize_phase7_gap_inputs import Predictor, source_inputs
from phase7_geometry import rows, rgb_preview
from train_phase7_detector import scene_records

BACKGROUND = np.array([45,52,62], dtype=np.uint8)
PANEL = 156


def contrast(methane, observed):
    a,b=np.percentile(methane[observed],(2,98))
    return float(a),max(1.,float(b-a))


def gray(value, mask, contrast_parameters, highlights=None):
    a,b=contrast_parameters
    grey=(np.clip((value-a)/b,0,1)*255).astype(np.uint8)
    rgb=np.repeat(grey[:,:,None],3,axis=2)
    rgb[~mask]=BACKGROUND
    if highlights is not None:
        rgb[highlights]=((.61*rgb[highlights]+.39*np.array([56,223,236]))).astype(np.uint8)
    return Image.fromarray(rgb)


def compose(blocks, titles, output, main):
    sheet=Image.new("RGB",(len(titles)*(PANEL+7)+16, 50+len(blocks)*(PANEL+20)),"#17212b")
    draw=ImageDraw.Draw(sheet)
    draw.text((8,7),main,fill="white")
    for j,title in enumerate(titles):
        draw.text((8+j*(PANEL+7),29),title,fill="white")
    for i,(pics,caption) in enumerate(blocks):
        y=49+i*(PANEL+20)
        for j,im in enumerate(pics):
            sheet.paste(im.resize((PANEL,PANEL),Image.Resampling.NEAREST),(8+j*(PANEL+7),y))
        draw.text((8,y+PANEL+3),caption,fill="white")
    sheet.save(output)


def genuine_examples(data, directory):
    listings=rows(data/"genuine_gap_examples.csv")
    blocks=[]
    for row in listings:
        source=source_inputs(data/row["tensor"])
        estimate=source_inputs(data/row["estimates"])
        raw,valid=source["raw_observed"],source["band_valid_mask"]
        covered,filled=valid[0],estimate["methane_completed"]
        made=estimate["methane_estimated_mask"]
        display=contrast(raw[0],covered)
        rgb=rgb_preview(raw[1:],valid[1:].all(axis=0))
        pics=(rgb,gray(raw[0],covered,display),gray(filled,covered|made,display),
              gray(filled,covered|made,display,highlights=made))
        caption=f'PJ{row["orbit"]}  {made.sum():,} genuine missing pixels estimated near measurements'
        blocks.append((pics,caption))
    for start in range(0,len(blocks),8):
        name="genuine_gap_review.png" if start==0 else f"genuine_gap_review_{start//8+1}.png"
        compose(blocks[start:start+8],("Measured RGB","Measured methane","Completed methane","Estimated pixels in cyan"),
            directory/name,"Examples with genuine methane coverage gaps. Dark grey shows remaining unavailable pixels.")


def synthetic_examples(data, directory):
    store={r["id"]:r for r in scene_records(data) if r["split"]=="test"}
    with np.load(data/"holdout_test.npz") as file:
        cases=[(str(ident),str(family),unpack(mask),unpack(truth)) for ident,family,mask,truth in
               zip(file["ids"],file["families"],file["masks"],file["targets"])]
    chosen=[]
    for orbit in sorted({r["orbit"] for r in store.values()}):
        for family in FAMILIES:
            cohort=[k for k in cases if k[1]==family and store[k[0]]["orbit"]==orbit]
            if cohort:
                chosen.append(cohort[len(cohort)//2])
    method=Predictor(data)
    blocks=[]
    for ident,family,mask,truth in chosen:
        row=store[ident]
        source=source_inputs(data/row["tensor"])
        raw,valid=source["raw_observed"],source["band_valid_mask"]
        _,v,filled,eligible=method(raw,valid,mask,truth)
        display=contrast(raw[0],v[0])
        rgb=rgb_preview(raw[1:],valid[1:].all(axis=0))
        e=abs(filled[truth]-raw[0,truth])
        error=np.zeros((128,128),dtype=np.float32)
        error[truth]=e
        pics=(rgb,gray(raw[0],valid[0],display),gray(raw[0],v[0],display),
              gray(filled,v[0]|eligible,display),gray(error,truth,(0,60)))
        caption=f'PJ{row["orbit"]}  {ident}  {family.replace("_"," ")}  {truth.sum()} hidden measured pixels  MAE {e.mean():.1f}'
        blocks.append((pics,caption))
    compose(blocks,("Measured RGB","Methane reference","Model input methane","Reconstructed methane","Absolute error, 0 to 60"),
        directory/"heldout_methane_gap_review.png",
        "Fixed test windows with measured methane withheld. Methane panels share a scale within each row.")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(4)
    review=args.data/"review"
    review.mkdir(exist_ok=True)
    genuine_examples(args.data,review)
    synthetic_examples(args.data,review)
    print("Genuine and artificial gap review sheets rendered.",flush=True)


if __name__=="__main__":
    main()
