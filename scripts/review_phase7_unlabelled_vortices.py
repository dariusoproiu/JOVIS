"""Use the archived detector to triage scored regions for missing vortex annotations."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw
import torch
from torch.utils.data import DataLoader

from render_phase7_frozen_photo_audit import overlay, tile_sheet
from scan_phase7_clean_photos import write_rows
from train_phase7_detector import Scenes,VortexDetector,evaluate,iou,scene_records


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--threads",type=int,default=5)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(args.threads)
    model=VortexDetector()
    model.load_state_dict(torch.load(args.checkpoint,map_location="cpu",weights_only=True))
    records=scene_records(args.data)
    asked=[]
    for start in range(0,len(records),512):
        sample=records[start:start+512]
        pred=evaluate(model,DataLoader(Scenes(args.data,sample,False,rgb_size=192),batch_size=16),
                      torch.device("cpu"))
        for r,window in zip(sample,pred):
            gt=np.asarray([obj["box_xyxy"] for obj in r["objects"]]).reshape(-1,4)
            for confidence,box in window:
                if confidence < .40:
                    break
                box=box*(r["width"]/192)
                if iou(box,gt).max(initial=0.) >= .22:
                    continue
                cx,cy=((box[:2]+box[2:])*.5).round().astype(int).clip(0,383)
                asked.append((r,confidence,box,(cx,cy)))
                break
        if start%2048==0:
            print("Archived checkpoint screened",start+len(sample),"RGB scenes",flush=True)
    by=defaultdict(list)
    for record,confidence,box,centre in asked:
        by[record["orbit"]].append((record,confidence,box,centre))
    accepted=[]
    for orbit,group in sorted(by.items()):
        accepted.extend(sorted(group,key=lambda candidate:-candidate[1])[:9])
    cards,index=[],[]
    for i,(r,confidence,box,(cx,cy)) in enumerate(accepted):
        im=Image.open(args.data/r["image"]).convert("RGB")
        actual=np.array(im)
        scope=np.asarray(Image.open(args.data/r["score_mask"])).astype(bool)
        copy=actual.copy()
        copy[~scope]=(copy[~scope]*.48 + np.array([185,0,145])*.52).astype(np.uint8)
        pair=[overlay(x,r) for x in (im,Image.fromarray(copy))]
        for panel in pair:
            ImageDraw.Draw(panel).rectangle(tuple(box),outline="#26eaff",width=2)
        cards.append((pair,f'{r["id"]} PJ{r["orbit"]} {confidence:.2f}'))
        index.append(dict(id=r["id"],orbit=r["orbit"],split=r["split"],confidence=confidence,cx=cx,cy=cy,
                          x0=box[0],y0=box[1],x1=box[2],y1=box[3],centre_scored=bool(scope[cy,cx]),
                          sheet=f'{i//12+1:03d}.png'))
    for start in range(0,len(cards),12):
        tile_sheet(cards[start:start+12],args.output/f'{start//12+1:03d}.png',2,3,121,
                   "Potential missing annotations from archived model predictions",("RGB and proposals","Magenta outside scoring"))
    write_rows(args.output/"index.csv",index)
    print("Found",len(asked),"candidate centres. Rendered",len(index),"priorities.",flush=True)


if __name__=="__main__":
    main()

