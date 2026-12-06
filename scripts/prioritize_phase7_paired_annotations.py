"""Use an RGB model to prioritize training windows for direct human-style inspection."""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import json

import numpy as np
from PIL import Image,ImageDraw
import torch

from build_phase7_paired import coordinates
from phase7_geometry import RELEASE,SOURCES,rows,rgb_preview,radiance_quality,longitude_delta
from train_phase7_detector import VortexDetector, scene_records
from train_phase7_ellipse_detector import EllipseDetector
from render_phase7_paired_atlas import COHORTS

BASE=SOURCES/"training_ready_2026-12-05"
OUT=BASE/"model_candidate_atlas"


def predict(batch,option,model,target):
    stack=[]
    for _,_,_,observed,valid in batch:
        inputs=np.log1p(np.maximum(observed[[1,2,3,0]],0))/np.log1p(
                         np.array([30000,30000,30000,4000],dtype=np.float32))[:,None,None]
        low,high=np.percentile(inputs[:3,valid],(2,98),axis=1)
        inputs[:3]=np.clip((inputs[:3]-low[:,None,None])/np.maximum(high-low,.03)[:,None,None],0,1)
        inputs[3]=0
        inputs[:,~valid]=0
        stack.append(inputs)
    with torch.inference_mode():
        heat,box,shape=model(torch.from_numpy(np.stack(stack)))
        heat=heat.sigmoid().numpy()
        box=box.numpy()
        sizes=model.shape_values(shape).numpy()
    for (cohort,path,record,_,valid),scores,offsets,radii in zip(batch,heat,box,sizes):
        strong=[]
        for ix in np.argsort(scores.ravel())[::-1][:15]:
            iy,ix=divmod(int(ix),scores.shape[1])
            y,x=(np.array([iy,ix])+offsets[[1,0],iy,ix])*4
            major,minor=4*np.expm1(radii[:2,iy,ix])
            if not (14<=x<=114 and 14<=y<=114 and 5<=minor<=major<=35 and valid[round(float(y)),round(float(x))]):
                continue
            region=valid[int(y-8):int(y+9),int(x-8):int(x+9)]
            if region.mean()<.93:
                continue
            strong.append((float(scores[iy,ix]),float(x),float(y),float(major)))
        if not strong:
            continue
        lon,lat,_=coordinates(record,cohort)
        score,x,y,rad=max(strong)
        py,px=round(y),round(x)
        radius_deg=float(np.hypot(longitude_delta(lon[64,96],lon[64,32])*np.cos(np.deg2rad(lat[64,64])),
                                lat[96,64]-lat[32,64])/(64*np.sqrt(2))*rad)
        target.append((score,cohort,path,record,float(lon[py,px]),float(lat[py,px]),radius_deg,x,y))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(3)
    model=EllipseDetector()
    model.load_state_dict(torch.load(BASE/"cross_dataset_initialization/rgb_ellipse_first_epoch.pt",
                                     map_location="cpu",weights_only=True))
    model.eval()
    seen={Path(r["tensor"]).name for r in scene_records(RELEASE/"detection_paired")}
    for label in ("paired_atlas","second_atlas"):
        seen.update(Path(r["relative_source"]).name for r in rows(BASE/label/"index.csv"))
    pool=defaultdict(list)
    for cohort in COHORTS:
        root=SOURCES/cohort
        for ledger in (root/"receipts").glob("*.csv"):
            for r in rows(ledger):
                if r["split"]!="train" or r["status"]!="verified_scene_pair" or not r["file"] or r["file"] in seen:
                    continue
                count=int(r["valid_pixels"])
                if count<6500 or float(r.get("gap_seconds",0))>180:
                    continue
                pool[r["pair"]].append((count,cohort,root/"windows"/r["file"],r))
    work=[]
    for group in pool.values():
        work.extend(sorted(group,key=lambda it:-it[0])[:80])
    batch=[]
    candidates=[]
    for index,(_,cohort,path,record) in enumerate(work,1):
        try:
            with np.load(path) as a:
                observed=a["observed"].astype(np.float32)
                valid=a["valid_mask"].astype(bool)
        except FileNotFoundError:
            continue
        ratio,core=radiance_quality(observed[0],valid)
        if ratio>.18 or core<.65:
            continue
        batch.append((cohort,path,record,observed,valid))
        if len(batch)==20:
            predict(batch,None,model,candidates)
            batch=[]
        if index%150==0:
            print("proposals",index,len(work),len(candidates),flush=True)
    if batch:
        predict(batch,None,model,candidates)
    chosen=[]
    places=defaultdict(list)
    by_orbit=Counter()
    for score,cohort,path,r,lon,lat,radius,x,y in sorted(candidates,key=lambda it:(-it[0],it[2].name)):
        orbit=int(r["orbit"])
        if by_orbit[orbit]>=10:
            continue
        near=lambda a,b: np.hypot(longitude_delta(lon,a)*np.cos(np.deg2rad(lat)),lat-b)
        if any(near(a,b)<.8*max(c,radius) for a,b,c in places[orbit]):
            continue
        places[orbit].append((lon,lat,radius))
        by_orbit[orbit]+=1
        chosen.append(dict(id=f'C{len(chosen)+1:03}',cohort=cohort,relative_source=path.relative_to(SOURCES).as_posix(),
                    orbit=orbit,split="train",pair=r["pair"],proposal_score=score,proposal_x=x,proposal_y=y))
        if len(chosen)==84:
            break
    if not chosen:
        raise ValueError("No accessible proposal windows")
    with (OUT/"index.csv").open("w",encoding="utf-8",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(chosen[0]))
        writer.writeheader()
        writer.writerows(chosen)
    for start in range(0,len(chosen),12):
        batch=chosen[start:start+12]
        sheet=Image.new("RGB",(3*276,153*((len(batch)+2)//3)),"#fafafa")
        draw=ImageDraw.Draw(sheet)
        for i,r in enumerate(batch):
            x,y=(i%3)*276,(i//3)*153
            with np.load(SOURCES/r["relative_source"]) as d:
                raw=d["observed"][1:]; common=d["valid_mask"]
            for j,mask in enumerate((((raw>0)&(raw<30000)).all(axis=0),common)):
                sheet.paste(rgb_preview(raw,mask),(x+8+130*j,y))
            draw.text((x+8,y+129),f'{r["id"]} PJ{r["orbit"]} RGB / shared',fill="black")
            for tick in (0,32,64,96):
                for j in (0,1): draw.text((x+8+130*j+tick,y+141),str(tick),fill="black")
                draw.text((x,y+tick),str(tick),fill="white",stroke_width=1,stroke_fill="black")
        sheet.save(OUT/f"atlas_{start//12:02}.png")
    print("Selected for inspection",len(chosen),by_orbit,flush=True)


if __name__=="__main__":
    main()
