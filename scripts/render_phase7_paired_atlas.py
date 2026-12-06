"""Build a label-blind review atlas of measured and registered scene windows."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from build_phase7_paired import coordinates
from phase7_geometry import RELEASE, SOURCES, degrees_per_pixel, longitude_delta, radiance_quality, rgb_preview, rows
from train_phase7_detector import scene_records

ROOT=SOURCES/"training_ready_2026-12-05"
COHORTS=("scene_audit","scene_audit_shifted","scene_audit_dense","native_scene_audit","native_scene_audit_dense",
         "small_target_scene_audit","mission_search/native_audit_local","mission_search/native_audit_new")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--additional", action="store_true")
    args=parser.parse_args()
    OUT=ROOT/("second_atlas" if args.additional else "paired_atlas")
    OUT.mkdir(parents=True,exist_ok=True)
    base=RELEASE/"detection_paired"
    already={Path(r["tensor"]).name for r in scene_records(base)}
    excluded_position=defaultdict(list)
    if args.additional:
        for record in rows(ROOT/"paired_atlas/index.csv"):
            rgb=record["pair"].split("__")[1]
            excluded_position[rgb].append(tuple(float(record[k]) for k in ("longitude","latitude","radius")))
            already.add(Path(record["relative_source"]).name)
    pools=defaultdict(list)
    for cohort in COHORTS:
        root=SOURCES/cohort
        for path in (root/"receipts").glob("*.csv"):
            for record in rows(path):
                name=record.get("file","")
                if record["status"]!="verified_scene_pair" or not name or name in already:
                    continue
                if float(record.get("gap_seconds",0))>180:
                    continue
                count=int(record["valid_pixels"])
                if count < (6600 if args.additional else 7600):
                    continue
                orbit=int(record["orbit"])
                rgb=record["pair"].split("__")[1]
                pools[record["split"],orbit,rgb].append((count,cohort,record,root/"windows"/name))
    chosen=[]
    for key,pool in sorted(pools.items(),key=lambda g: ({"validation":0,"test":1,"train":2}[g[0][0]],g[0][1],g[0][2])):
        split,orbit,rgb=key
        limit=(5 if split!="train" else 3) if args.additional else (7 if split!="train" else 4)
        prior=list(excluded_position[rgb])
        existing=len(prior)
        for count,cohort,record,path in sorted(pool,key=lambda p:(-p[0],p[1],p[3].name)):
            with np.load(path) as sample:
                obs=sample["observed"]
                mask=sample["valid_mask"].astype(bool)
            noise,core=radiance_quality(obs[0],mask)
            if noise>.17 or core<(.68 if args.additional else .72):
                continue
            lon,lat,_=coordinates(record,cohort)
            x=float(lon[64,64])
            y=float(lat[64,64])
            radius=float(np.hypot(longitude_delta(lon,x)*np.cos(np.deg2rad(y)),lat-y).max())
            if any(np.hypot(longitude_delta(x,xx)*np.cos(np.deg2rad(y)),y-yy)<(.43 if args.additional else .65)*min(radius,rr)
                   and max(radius,rr)<1.9*min(radius,rr) for xx,yy,rr in prior):
                continue
            prior.append((x,y,radius))
            prefix="B" if args.additional else "A"
            ident=f"{prefix}{len(chosen)+1:03}"
            chosen.append(dict(id=ident,split=split,orbit=orbit,pair=record["pair"],
                               relative_source=path.relative_to(SOURCES).as_posix(),cohort=cohort,
                               longitude=x,latitude=y,radius=radius,valid_pixels=count,noise=noise))
            if len(prior)-existing>=limit:
                break
    with (OUT/"index.csv").open("w",encoding="utf-8",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(chosen[0]))
        writer.writeheader()
        writer.writerows(chosen)
    for start in range(0,len(chosen),12):
        batch=chosen[start:start+12]
        sheet=Image.new("RGB",(3*276,153*((len(batch)+2)//3)),"#fafafa")
        draw=ImageDraw.Draw(sheet)
        for i,row in enumerate(batch):
            with np.load(SOURCES/row["relative_source"]) as source:
                observed=source["observed"][1:]
                mask=source["valid_mask"].astype(bool)
            for k,valid in enumerate((((observed>0)&(observed<30000)).all(axis=0),mask)):
                sheet.paste(rgb_preview(observed,valid),(i%3*276+8+k*130,i//3*153))
            x,y=i%3*276,i//3*153
            draw.text((x+8,y+129),f'{row["id"]} PJ{row["orbit"]} {row["split"]} RGB / shared',fill="black")
            for tick in (0,32,64,96):
                for k in (0,1): draw.text((x+8+k*130+tick,y+141),str(tick),fill="black")
                draw.text((x,y+tick),str(tick),fill="white",stroke_width=1,stroke_fill="black")
        sheet.save(OUT/f"atlas_{start//12:02}.png")
    print(len(chosen),Counter((r["split"],r["orbit"]) for r in chosen),flush=True)


if __name__=="__main__":
    main()
