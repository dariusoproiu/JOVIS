"""Export manually adjudicated Phase 7 paired targets and their original measurement receipts."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import shutil

import numpy as np
from PIL import Image, ImageDraw

from build_phase7_paired import coordinates
from clean_phase7_spectral_artifacts import red_dropout, halo_pixels
from export_phase7_training_geometry import coco_export
from package_phase7_training_ready import audit
from phase7_geometry import SOURCES, csv_write, json_write, rgb_preview, rows
from review_phase7_paired_expansion import local_polygon, mask_coverage, signed_distance
from scan_phase7_multichannel_excursions import defects
from scan_phase7_methane_low_values import floor_dropout
from train_phase7_detector import scene_records


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("proposals",type=Path)
    parser.add_argument("fits",type=Path)
    parser.add_argument("review",type=Path)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--settled",type=Path)
    args=parser.parse_args()
    args.review.mkdir(exist_ok=True)
    index={r["id"]:r for r in rows(args.proposals)}
    sheet_rows=[]
    reviewed=[]
    accepted=[]
    baseline=scene_records(args.baseline)
    old_atlas=SOURCES/"training_ready_2026-12-05/paired_geometry_augmented_train/annotation_audit.csv"
    old={r["id"]:r for r in rows(old_atlas) if r.get("centre_longitude_west")}
    known=defaultdict(list)
    for r in baseline:
        p=r.get("provenance",{})
        ref=old.get(r["id"],{})
        longitude=p.get("longitude_west",ref.get("centre_longitude_west"))
        latitude=p.get("latitude",ref.get("centre_planetographic_latitude"))
        if r["objects"] and longitude is not None and latitude is not None:
            known[r["orbit"]].append((float(longitude),float(latitude),r["id"]))
    selected=rows(args.fits)
    if args.settled:
        allow={r["id"] for r in rows(args.settled) if r["decision"]=="accept"}
        selected=[entry for entry in selected if entry["id"] in allow]
    for fit in selected:
        p=index[fit["id"]]
        source=SOURCES/p["path"]
        with np.load(source) as item:
            raw=item["observed"].astype(np.float32)
            shared=item["valid_mask"].astype(bool)
        valid=(raw>0)&(raw<np.array([4000,30000,30000,30000])[:,None,None])&np.isfinite(raw)
        rgb_defect=halo_pixels(raw,valid,red_dropout(raw,valid))
        for _,_,mark,_,_ in defects(raw[1:],valid[1:]):
            rgb_defect |= mark
        target_defect=floor_dropout(raw[0],valid[0],shared)
        shared &= ~(rgb_defect|target_defect)
        cx,cy,a,b,angle=map(float,(fit["x"],fit["y"],fit["a"],fit["b"],fit["angle"]))
        points=local_polygon(cx,cy,a,b,math.radians(angle))
        area,rim=mask_coverage(shared,points)
        available=shared[round(cy),round(cx)]
        receipt_path=source.parent.parent/"receipts"/f'{p["pair"]}.csv'
        receipt=next((r for r in rows(receipt_path) if r["file"]==source.name),None) if receipt_path.is_file() else None
        if receipt is not None:
            world_lon,world_lat,_=coordinates(receipt,p["cohort"])
            lon,lat=float(world_lon[round(cy),round(cx)]),float(world_lat[round(cy),round(cx)])
        else:
            lon,lat=float(p["longitude"]),float(p["latitude"])
        orbit=int(p["orbit"])
        neighbours=sorted((signed_distance(lon,lat,x,y),ident) for x,y,ident in known[orbit])
        if not (a>=b>=4 and 0<=angle<180):
            raise ValueError(f"Bad ellipse parameters for {fit['id']}")
        reason="passes_measured_geometry"
        if not available or area<.95 or rim<.80:
            reason="insufficient_measured_outline_coverage"
        elif rgb_defect[round(cy),round(cx)] or target_defect[round(cy),round(cx)]:
            reason="artefact_at_centre"
        elif neighbours and neighbours[0][0]<max(.27,.58*float(p["radius"])):
            reason="possible_repeat_of_reviewed_vortex"
        reviewed.append(dict(id=fit["id"],orbit=orbit,pair=p["pair"],split=fit.get("split") or p["source_split"],
                           area=round(area,6),rim=round(rim,6),centre_measured=bool(available),
                           closest_vortex=neighbours[0][1] if neighbours else "",
                           closest_degrees=round(neighbours[0][0],5) if neighbours else "",
                           disposition=reason))
        rgb=rgb_preview(raw[1:],valid[1:].all(axis=0))
        missing=Image.blend(rgb,Image.new("RGB",rgb.size,"magenta"),.45)
        marked=Image.composite(rgb,missing,Image.fromarray(shared.astype(np.uint8)*255))
        methane=rgb_preview(np.repeat(raw[:1],3,axis=0),shared)
        sheet_rows.append((fit["id"],marked,methane,points,area,rim,reason))
        if reason!="passes_measured_geometry":
            continue
        known[orbit].append((lon,lat,fit["id"]))
        left,top=np.maximum(0,np.floor(points.min(axis=0)-2)).astype(int)
        right,bottom=np.minimum(127,np.ceil(points.max(axis=0)+2)).astype(int)
        score=np.zeros_like(shared)
        score[top:bottom+1,left:right+1]=shared[top:bottom+1,left:right+1]
        ellipse=dict(center_xy=[cx,cy],semiaxes=[a,b],clockwise_degrees=angle,
                     orientation_sin2=math.sin(math.radians(2*angle)),orientation_cos2=math.cos(math.radians(2*angle)),
                     aspect_ratio=a/b,apparent_area_px2=math.pi*a*b)
        obj=dict(catalogue_id=int(p["method"].split("_")[1]) if p["method"].startswith("catalogue_") else None,
                 box_xyxy=np.round(np.r_[points.min(axis=0),points.max(axis=0)],4).tolist(),
                 polygon=np.round(points,4).tolist(),ellipse=ellipse,label_origin="manual_paired_expansion",
                 pixel_coverage=area,outline_coverage=rim)
        ident=fit["id"]
        row=dict(id=ident,orbit=orbit,split=fit.get("split") or p["source_split"],pair=p["pair"],
                 tensor=f"windows/{ident}.npz",kind="manual_positive",width=128,height=128,
                 objects=[obj],score_box_xyxy=[int(left),int(top),int(right),int(bottom)],
                 extended_gap=False,source=p["path"],provenance=dict(longitude_west=lon,latitude=lat,
                 review=fit["rationale"],proposal=p["method"],ellipse_area_coverage=area,ellipse_rim_coverage=rim,
                 target_id=ident, source_sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
        accepted.append((row,raw,shared,score))
    for start in range(0,len(sheet_rows),10):
        sheet=Image.new("RGB",(5*205,2*122),"#181f2b")
        draw=ImageDraw.Draw(sheet)
        for i,(ident,rgb,methane,points,area,rim,reason) in enumerate(sheet_rows[start:start+10]):
            x,y=i%5*205,i//5*122
            for j,image in enumerate((rgb,methane)):
                im=image.resize((99,99),Image.Resampling.NEAREST)
                trace=[tuple(point*99/128) for point in points]
                ImageDraw.Draw(im).line(trace+[trace[0]],fill="yellow",width=1)
                sheet.paste(im,(x+100*j,y))
            draw.text((x+1,y+101),f"{ident} {area:.1%}/{rim:.1%} {'pass' if reason=='passes_measured_geometry' else 'withhold'}",fill="white")
        sheet.save(args.review/f"{start//10+1:03}.png")
    csv_write(args.review/"adjudication.csv",reviewed)
    print(Counter(r["disposition"] for r in reviewed),Counter(row["split"] for row,*_ in accepted),flush=True)
    if not args.output:
        return
    shutil.copytree(args.baseline,args.output)
    manifest=[*baseline]
    assets={}
    for row,raw,shared,score in accepted:
        current=assets.get(row["source"])
        if current is None:
            assets[row["source"]]=(row,raw,shared,score)
            continue
        first,original,valid,scored=current
        assert first["split"]==row["split"] and first["pair"]==row["pair"]
        assert np.array_equal(original,raw) and np.array_equal(valid,shared)
        first["objects"].extend(row["objects"])
        first["provenance"].setdefault("additional_targets",[]).append(row["provenance"])
        lx,ly,hx,hy=first["score_box_xyxy"]
        x,y,X,Y=row["score_box_xyxy"]
        first["score_box_xyxy"]=[min(lx,x),min(ly,y),max(hx,X),max(hy,Y)]
        scored |= score
    for row,raw,shared,score in assets.values():
        np.savez_compressed(args.output/row["tensor"],observed=np.where(shared[None],raw,0),
                            input_valid_mask=shared,score_mask=score)
        manifest.append(row)
    with (args.output/"manifest.jsonl").open("w",encoding="utf-8") as file:
        for r in manifest:
            file.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    for split in ("train","validation","test"):
        group=[r for r in manifest if r["split"]==split]
        json_write(args.output/f"instances_{split}.json",coco_export(args.output,group))
    audit(args.output,paired=True)
    counts={}
    for split in ("train","validation","test"):
        group=[r for r in manifest if r["split"]==split]
        counts[split]=dict(regions=len(group),ellipses=sum(len(r["objects"]) for r in group),
                           paired_acquisitions=len({r["pair"] for r in group}),
                           flybys=sorted({r["orbit"] for r in group}))
    json_write(args.output/"candidate_summary.json",dict(splits=counts,added=len(accepted),
                admitted_ids=[r["id"] for r,*_ in accepted],new_source_windows=len(assets),training_started=False))


if __name__=="__main__":
    main()


