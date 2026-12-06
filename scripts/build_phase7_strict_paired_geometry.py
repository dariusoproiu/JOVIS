"""Freeze independently drawn paired ellipses at the original 95% mask gate."""
import argparse
import csv
import json
from pathlib import Path
from collections import Counter

import numpy as np
from PIL import Image,ImageDraw

from build_phase7_paired import coordinates
from build_phase7_redrawn_ellipses import outline
from build_phase7_rgb_geometry import DEST,parameters
from phase7_geometry import RELEASE,SOURCES,poly_mask,rgb_preview,stretch,rows,longitude_delta
from train_phase7_detector import scene_records

BASE=DEST/"paired_geometry"
ATLAS=DEST/"paired_atlas"
PILOT=SOURCES/"detector_manual_training"/"paired"
SCORE_GATE=.95
RIM_GATE=.80
BACKGROUND_ATLAS=[
    ("A007",(11,78,54,112),"Open lower band away from the curled structures."),
    ("A025",(14,73,53,102),"Open lower band below the dark oval."),
    ("A061",(31,77,59,106),"Uniform lower strip below the bright spots."),
    ("A082",(22,53,61,75),"Mottled band with no closed outline in the reviewed region."),
]


def read(path):
    with path.open(newline="",encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def circle_meta(points):
    centre,major,minor,angle=parameters(points)
    return dict(center_xy=centre.round(4).tolist(),semiaxes=[round(float(major),4),round(float(minor),4)],
                clockwise_degrees=round(float(np.rad2deg(angle)),4),
                orientation_sin2=round(float(np.sin(2*angle)),6),
                orientation_cos2=round(float(np.cos(2*angle)),6),
                aspect_ratio=round(float(major/minor),5),
                apparent_area_px2=round(float(np.pi*major*minor),3))


def resolution(lon,lat):
    return float(np.hypot(longitude_delta(lon[64,96],lon[64,32])*np.cos(np.deg2rad(lat[64,64])),
                         lat[96,64]-lat[32,64]) / (64*np.sqrt(2)))


def location(points,r):
    source=r["source"]
    filename=Path(r["tensor"]).name
    ledger=SOURCES/source/"receipts"/f'{r["pair"]}.csv'
    receipt=next(row for row in rows(ledger) if row["file"]==filename)
    lon,lat,_=coordinates(receipt,source)
    c=np.rint(points.mean(0)).astype(int)
    return float(lon[c[1],c[0]]),float(lat[c[1],c[0]]),resolution(lon,lat)


def main():
    global BASE
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expanded", action="store_true")
    parser.add_argument("--training-extension", action="store_true")
    args=parser.parse_args()
    if args.training_extension and not args.expanded:
        parser.error("--training-extension requires --expanded")
    if args.expanded:
        BASE=DEST/("paired_geometry_augmented_train" if args.training_extension else "paired_geometry_expanded")
    for path in (BASE/"windows",BASE/"review"):
        path.mkdir(parents=True,exist_ok=True)
    records={r["id"]:r for r in scene_records(RELEASE/"detection_paired")}
    atlas={r["id"]:r for r in read(ATLAS/"index.csv")}
    manual={r["id"]:r for r in read(ATLAS/"manual_outlines.csv")}
    if args.expanded:
        second=DEST/"second_atlas"
        atlas.update({r["id"]:r for r in read(second/"index.csv")})
        manual.update({r["id"]:r for r in read(second/"manual_outlines.csv")})
    extension_ids=set()
    if args.training_extension:
        directory=DEST/"model_candidate_atlas"
        candidate_records={r["id"]:r for r in read(directory/"index.csv")}
        new_outlines={r["id"]:r for r in read(directory/"manual_outlines.csv")}
        extension_ids=set(new_outlines)
        if any(candidate_records[ident]["split"]!="train" for ident in extension_ids):
            raise ValueError("The additional annotations can only change the training split")
        atlas.update(candidate_records)
        manual.update(new_outlines)
    queue=[]
    for r in scene_records(PILOT):
        item=records[r["id"]]
        points=np.asarray(r["objects"][0]["polygon"]) if r["objects"] else None
        queue.append((r, PILOT/r["tensor"], points, "Reviewed on the original paired RGB.",
                      "input_valid_mask", "score_mask",item))
    for ident,row in manual.items():
        item=atlas[ident]
        points=outline(*(int(row[key]) for key in ("cx","cy","rx","ry","angle")))
        a,b=np.floor(points.min(0)).astype(int)
        c,d=np.ceil(points.max(0)).astype(int)
        window=(max(0,a-3),max(0,b-3),min(128,c+4),min(128,d+4))
        path=SOURCES/item["relative_source"]
        queue.append((dict(id=ident,orbit=int(item["orbit"]),split=item["split"],pair=item["pair"],score_box_xyxy=window),
                      path,points,row["note"],"valid_mask",None,dict(source=item["cohort"],pair=item["pair"],tensor=path.name)))
    for ident,rectangle,note in BACKGROUND_ATLAS:
        item=atlas[ident]
        queue.append((dict(id=ident,orbit=int(item["orbit"]),split=item["split"],pair=item["pair"],score_box_xyxy=rectangle),
                      SOURCES/item["relative_source"],None,note,"valid_mask",None,None))
    proposals=[]
    findings=[]
    for r,path,points,note,mask_key,score_key,receipt in queue:
        with np.load(path) as arrays:
            observed=arrays["observed"].copy()
            mask=arrays[mask_key].astype(bool)
            existing_score=arrays[score_key].astype(bool) if score_key else mask
        x0,y0,x1,y1=r["score_box_xyxy"]
        score=np.zeros((128,128),bool)
        score[y0:y1,x0:x1]=True
        fin=dict(id=r["id"],split=r["split"],orbit=r["orbit"],source_pair=r["pair"],status="",
                 ellipse_area_coverage="",ellipse_rim_coverage="",review=note,
                 centre_longitude_west="",centre_planetographic_latitude="",nominal_km_per_px="")
        findings.append(fin)
        objs=[]
        if points is not None:
            xy=np.rint(points).astype(int).clip(0,127)
            cx,cy=np.rint(points.mean(0)).astype(int)
            poly_mask_here=poly_mask(points,128,128)
            area=float(mask[poly_mask_here].mean())
            boundary=float(mask[xy[:,1],xy[:,0]].mean())
            fin.update(ellipse_area_coverage=area,ellipse_rim_coverage=boundary)
            if (not (points>=1).all() or not (points<127).all() or not mask[cy,cx] or area<SCORE_GATE
                    or boundary<RIM_GATE or (mask&poly_mask_here&~score).any()):
                fin["status"]="insufficient_full_outline_support"
                continue
            lon,lat,res=location(points,receipt)
            scale_km=res*np.pi/180*71492
            fin.update(centre_longitude_west=lon,centre_planetographic_latitude=lat,nominal_km_per_px=scale_km)
            geometry=circle_meta(points)
            geometry.update(nominal_major_semiaxis_km=round(geometry["semiaxes"][0]*scale_km,2),
                            nominal_minor_semiaxis_km=round(geometry["semiaxes"][1]*scale_km,2))
            objs=[dict(catalogue_id=None,box_xyxy=np.round([*points.min(0),*points.max(0)],3).tolist(),
                       polygon=points.round(4).tolist(),ellipse=geometry,label_origin="manual_paired_rgb",
                       pixel_coverage=area,outline_coverage=boundary)]
            score &= mask
        else:
            score &= existing_score
        if int(score.sum())<192 or not np.isfinite(observed[:,mask]).all():
            fin["status"]="insufficient_scored_area"
            continue
        limits=np.array([4000,30000,30000,30000])[:,None]
        if np.any(observed[:,mask]<=0) or np.any(observed[:,mask]>=limits):
            fin["status"]="invalid_source_radiance"
            continue
        if points is None:
            priority=0.
            geo=None
        else:
            priority=area+boundary/10
            geo=(lon,lat,res*objs[0]["ellipse"]["semiaxes"][0])
        proposals.append((priority,r,observed,mask,score,objs,fin,geo))
    retained=[]
    places={}
    for priority,r,observed,mask,score,objects,fin,geo in sorted(proposals,key=lambda x:(x[1]["id"] in extension_ids,-x[0],x[1]["id"])):
        if geo:
            lon,lat,radius=geo
            cluster=places.setdefault(r["orbit"],[])
            near=lambda a,b: np.hypot(longitude_delta(lon,a)*np.cos(np.deg2rad(lat)),lat-b)
            if any(near(a,b)<.70*min(radius,c) for a,b,c in cluster):
                fin["status"]="repeat_appearance_of_reviewed_vortex"
                continue
            cluster.append(geo)
        asset=f'windows/{r["id"]}.npz'
        observed[:,~mask]=0
        np.savez_compressed(BASE/asset,observed=observed,input_valid_mask=mask,score_mask=score)
        retained.append(dict(id=r["id"],orbit=r["orbit"],split=r["split"],pair=r["pair"],
                             tensor=asset,kind="manual_positive" if objects else "reviewed_background",
                             objects=objects,score_box_xyxy=[int(v) for v in r["score_box_xyxy"]],extended_gap=False,
                             provenance=fin))
        fin["status"]="accepted"
    retained.sort(key=lambda r:r["id"])
    split_report={}
    groups={key:[r for r in retained if r["split"]==key] for key in ("train","validation","test")}
    for split,cohort in groups.items():
        orbits={r["orbit"] for r in cohort}
        exposures={s for r in cohort for s in r["pair"].split("__")}
        for other,vals in groups.items():
            if other==split:
                continue
            if orbits&{r["orbit"] for r in vals} or exposures&{s for r in vals for s in r["pair"].split("__")}:
                raise ValueError(f"{split} and {other} share a flyby or release exposure")
        positives=sum(len(r["objects"]) for r in cohort)
        negatives=sum(not r["objects"] for r in cohort)
        if not positives or not negatives:
            raise ValueError(f"{split} lacks a positive or background")
        split_report[split]=dict(scenes=len(cohort),ellipses=positives,backgrounds=negatives,pairs=len({r["pair"] for r in cohort}),
                                 orbits=sorted(orbits))
        render(cohort,split)
    if args.training_extension:
        previous=scene_records(DEST/"paired_geometry_expanded")
        original_ids={r["id"] for r in previous}
        if [r for r in retained if r["id"] in original_ids] != previous:
            raise ValueError("The extension changed a record in the frozen benchmark")
    with (BASE/"manifest.jsonl").open("w",encoding="utf-8") as file:
        for record in retained:
            file.write(json.dumps(record,separators=(",",":"),allow_nan=False)+"\n")
    with (BASE/"annotation_audit.csv").open("w",encoding="utf-8",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(findings[0]))
        writer.writeheader()
        writer.writerows(findings)
    (BASE/"summary.json").write_text(json.dumps(dict(splits=split_report,decisions=Counter(f["status"] for f in findings)),indent=2),encoding="utf-8")
    print(split_report,Counter(f["status"] for f in findings),flush=True)


def render(records,split):
    sheet=Image.new("RGB",(4*266,151*((len(records)+3)//4)),"white")
    write=ImageDraw.Draw(sheet)
    for i,r in enumerate(records):
        with np.load(BASE/r["tensor"]) as bands:
            observed,valid=bands["observed"],bands["input_valid_mask"]
        raw=rgb_preview(observed[1:],valid)
        methane=stretch(observed[0],valid)
        colors=np.repeat(methane[:,:,None],3,axis=2)
        colors[~valid]=(52,59,70)
        for j,im in enumerate((raw,Image.fromarray(colors))):
            d=ImageDraw.Draw(im)
            d.rectangle(r["score_box_xyxy"],outline="#66eeff")
            for obj in r["objects"]:
                p=[tuple(x) for x in obj["polygon"]]
                d.line(p+[p[0]],fill="#ffe833",width=1)
            sheet.paste(im,(i%4*266+j*130,i//4*151))
        extra=r["provenance"]["ellipse_area_coverage"]
        write.text((i%4*266,i//4*151+129),f'{r["id"]}  PJ{r["orbit"]}  '+(f"{extra:.0%} coverage" if extra else "background"),
                   fill="black")
    sheet.save(BASE/"review"/f"{split}.png")


if __name__=="__main__":
    main()
