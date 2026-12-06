"""Freeze RGB oriented geometry where original-subject annotations support it."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import os

import numpy as np
from PIL import Image, ImageDraw

from phase7_geometry import (ANGLES, CATALOG, RELEASE, ROOT, SOURCES, degrees_per_pixel, draw_labels,
                             json_write, longitude_delta, poly_mask, rgb_preview)
from train_phase7_detector import scene_records

DEST = SOURCES / "training_ready_2026-12-05"
ORIGINALS = RELEASE / "detection_rgb"


def polygon(centre, axes, angle):
    u = np.column_stack((np.cos(ANGLES), np.sin(ANGLES))) * axes
    c, s = np.cos(angle), np.sin(angle)
    return u @ np.array([[c, s], [-s, c]]) + centre


def parameters(points):
    centre = points.mean(axis=0)
    centered = points-centre
    values, vectors = np.linalg.eigh(2*centered.T@centered/len(points))
    major, minor = np.sqrt(np.maximum(values[::-1], 0))
    direction = vectors[:,1]
    angle = float(np.arctan2(direction[1],direction[0]) % np.pi)
    return centre, major, minor, angle


def intersection(first, second):
    combined = np.vstack((first, second))
    origin = np.floor(combined.min(axis=0)).astype(int)
    width,height = np.ceil(combined.max(axis=0)-origin+1).astype(int)
    if max(width,height) > 1024:
        return 0.
    a=poly_mask(first-origin,int(width),int(height))
    b=poly_mask(second-origin,int(width),int(height))
    return float((a&b).sum()/max(1,(a|b).sum()))


def direct_controls(entry, scene, prior):
    latitude, longitude = scene["latitude"], scene["longitude_west"]
    h, v = degrees_per_pixel(latitude)
    proposed = np.asarray(prior["polygon"])
    votes=[]
    unique=set()
    for e in entry["extracts"]:
        if e["subject_id"] != scene["id"]:
            continue
        key=tuple(e[k] for k in ("lon","lat","rx","ry","angle"))
        if key in unique:
            continue
        unique.add(key)
        cx=192-longitude_delta(e["lon"],longitude)/h
        cy=192-(e["lat"]-latitude)/v
        # The catalogue extract stores the author-exported orientation and the 384-pixel
        # semiaxes. Its x/y are relative to the clustering reference, so invert lon/lat.
        points=polygon(np.array([cx,cy]),np.array([e["rx"],e["ry"]]),np.deg2rad(e["angle"]))
        if np.isfinite(points).all() and min(e["rx"],e["ry"])>=4:
            votes.append((float(cx),float(cy),points))
    if len(votes)<3:
        return None,len(votes),"fewer_than_three_distinct_subject_extracts"
    overlap=np.array([intersection(p,proposed) for _,_,p in votes])
    good=np.flatnonzero(overlap>=.45)
    if len(good)<3 or len(good)<.6*len(votes):
        return None,len(votes),"insufficient_subject_consensus"
    scores=[np.median([intersection(votes[i][2], votes[j][2]) for j in good]) for i in good]
    chosen=good[int(np.argmax(scores))]
    if max(scores)<.55:
        return None,len(votes),"shape_disagreement"
    # Preserve the medoid of the original-subject outlines, retaining catalogue provenance.
    points=votes[chosen][2]
    centre,major,minor,angle=parameters(points)
    ious=np.array([intersection(points,votes[j][2]) for j in good])
    spread=np.linalg.norm(np.array([[votes[j][0],votes[j][1]] for j in good])-centre,axis=1)
    result=dict(catalogue_id=prior["catalogue_id"],label_origin="jvh_subject_ellipse_medoid",
                polygon=np.round(points,3).tolist(),
                box_xyxy=np.round([*points.min(axis=0),*points.max(axis=0)],3).tolist(),
                ellipse=dict(center_xy=np.round(centre,4).tolist(), semiaxes=np.round([major,minor],4).tolist(),
                             clockwise_degrees=round(float(np.rad2deg(angle)),4),
                             orientation_sin2=round(float(np.sin(2*angle)),6),
                             orientation_cos2=round(float(np.cos(2*angle)),6),
                             aspect_ratio=round(float(major/minor),5),
                             apparent_area_px2=round(float(np.pi*major*minor),3)),
                judgement=dict(subject_extracts=len(votes), agreeing_extracts=len(good),
                          median_pairwise_outline_iou=round(float(np.median(ious)),5),
                          median_centre_spread_px=round(float(np.median(spread)),4)))
    return result,len(votes),""


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    args=parser.parse_args()
    base=DEST/"rgb_geometry"
    for folder in ("masks","review"):
        (base/folder).mkdir(parents=True,exist_ok=True)
    checksum=CATALOG/"JVH_vortices.json"
    with checksum.open("rb") as file:
        if hashlib.file_digest(file,"md5").hexdigest()!="00cd49280fde93414cf815f35a36b9db":
            raise ValueError("JVH catalogue digest differs")
    catalogue=json.loads(checksum.read_bytes())
    original=scene_records(ORIGINALS)
    out=[]
    tasks=Counter()
    evidence=[]
    family=Counter()
    for ii,record in enumerate(original):
        if ii and ii%2500==0:
            print("RGB verified",ii,"of",len(original),dict(tasks),flush=True)
        with Image.open(ORIGINALS/record["score_mask"]) as img:
            mask=np.asarray(img).astype(bool).copy()
        shapes=[]
        withheld=[]
        for old in record["objects"]:
            item, control_count, reason=direct_controls(catalogue[old["catalogue_id"]],record,old)
            if item is not None:
                p=np.array(item["polygon"])
                full=(p>=1).all() and (p<383).all()
                roi=poly_mask(p,384,384)
                coverage=float(mask[roi].mean()) if roi.any() else 0
                x,y=np.rint(item["ellipse"]["center_xy"]).astype(int)
                if not full or not mask[y,x] or coverage<.95:
                    item,reason=None,"subject_outline_not_fully_supported"
            tasks[reason or "accepted_original_subject_geometry"]+=1
            if item is None:
                withheld.append(np.asarray(old["polygon"]))
            else:
                item["pixel_coverage"]=round(coverage,6)
                shapes.append(item)
            evidence.append(dict(scene_id=record["id"],split=record["split"],orbit=record["orbit"],
                                 catalogue_id=old["catalogue_id"],status=reason or "accepted",
                                 subject_extracts=control_count))
        if record["objects"] and not shapes:
            family[record["split"]+"/withheld_positive_scene"]+=1
            continue
        for outline in withheld:
            mask &= ~poly_mask(outline,384,384)
        for obj in shapes:
            p=np.asarray(obj["polygon"])
            support=poly_mask(p,384,384)
            if float(mask[support].mean())<.95:
                family[record["split"]+"/withheld_conflicting_scene"]+=1
                break
        else:
            filtered_path=f"masks/{record['id']}.png"
            Image.fromarray(mask).save(base/filtered_path)
            image=ORIGINALS/record["image"]
            if not image.is_file():
                raise FileNotFoundError(image)
            out.append(dict(record, image=os.path.relpath(image,base), score_mask=filtered_path, objects=shapes))
            family[record["split"]+"/"+record["kind"]]+=1
    with (base/"manifest.jsonl").open("w",encoding="utf-8") as file:
        for record in out:
            file.write(json.dumps(record,separators=(",",":"),allow_nan=False)+"\n")
    with (base/"annotation_checks.csv").open("w",encoding="utf-8",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(evidence[0]))
        writer.writeheader()
        writer.writerows(evidence)
    split_report={}
    for split in ("train","validation","test"):
        cohort=[r for r in out if r["split"]==split]
        split_report[split]=dict(scenes=len(cohort), backgrounds=sum(not r["objects"] for r in cohort),
                            ellipses=sum(len(r["objects"]) for r in cohort),
                            distinct_catalogue_ids=len({v["catalogue_id"] for r in cohort for v in r["objects"]}),
                            orbits=sorted({r["orbit"] for r in cohort}))
        render(base,cohort,split)
    orbit_sets=[set(s["orbits"]) for s in split_report.values()]
    if any(a&b for i,a in enumerate(orbit_sets) for b in orbit_sets[i+1:]):
        raise ValueError("Flyby overlap across splits")
    json_write(base/"summary.json",dict(splits=split_report, label_checks=tasks,scene_dispositions=family))
    print(split_report,flush=True)


def render(base,cohort,split):
    selected=[]
    for group in ([r for r in cohort if r["objects"]], [r for r in cohort if not r["objects"]]):
        group.sort(key=lambda r:(r["orbit"],r["id"]))
        if group:
            selected.extend(group[i] for i in np.linspace(0,len(group)-1,min(len(group),16),dtype=int))
    sheet=Image.new("RGB",(4*196,214*((len(selected)+3)//4)),"white")
    draw=ImageDraw.Draw(sheet)
    for i,record in enumerate(selected):
        with Image.open(base/record["image"]) as f:
            img=draw_labels(f.convert("RGB"),record["objects"]).resize((192,192))
        x,y=i%4*196,i//4*214
        sheet.paste(img,(x,y))
        draw.text((x+1,y+194),f'{record["id"]}  PJ{record["orbit"]}  {len(record["objects"])} ellipses',fill="black")
    sheet.save(base/"review"/f"{split}.png")


if __name__=="__main__":
    main()
