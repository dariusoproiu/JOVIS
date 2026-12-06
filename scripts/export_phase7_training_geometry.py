"""Export model-neutral ellipse targets and a deduplicated shape table."""
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
from phase7_geometry import CROP_SCALE,CATALOG,SOURCES
from train_phase7_detector import scene_records

ROOT=SOURCES/"training_ready_2026-12-05"


def write(path,values):
    with path.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(values[0]))
        writer.writeheader()
        writer.writerows(values)


def coco_export(base,records):
    annotations=[]
    images=[]
    index=1
    for scene_number,record in enumerate(records,1):
        pair=record.get("pair")
        # Paired tensors store four measured channels and the masks. RGB file paths
        # are made portable with the corresponding archive tree.
        file=(record["tensor"] if pair else f'images/{Path(record["image"]).name}')
        images.append(dict(id=scene_number,file_name=file,jovis_id=record["id"],height=record.get("height",128),
                           width=record.get("width",128),orbit=record["orbit"],source_pair=pair,
                           score_mask=("score_mask" if pair else record["score_mask"])))
        for obj in record["objects"]:
            x0,y0,x1,y1=obj["box_xyxy"]
            points=np.asarray(obj["polygon"])
            area=abs(np.dot(points[:,0],np.roll(points[:,1],1))-np.dot(points[:,1],np.roll(points[:,0],1)))*.5
            annotations.append(dict(id=index,image_id=scene_number,category_id=1,
                                segmentation=[points.reshape(-1).tolist()],bbox=[x0,y0,x1-x0,y1-y0],
                                area=float(area),iscrowd=0,ellipse=obj["ellipse"],catalogue_id=obj["catalogue_id"],
                                label_origin=obj["label_origin"]))
            index+=1
    return dict(info=dict(description="JVH original-subject ellipses and directly annotated JunoCam paired shapes.",
                          score_mask_required=True),
                categories=[dict(id=1,name="vortex")],images=images,annotations=annotations)


def main():
    cat=json.loads((CATALOG/"JVH_vortices.json").read_bytes())
    original=[]
    paired=[]
    for field in ("rgb_geometry","paired_geometry_expanded"):
        base=ROOT/field
        records=scene_records(base)
        for split in ("train","validation","test"):
            selected=[r for r in records if r["split"]==split]
            (base/f"instances_{split}.json").write_text(json.dumps(coco_export(base,selected),
                        separators=(",",":"),allow_nan=False),encoding="utf-8")
        for r in records:
            for obj in r["objects"]:
                ellipse=obj["ellipse"]
                cid=obj["catalogue_id"]
                info=cat[cid] if cid is not None else {}
                scale=CROP_SCALE/1000 if cid is not None else r["provenance"]["nominal_km_per_px"]
                a,b=ellipse["semiaxes"]
                data=dict(scene_id=r["id"],split=r["split"],flyby=r["orbit"],catalogue_id=cid,
                    centre_x_px=ellipse["center_xy"][0],centre_y_px=ellipse["center_xy"][1],
                    major_semiaxis_px=a,minor_semiaxis_px=b,clockwise_degrees=ellipse["clockwise_degrees"],
                    aspect_ratio=ellipse["aspect_ratio"],area_px2=ellipse["apparent_area_px2"],
                    orientation_defined_for_summary=ellipse["aspect_ratio"]>=1.15,
                    nominal_scale_km_per_px=round(scale,4),major_diameter_km=round(2*a*scale,2),
                    minor_diameter_km=round(2*b*scale,2),apparent_ellipse_area_km2=round(np.pi*a*b*scale**2,2),
                    planetographic_latitude=info.get("lat",r.get("provenance",{}).get("centre_planetographic_latitude")),
                    colour=info.get("color",""),label_origin=obj["label_origin"],
                    pixel_coverage=obj["pixel_coverage"],
                    original_subject_median_iou=obj.get("judgement",{}).get("median_pairwise_outline_iou"),
                    original_subject_agreement=obj.get("judgement",{}).get("agreeing_extracts"))
                (original if cid is not None else paired).append(data)
    owners={}
    for item in original:
        i=item["catalogue_id"]
        best=owners.setdefault(i,item)
        compare=lambda r:(r["original_subject_agreement"],r["original_subject_median_iou"],r["pixel_coverage"])
        if compare(item)>compare(best):
            owners[i]=item
    orig_unique=[owners[i] for i in sorted(owners)]
    write(ROOT/"rgb_ellipse_observations.csv",original)
    write(ROOT/"rgb_unique_catalogue_geometry.csv",orig_unique)
    write(ROOT/"paired_manual_geometry.csv",paired)
    summaries={}
    for key,group in (("rgb_catalogue_instances",orig_unique),("paired_manual_instances",paired)):
        def tertiles(key):
            return [round(float(x),3) for x in np.percentile([r[key] for r in group],[25,50,75])]
        summaries[key]=dict(instances=len(group),flybys=len({r["flyby"] for r in group}),
                            aspect_ratio_q25_median_q75=tertiles("aspect_ratio"),
                            major_diameter_km_q25_median_q75=tertiles("major_diameter_km"))
    (ROOT/"morphology_summary.json").write_text(json.dumps(summaries,indent=2),encoding="utf-8")
    print(summaries,flush=True)


if __name__=="__main__":
    main()
