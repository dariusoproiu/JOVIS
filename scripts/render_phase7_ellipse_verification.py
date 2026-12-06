from collections import Counter
import csv
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
sys.path.insert(0,"scripts")
from build_phase7_paired import coordinates
from phase7_geometry import Catalogue, RELEASE, SOURCES, degrees_per_pixel, longitude_delta, rows, rgb_preview
from train_phase7_detector import scene_records
from functools import lru_cache

datasets=(RELEASE/"detection_paired", RELEASE.parent/"phase7_followup/detection_wide")
reference=RELEASE/"detection_rgb"
out=SOURCES/"ellipse_visual_review"
out.mkdir(exist_ok=True)
originals={r["id"]:r for r in scene_records(reference)}
linked={idx:subjects for batch in Catalogue().by_orbit.values() for idx,_,subjects,_ in batch}
@lru_cache(maxsize=100)
def receipt(source,pair):
    return {r["file"]:r for r in rows(SOURCES/source/"receipts"/f"{pair}.csv")}
@lru_cache(maxsize=128)
def photo(subject):
    with Image.open(reference/originals[subject]["image"]) as image:
        return np.asarray(image.convert("RGB"),dtype=np.float32)
font=ImageFont.truetype("C:/Windows/Fonts/consola.ttf",14)
entries=[]
tiles=[]
for dataset, scene in [(dataset, scene) for dataset in datasets for scene in scene_records(dataset)]:
    if not scene["objects"]:
        continue
    file=Path(scene["tensor"]).name
    rec=receipt(scene["source"],scene["pair"])[file]
    lon,lat,_=coordinates(rec,scene["source"])
    with np.load(dataset/scene["tensor"]) as packaged:
        observed=packaged["observed"][1:]
        valid=packaged["input_valid_mask"]
    display=rgb_preview(observed,((observed>0)&(observed<30000)).all(axis=0))
    for obj in scene["objects"]:
        cat=obj["catalogue_id"]
        anchor=np.mean(obj["polygon"],axis=0)
        gx,gy=np.clip(np.rint(anchor).astype(int),0,127)
        subjects=[]
        for sid in sorted(linked[cat] & originals.keys()):
            p=originals[sid]
            dx,dy=degrees_per_pixel(p["latitude"])
            x=192-longitude_delta(lon,p["longitude_west"])/dx
            y=192-(lat-p["latitude"])/dy
            inside=(x>=2)&(x<382)&(y>=2)&(y<382)
            if inside[gy,gx]:
                subjects.append((np.count_nonzero(inside&valid),sid,y,x))
        row=dict(index=len(entries)+1,dataset=dataset.name,scene=scene["id"],split=scene["split"],orbit=scene["orbit"],catalogue_id=cat,
                 reference_subject="",sheet=f"ellipses_{len(entries)//9:02}.png")
        points=[tuple(p) for p in obj["polygon"]]
        dark="#ffd800"
        local=display.copy()
        ImageDraw.Draw(local).line(points+[points[0]],fill=dark,width=1)
        mapped=Image.new("RGB",(128,128),"#343b46")
        if subjects:
            _,sid,y,x=max(subjects,key=lambda c:c[0])
            pixels=photo(sid)
            warp=np.stack([ndimage.map_coordinates(pixels[:,:,k],[y,x],order=1,mode="constant",cval=52,prefilter=False)
                           for k in range(3)],axis=2)
            mapped=Image.fromarray(np.uint8(warp))
            ImageDraw.Draw(mapped).line(points+[points[0]],fill=dark,width=1)
            row["reference_subject"]=sid
        entries.append(row)
        tiles.append((display, local,mapped))
for start in range(0,len(entries),9):
    batch=entries[start:start+9]
    scene=Image.new("RGB",(3*397,163*((len(batch)+2)//3)),"#fafafa")
    draw=ImageDraw.Draw(scene)
    for i,rec in enumerate(batch):
        x,y=(i%3)*397,(i//3)*163
        for c,panel in enumerate(tiles[start+i]):
            scene.paste(panel,(x+130*c,y))
        draw.text((x+1,y+129),f'{rec["index"]:02} {rec["scene"]} PJ{rec["orbit"]} JVH {rec["catalogue_id"]}',font=font,fill="#111")
        draw.text((x+1,y+146),"RGB / ellipse on RGB / mapped reference",font=font,fill="#333")
    scene.save(out/batch[0]["sheet"])
with (out/"items.csv").open("w",encoding="utf-8",newline="") as stream:
    writer=csv.DictWriter(stream,fieldnames=list(entries[0]))
    writer.writeheader()
    writer.writerows(entries)
print(len(entries),len({r["scene"] for r in entries}),Counter(r["split"] for r in entries), sum(bool(r["reference_subject"]) for r in entries),flush=True)
