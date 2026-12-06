"""Recenter later-flyby raw JunoCam pairs around visually observed vortex candidates."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image,ImageDraw

from phase7_geometry import SOURCES,ROOT,rows,csv_write,json_write,radiance_quality,rgb_preview
from build_phase7_paired import coordinates
from screen_junocam_mission import init,native_observation
from screen_phase7_native_scenes import assess,slopes
from review_phase7_paired_expansion import local_polygon,mask_coverage

AUDIT=ROOT/"data/phase7_clean_2026-12-06/paired_later_flyby_review"
MISSION=SOURCES/"mission_search"
DEST=SOURCES/"paired_later_targeted_dec06"
TARGETS=[
    ("L001",70,53,10,8,7),("L004",18,69,11,8,10),
    ("L005",30,73,11,9,9),("L005",64,68,10,7,93),
    ("L005",93,40,17,13,9),("L005",107,76,15,12,87),
    ("L006",106,35,22,17,22),("L007",88,61,14,12,7),
    ("L007",94,12,11,10,7),("L009",104,73,19,15,2),
    ("L012",83,47,18,14,93),("L015",110,37,13,9,2),
    ("L016",68,51,11,8,18),
]


def attempt(job):
    rank,source,source_ellipse,options=job
    target=source_ellipse[0]
    x,y,a,b,angle=source_ellipse[1:]
    sx,sy=float(source["degree_x"]),float(source["degree_y"])
    el=local_polygon(x,y,a,b,math.radians(angle))
    coords=np.stack((float(source["longitude_west"])-(el[:,0]-64)*sx,float(source["latitude"])-(el[:,1]-64)*sy),axis=1)
    cl=float(source["longitude_west"])-(x-64)*sx
    ct=float(source["latitude"])-(y-64)*sy
    initial=float(source["scale_km"])
    counts=Counter()
    passing=[]
    for r in options:
        m=native_observation(r["methane"])
        rgb=native_observation(r["rgb"])
        for scale in (initial,initial*.75,initial*.5):
            for dx,dy in ((0,0),(-20,-20),(-20,0),(-20,20),(0,-20),(0,20),(20,-20),(20,0),(20,20)):
                east,ns=slopes(math.radians(ct),scale)
                lng,lat=cl+math.degrees(dx*east),ct+math.degrees(dy*ns)
                status,parts,shift,support=assess(rgb,m,math.radians(lat),math.radians(lng),scale)
                counts[status]+=1
                if not parts:
                    continue
                raw,mask,frames,aligned=parts
                noise,core=radiance_quality(raw[0],mask)
                if noise>.18 or core<.65:
                    counts["noise_or_fragmented"]+=1
                    continue
                px,py=np.rad2deg(slopes(math.radians(lat),scale))
                projected=np.stack((64-((coords[:,0]-lng+180)%360-180)/px,64-(coords[:,1]-lat)/py),axis=1)
                area,rim=mask_coverage(mask,projected)
                (xx,yy),(aa,bb),rot=cv2.fitEllipse(projected.astype(np.float32))
                if bb>aa:
                    aa,bb=bb,aa
                    rot+=90
                if not (4<=bb/2<=aa/2 and 0<=round(xx)<128 and 0<=round(yy)<128 and mask[round(yy),round(xx)] and area>=.95 and rim>=.80):
                    counts["ellipse_incomplete"]+=1
                    continue
                candidate=dict(id=f"E{rank:03d}",orbit=r["orbit"],source_split="test",method="native_recentered",score=1.,
                    pair=r["methane"]+"__"+r["rgb"],cohort=DEST.name,x=xx,y=yy,a=aa/2,b=bb/2,angle=rot%180,
                    area=area,rim=rim,longitude=cl,latitude=ct,radius=a*sy,
                    gap_seconds=r["gap_seconds"],degree_x=px,degree_y=py,source_lat=lat,source_lon=lng,source_scale=scale,
                    dx=shift[0],dy=shift[1],aligned_quadrants=len(support),initial_review=target)
                passing.append((area,rim,-float(r["gap_seconds"]),candidate,raw,mask,frames,aligned))
    print(target,rank,len(passing),dict(counts),flush=True)
    if not passing:
        return None,dict(counts)
    area,rim,_,r,raw,mask,frames,aligned=max(passing,key=lambda t:t[:3])
    return (r,raw,mask,frames,aligned),dict(counts)


def main():
    DEST.mkdir(exist_ok=False)
    (DEST/"windows").mkdir()
    inventory={r["pid"]:r for r in rows(MISSION/"images_new.csv") if r["status"]=="verified"}
    init(inventory)
    living={r["id"]:r for r in rows(AUDIT/"index.csv")}
    pairs=rows(MISSION/"footprint_pairs_new.csv")
    work=[]
    for i,coords in enumerate(TARGETS,1):
        p=living[coords[0]]
        options=[r for r in pairs if r["orbit"]==p["orbit"] and float(r["gap_seconds"])<=180
                 and r["methane"] in inventory and r["rgb"] in inventory
                 and any(x in p["pair"].split("__") for x in (r["methane"],r["rgb"]))]
        work.append((i,p,coords,options))
    results=[]
    totals=Counter()
    with ThreadPoolExecutor(5) as pool:
        for record,counter in pool.map(attempt,work):
            totals.update(counter)
            if record is None:
                continue
            row,raw,mask,frames,aligned=record
            key=f'{row["pair"]}_{row["id"]}.npz'
            np.savez_compressed(DEST/"windows"/key,observed=raw,valid_mask=mask,source_frames=frames,aligned_quadrants=aligned)
            row["path"]=(DEST/"windows"/key).relative_to(SOURCES).as_posix()
            rgb=rgb_preview(raw[1:],((raw[1:]>0)&(raw[1:]<30000)).all(axis=0))
            over=Image.composite(rgb,Image.blend(rgb,Image.new("RGB",rgb.size,"magenta"),.5),Image.fromarray(mask.astype(np.uint8)*255))
            methane=rgb_preview(np.repeat(raw[:1],3,axis=0),mask)
            points=local_polygon(row["x"],row["y"],row["a"],row["b"],math.radians(row["angle"]))
            art=Image.new("RGB",(778,281),"#182333")
            for j,image in enumerate((rgb,over,methane)):
                image=image.resize((256,256),Image.Resampling.NEAREST)
                if j:
                    trace=[tuple(2*x) for x in points]
                    ImageDraw.Draw(image).line(trace+[trace[0]],fill="yellow",width=2)
                art.paste(image,(260*j,0))
            ImageDraw.Draw(art).text((3,262),f'{row["id"]} PJ{row["orbit"]} area {row["area"]:.2%} rim {row["rim"]:.2%}',fill="white")
            art.save(AUDIT/f'{row["id"]}.png')
            results.append(row)
    if results:
        csv_write(AUDIT/"recentered_candidates.csv",results)
    json_write(AUDIT/"recentered_summary.json",dict(targets=len(work),results=len(results),checks=dict(totals)))
    print("Later flyby recenter candidates",len(results),dict(totals),flush=True)


if __name__=="__main__":
    main()

