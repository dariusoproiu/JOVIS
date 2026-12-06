"""Make one visual card per unique source RGB using the released annotations."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path

from PIL import Image,ImageDraw

from scan_phase7_clean_photos import scene_records, write_rows
from render_phase7_frozen_photo_audit import tile_sheet


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--scan",type=Path)
    parser.add_argument("--workers",type=int,default=5)
    parser.add_argument("--priority",action="store_true")
    parser.add_argument("--projected-priority",type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    base=args.source/"rgb_geometry"
    records=scene_records(base/"manifest.jsonl")
    precise={r["id"]:r["objects"] for r in scene_records(args.source/"rgb_precise_consensus/manifest.jsonl")}
    if args.priority:
        with args.scan.open(encoding="utf-8-sig",newline="") as file:
            scan={int(row["id"]):row for row in csv.DictReader(file)}
        prioritized={}
        orbital=defaultdict(list)
        for row in records:
            orbital[int(row["orbit"])].append(row)
        for orbit,group in sorted(orbital.items()):
            for row in sorted(group,key=lambda row:float(scan[row["id"]]["seam_score"]),reverse=True)[:14]:
                prioritized[row["id"]]=row
        for row in sorted(records,key=lambda row:float(scan[row["id"]]["high_clip_fraction"]),reverse=True)[:90]:
            prioritized[row["id"]]=row
        id_focus=(77289857,77290099,77291174)
        for row in records:
            if min(abs(row["id"]-i) for i in id_focus) <= 16:
                prioritized[row["id"]]=row
        records=list(prioritized.values())
    elif args.projected_priority:
        with args.projected_priority.open(encoding="utf-8-sig",newline="") as file:
            scan={int(row["id"]):row for row in csv.DictReader(file)}
        per_orbit=defaultdict(list)
        for row in records:
            if row["id"] in scan:
                per_orbit[row["orbit"]].append(row)
        records=[]
        for orbit,group in sorted(per_orbit.items()):
            by_risk=sorted(group,key=lambda row:float(scan[row["id"]]["wide_seam_score"]),reverse=True)
            records.extend(by_risk[:12])
    else:
        records.sort(key=lambda r:(r["orbit"],r["id"]))
    blocks=[records[start:start+30] for start in range(0,len(records),30)]
    def render(job):
        i,group=job
        cards=[]
        indexed=[]
        for row in group:
            with Image.open(base/row["image"]) as image:
                photo=image.convert("RGB").resize((140,140),Image.Resampling.LANCZOS)
            painter=ImageDraw.Draw(photo)
            ratio=140/row["width"]
            for obj in row["objects"]:
                poly=[(x*ratio,y*ratio) for x,y in obj["polygon"]]
                painter.line(poly+poly[:1],fill="#ffe047",width=1)
            for obj in precise.get(row["id"],[]):
                poly=[(x*ratio,y*ratio) for x,y in obj["polygon"]][::3]
                for x,y in poly:
                    painter.point((x,y),fill="#37e6ff")
            name=f'{row["id"]} PJ{row["orbit"]} {row["split"][:3]}'
            cards.append(((photo,),name))
            indexed.append(dict(id=row["id"],orbit=row["orbit"],split=row["split"],sheet=f"{i:04d}.png",
                                full_rgb_labels=len(row["objects"]),precise_labels=len(precise.get(row["id"],[]))))
        tile_sheet(cards,args.output/f"{i:04d}.png",1,6,140,"JOVIS RGB. Gold is the original ellipse. Cyan dots are the higher-agreement ellipse.")
        return indexed
    output=[]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i,index in enumerate(pool.map(render,enumerate(blocks,1)),1):
            output.extend(index)
            if i%50==0:
                print("Rendered RGB sheets",i,flush=True)
    write_rows(args.output/"index.csv",output)
    print("Quality control photos",len(output),"sheets",len(blocks),flush=True)


if __name__=="__main__":
    main()


