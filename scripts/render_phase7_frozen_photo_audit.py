"""Render independently sampled source photos and the complete small paired review."""
from contextlib import ExitStack
from collections import defaultdict
import csv
import hashlib
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from audit_phase7_frozen_training_data import OUT, Release, path


def order(rows):
    return sorted(rows,key=lambda r:hashlib.sha256(str(r.get("id",r.get("patch_path"))).encode()).hexdigest())


def visible(raw, mask):
    result=np.empty((128,128,3),dtype=np.uint8)
    for i,channel in enumerate(raw):
        good=mask[i]
        if good.any():
            lo,hi=np.percentile(channel[good],(2,98))
            result[:,:,i]=np.clip((channel-lo)/max(1.,hi-lo)*255,0,255).astype(np.uint8)
        else:
            result[:,:,i]=0
    result[~mask.all(0)]=(48,56,66)
    return Image.fromarray(result)


def gray(value,mask,scale=None,estimates=None):
    if scale is None:
        lo,hi=np.percentile(value[mask],(2,98))
        scale=float(lo),float(hi)
    lo,hi=scale
    result=np.repeat((np.clip((value-lo)/max(1.,hi-lo)*255,0,255).astype(np.uint8))[:,:,None],3,axis=2)
    result[~mask]=(48,56,66)
    if estimates is not None:
        result[estimates]=(0.70*result[estimates]+0.30*np.array([0,228,235])).astype(np.uint8)
    return Image.fromarray(result),scale


def overlay(image,row,scored=None):
    d=ImageDraw.Draw(image)
    ratio=image.width/row.get("width",128)
    if row.get("score_box_xyxy"):
        d.rectangle((np.array(row["score_box_xyxy"])*ratio).tolist(),outline="#fbffff",width=1)
    for obj in row.get("objects",[]):
        p=[tuple(x) for x in np.asarray(obj["polygon"])*ratio]
        d.line(p+p[:1],fill="#ffe74c",width=2)
    return image


def tile_sheet(cards, outfile, panels, col, tile, title, labels=None):
    row_count=(len(cards)+col-1)//col
    tile_width=panels*(tile+2)+8
    width=max(550,col*tile_width+8)
    sheet=Image.new("RGB",(width,row_count*(tile+19)+45),"#161e28")
    draw=ImageDraw.Draw(sheet)
    draw.text((8,5),title,fill="white")
    if labels:
        for i in range(col):
            for j,label in enumerate(labels):
                draw.text((8+i*tile_width+j*(tile+2),23),label,fill="#e1e3e5")
    for idx,(images,label) in enumerate(cards):
        x,y=8+(idx%col)*tile_width,42+(idx//col)*(tile+19)
        for j,image in enumerate(images):
            im=image.resize((tile,tile),Image.Resampling.BICUBIC)
            sheet.paste(im,(x+j*(tile+2),y))
        draw.text((x,y+tile+1),label,fill="white")
    sheet.save(outfile)


def make_set(name, cases, writer, visual, labels=None):
    folder=OUT/name
    folder.mkdir(exist_ok=True,parents=True)
    pixels, cols, per, panels=visual
    for start in range(0,len(cases),per):
        block=cases[start:start+per]
        cards=[writer(x) for x in block]
        marker=start//per
        filename=f"{marker+1:02d}.png"
        tile_sheet(cards,folder/filename,panels,cols,pixels,name.replace("_"," ").title(),labels)
        for x in block:
            r=sample_identity(x)
            recorded.append(dict(dataset=name,sheet=f"{name}/{filename}",**r))


def sample_identity(x):
    return dict(id=str(x.get("id",x.get("patch_path",""))),split=x.get("split","review"),orbit=x.get("orbit",""))


def rgb_choices(rows, precise):
    by=defaultdict(list)
    for row in rows:
        by[row["orbit"]].append(row)
    result=[]
    for orbit,group in sorted(by.items()):
        pos=order([r for r in group if r["objects"]])
        neg=order([r for r in group if not r["objects"]])
        if precise:
            difficult=sorted(pos,key=lambda r:min(o["uncertainty"]["median_iou"] for o in r["objects"]))
            tiny=sorted(pos,key=lambda r:min(o["ellipse"]["semiaxes"][1] for o in r["objects"]))
            result.extend({r["id"]:r for r in (pos[:2]+difficult[:1]+tiny[:1])}.values())
        else:
            result.extend(pos[:3]+neg[:1])
    return result


def main():
    global recorded
    recorded=[]
    with ExitStack() as stack:
        z=Release(stack)
        for cohort,precise in (("rgb_geometry",False),("rgb_precise_consensus",True)):
            r=z.lines(cohort+"/manifest.jsonl")
            chosen=rgb_choices(r,precise)
            def card(row):
                with Image.open(BytesIO(z.read(path(cohort,row["image"])))) as f:
                    im=f.convert("RGB").resize((192,192),Image.Resampling.BICUBIC)
                overlay(im,row)
                text=f'PJ{row["orbit"]} {row["id"]} {row["split"][:3]} {len(row["objects"])} ell.'
                return (im,),text
            make_set(cohort,chosen,card,(176,5,20,1),("Yellow = reviewed source ellipse",))
        cohort="paired_precision"
        groups=z.lines(cohort+"/manifest.jsonl")
        states={r["id"]:r for r in z.lines("gap_data/detector_natural/manifest.jsonl")}
        stress={r["id"]:r for r in z.lines("gap_data/detector_hidden_strip/manifest.jsonl")}
        groups=sorted(groups,key=lambda r: (("train","validation","test").index(r["split"]),r["orbit"],r["id"]))
        def paired(row):
            a=z.tensor(path("gap_data/detector_natural",states[row["id"]]["tensor"]))
            b=z.tensor(path("gap_data/detector_hidden_strip",stress[row["id"]]["tensor"]))
            rgb=visible(a["observed"][1:],a["band_valid_mask"][1:])
            methane,scale=gray(a["observed"][0],a["band_valid_mask"][0])
            stripped, _=gray(b["methane_completed"],b["band_valid_mask"][0]|b["methane_estimated_mask"],scale,
                            b["methane_estimated_mask"])
            images=tuple(overlay(x.resize((170,170)),row) for x in (rgb,methane,stripped))
            text=f'{row["id"]} PJ{row["orbit"]} {row["split"]} {"outline" if row["objects"] else "background"}'
            return images,text
        make_set("paired_all_regions",groups,paired,(150,2,10,3),("Measured RGB","Measured methane","Hidden strip fill (cyan)"))
        old=z.lines("paired_geometry/manifest.jsonl")
        original={r["id"]:r for r in groups}
        changed=[r for r in old if r["id"] not in original or r["objects"]!=original[r["id"]]["objects"]]
        def old_pair(row):
            a=z.tensor(path("paired_geometry",row["tensor"]))
            mask=a["input_valid_mask"]
            im=visible(a["observed"][1:],np.broadcast_to(mask,(3,128,128)))
            m,_=gray(a["observed"][0],mask)
            return tuple(overlay(x.resize((170,170)),row) for x in (im,m)),f'{row["id"]} PJ{row["orbit"]} {row["split"]}'
        make_set("original_paired_changed_outlines",changed,old_pair,(126,3,15,2),("Measured RGB","Measured methane"))
        base="rgb_to_methane"
        data=z.rows(base+"/manifest.csv")
        for r in data:r["id"]=Path(r["patch_path"]).stem
        recon=sorted([r for r in data if r["split"]=="test"],key=lambda r:(int(r["orbit"]),r["patch_path"]))
        train=order([r for r in data if r["split"]=="train"])[:18]
        val=order([r for r in data if r["split"]=="validation"])[:10]
        def rgb_to_methane(row):
            a=z.tensor(base+"/"+row["patch_path"])
            raw=a["observed"]; mask=a["valid_mask"].astype(bool)
            measured=(raw[1:]>0)&(raw[1:]<30000)&np.isfinite(raw[1:])
            rgb=visible(raw[1:],measured)
            meth,_=gray(raw[0],mask)
            label=f'{row["split"][:3]} PJ{row["orbit"]} {row["id"][-17:]} {int(mask.sum())} pixels'
            return (rgb,meth),label
        make_set("rgb_to_methane_test_all",recon,rgb_to_methane,(116,4,24,2),("RGB input","Methane target"))
        make_set("rgb_to_methane_train_val",train+val,rgb_to_methane,(116,4,24,2),("RGB input","Methane target"))

        g=z.lines("gap_data/manifest.jsonl")
        test=sorted((r for r in g if r["split"]=="test"),key=lambda r:(r["orbit"],r["id"]))
        others=order([r for r in g if r["split"]=="train"])[:15]+order([r for r in g if r["split"]=="validation"])[:15]
        def gap(row):
            a=z.tensor("gap_data/"+row["tensor"])
            e=z.tensor("gap_data/estimates/"+row["id"]+".npz")
            raw=a["raw_observed"]; valid=a["band_valid_mask"]
            rgb=visible(raw[1:],valid[1:])
            before,scale=gray(raw[0],valid[0])
            made=e["methane_estimated_mask"]
            fill,_=gray(e["methane_completed"],valid[0]|made,scale,made)
            return (rgb,before,fill),f'{row["id"]} PJ{row["orbit"]} {row["split"][:3]} {int(made.sum())} est.'
        make_set("gap_test_all",test,gap,(108,3,18,3),("RGB","Measured methane","Filled (cyan)"))
        make_set("gap_train_val",others,gap,(108,3,18,3),("RGB","Measured methane","Filled (cyan)"))
        real=z.rows("gap_data/genuine_gap_examples.csv")
        def real_case(row):
            a=z.tensor("gap_data/"+row["tensor"])
            e=z.tensor("gap_data/"+row["estimates"])
            raw=a["raw_observed"]; valid=a["band_valid_mask"]
            rgb=visible(raw[1:],valid[1:]); before,scale=gray(raw[0],valid[0])
            m=e["methane_estimated_mask"]
            after,_=gray(e["methane_completed"],valid[0]|m,scale,m)
            return (rgb,before,after),f'PJ{row["orbit"]} {row["id"][-11:]} {int(m.sum())} true-gap estimates'
        make_set("genuine_gaps_all",real,real_case,(150,2,6,3),("RGB","Measured methane","Filled (cyan)"))
    with (OUT/"visual_sample_index.csv").open("w",newline="",encoding="utf-8") as file:
        w=csv.DictWriter(file,fieldnames=("dataset","sheet","id","split","orbit"))
        w.writeheader();w.writerows(recorded)
    print("Rendered",len(recorded),"photo review entries.",flush=True)


if __name__=="__main__":
    main()
