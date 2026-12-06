"""Find independent near-time vortex candidates across all registered local windows."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import math

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
import torch

from build_phase7_gap_methane import source_receipts
from build_phase7_paired import coordinates
from phase7_geometry import Catalogue, SOURCES, csv_write, json_write, longitude_delta, poly_mask, radiance_quality, rgb_preview, rows
from train_phase7_detector import scene_records
from train_phase7_ellipse_detector import EllipseDetector

ANGLE = np.linspace(0, 2*np.pi, 64, endpoint=False)
EXTERNAL = {47, 49, 50, 52, 53, 54, 64}


def signed_distance(lon,lat,other_lon,other_lat):
    dx = longitude_delta(lon,other_lon)*np.cos(np.deg2rad((lat+other_lat)/2))
    return float(np.hypot(dx,lat-other_lat))


def mask_coverage(valid,points):
    px=np.rint(points).astype(int)
    if (px<1).any() or (px>126).any():
        return 0.,0.
    local=poly_mask(points,128,128)
    return float(valid[local].mean()),float(valid[px[:,1],px[:,0]].mean())


def local_polygon(x,y,a,b,angle):
    ac,bs=a*np.cos(ANGLE),b*np.sin(ANGLE)
    c,s=np.cos(angle),np.sin(angle)
    return np.column_stack((x+ac*c-bs*s,y+ac*s+bs*c))


def infer(model, work, result):
    inputs=[]
    for _,_,_,visible,_,mask in work:
        bands=np.log1p(np.clip(visible,0,30000))/np.log1p(30000)
        low,high=np.percentile(bands[:,mask],(2,98),axis=1)
        bands=((bands-low[:,None,None])/np.maximum(high-low,.03)[:,None,None]).clip(0,1)
        bands[:,~mask]=0
        inputs.append(np.concatenate([bands,np.zeros_like(bands[:1])]))
    with torch.inference_mode():
        heat,box,shape=model(torch.from_numpy(np.stack(inputs)).float())
        heat=heat.sigmoid().numpy()
        box=box.numpy()
        sizes=model.shape_values(shape).numpy()
    for (cohort,path,record,_,valid,_),scores,offset,scale in zip(work,heat,box,sizes):
        peaks=scores==ndi.maximum_filter(scores,3)
        lon,lat,_=coordinates(record,cohort)
        for iy,ix in np.argwhere(peaks&(scores>.22)):
            x,y=4*(np.array([ix,iy])+offset[:2,iy,ix])
            a,b=4*np.expm1(scale[:2,iy,ix])
            theta=float(np.arctan2(*scale[2:,iy,ix])/2)
            if not (8<x<120 and 8<y<120 and 4<=b<=a<=46 and valid[round(float(y)),round(float(x))]):
                continue
            polygon=local_polygon(x,y,a,b,theta)
            area,rim=mask_coverage(valid,polygon)
            if area<.91 or rim<.72:
                continue
            result.append(make_row(cohort,path,record,lon,lat,x,y,a,b,theta,area,rim,float(scores[iy,ix]),"model"))


def make_row(cohort,path,record,lon,lat,x,y,a,b,theta,area,rim,score,method):
    cx,cy=round(float(x)),round(float(y))
    return dict(orbit=int(record["orbit"]),source_split=record["split"],pair=record["pair"],
                path=path.relative_to(SOURCES).as_posix(),cohort=cohort,method=method,score=round(score,5),
                x=round(float(x),3),y=round(float(y),3),a=round(float(a),3),b=round(float(b),3),
                angle=round(math.degrees(theta)%180,2),area=round(area,5),rim=round(rim,5),
                longitude=float(lon[cy,cx]),latitude=float(lat[cy,cx]),
                radius=abs(float(lat[min(cy+10,127),cx]-lat[cy,cx]))*float(a)/10)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=False)
    frozen=SOURCES/"training_ready_2026-12-05"
    known=defaultdict(list)
    originals={r["id"]:r for r in rows(frozen/"paired_geometry_augmented_train/annotation_audit.csv") if r.get("centre_longitude_west")}
    for r in scene_records(args.base):
        if not r["objects"]:
            continue
        p=r.get("provenance",{})
        ref=originals.get(r["id"],{})
        lon=p.get("longitude_west",ref.get("centre_longitude_west"))
        lat=p.get("latitude",ref.get("centre_planetographic_latitude"))
        if lon is not None and lat is not None:
            known[r["orbit"]].append((float(lon),float(lat),r["id"]))
    selected=source_receipts()
    for stage in ("mission_search/native_audit_local","mission_search/native_audit_new","mission_search/native_audit_new_catalogue"):
        base=SOURCES/stage
        for ledger in sorted((base/"receipts").glob("*.csv")):
            for r in rows(ledger):
                if r.get("status")=="verified_scene_pair" and float(r["gap_seconds"])<=180 and r.get("file"):
                    selected[f"{stage}/windows/{r['file']}"]=(r,stage,float(r["gap_seconds"]))
    model=EllipseDetector()
    torch.set_num_threads(5)
    model.load_state_dict(torch.load(frozen/"cross_dataset_initialization/rgb_ellipse_first_epoch.pt",map_location="cpu",weights_only=True))
    model.eval()
    seen=set()
    counts=Counter()
    catalog=Catalogue()
    batch, result=[], []
    for filename,(record,cohort,gap) in sorted(selected.items(),key=lambda item:(item[1][0]["split"]=="train",item[0])):
        path=SOURCES/filename
        if not path.is_file() or path.name in seen:
            continue
        seen.add(path.name)
        orbit=int(record["orbit"])
        with np.load(path) as a:
            observed=a["observed"].astype(np.float32)
            valid=a["valid_mask"].astype(bool)
        rgb=observed[1:]
        visible=((rgb>0)&(rgb<30000)&np.isfinite(rgb)).all(axis=0)
        counts["opened"]+=1
        counts[f"PJ{orbit}"]+=1
        noise,core=radiance_quality(observed[0],valid)
        if noise>.18 or core<.65:
            continue
        counts["signal_pass"]+=1
        lon,lat,project=coordinates(record,cohort)
        if orbit in catalog.orbit_tree:
            center_lon,center_lat=lon[64,64],lat[64,64]
            span=float(np.hypot(longitude_delta(lon,center_lon),lat-center_lat).max())
            for ident,confidence,_,outline in catalog.near(orbit,center_lon,center_lat,span):
                if not confidence:
                    continue
                points=project(outline)
                area,rim=mask_coverage(valid,points)
                if area<.91 or rim<.72:
                    continue
                import cv2
                (x,y),(w,h),angle=cv2.fitEllipse(points.astype(np.float32))
                if h>w:
                    w,h=h,w
                    angle+=90
                if h<8 or w>105 or not valid[round(y),round(x)]:
                    continue
                result.append(make_row(cohort,path,record,lon,lat,x,y,w/2,h/2,math.radians(angle),area,rim,1.,f"catalogue_{ident}"))
        batch.append((cohort,path,record,rgb,valid,visible))
        if len(batch)==32:
            infer(model,batch,result)
            batch=[]
        if counts["opened"]%200==0:
            print("Registered windows screened",counts["opened"],"proposals",len(result),flush=True)
    if batch:
        infer(model,batch,result)
    csv_write(args.out/"all_proposals.csv",result)
    chosen=[]
    geographical=defaultdict(list)
    for r in sorted(result,key=lambda r:(-.6*r["score"]-.25*r["area"]-.15*r["rim"],r["path"])):
        orbit,lon,lat=r["orbit"],r["longitude"],r["latitude"]
        if any(signed_distance(lon,lat,x,y)<max(.19,.62*r["radius"]) for x,y,_ in known[orbit]):
            continue
        if any(signed_distance(lon,lat,x,y)<max(.20,.78*max(rad,r["radius"])) for x,y,rad in geographical[orbit]):
            continue
        geographical[orbit].append((lon,lat,r["radius"]))
        chosen.append(r)
    chosen.sort(key=lambda r:(0 if r["orbit"] in EXTERNAL else {"test":1,"validation":2,"train":3}[r["source_split"]],r["orbit"],-r["score"]))
    for i,r in enumerate(chosen,1):
        r.update(id=f"X{i:04d}",sheet=f"{(i-1)//12+1:03d}.png")
    csv_write(args.out/"index.csv",chosen)
    for j in range(0,len(chosen),12):
        subset=chosen[j:j+12]
        sheet=Image.new("RGB",(3*393,4*153),"#161e28")
        draw=ImageDraw.Draw(sheet)
        for i,r in enumerate(subset):
            with np.load(SOURCES/r["path"]) as data:
                rgb=data["observed"][1:]
                mask=data["valid_mask"].astype(bool)
                m=data["observed"][0]
            exposed=rgb_preview(rgb,((rgb>0)&(rgb<30000)).all(axis=0))
            over=Image.composite(exposed,Image.blend(exposed,Image.new("RGB",exposed.size,"magenta"),.55),Image.fromarray(mask.astype(np.uint8)*255))
            pen=ImageDraw.Draw(over)
            pts=[tuple(z) for z in local_polygon(r["x"],r["y"],r["a"],r["b"],math.radians(r["angle"]))]
            pen.line(pts+[pts[0]],fill="yellow",width=1)
            methane=rgb_preview(np.repeat(m[None],3,axis=0),mask)
            x,y=i%3*393,i//3*153
            for k,im in enumerate((exposed,over,methane)):
                sheet.paste(im,(x+k*130,y+1))
            draw.text((x+1,y+132),f'{r["id"]} PJ{r["orbit"]} {r["x"]:.0f},{r["y"]:.0f} {r["a"]:.0f}/{r["b"]:.0f} {r["area"]:.0%}/{r["rim"]:.0%} {r["method"]}',fill="white")
        sheet.save(args.out/subset[0]["sheet"])
    json_write(args.out/"summary.json",dict(windows=dict(counts),proposals=len(result),review=len(chosen)))
    print(dict(counts),"all proposals",len(result),"prioritized",len(chosen),flush=True)


if __name__=="__main__":
    main()

