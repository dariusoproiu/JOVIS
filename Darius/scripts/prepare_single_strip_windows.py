"""Reconstruct the withheld warp and retain one source-framelet interior per native window."""
from pathlib import Path
from collections import Counter
import json,re
import numpy as np
import rasterio
from rasterio.windows import Window
from scipy.ndimage import maximum_filter,minimum_filter,median_filter,map_coordinates,binary_dilation
from scipy.interpolate import RegularGridInterpolator
from PIL import Image,ImageDraw
from revise_observed_corpus import ROOT,OUT,rows,table
from run_label_calibration_batch import STAGE
from assess_local_registration import HALF,local_prediction

def main(src=None,out=None,ablation=False,source_review=None):
    src=src or ROOT/"data/phase6_checked_windows"
    out=out or ROOT/"data/phase6_single_strip"
    if source_review is None:
        out.mkdir(exist_ok=False);(out/"windows").mkdir()
    samples={r["catalog_index"]:r for r in rows(OUT/"phase5_dataset_manifest.csv")}
    records=[];audit=[];models={};geometries={}
    for row in rows(src/"manifest.csv"):
        if source_review is not None and row["split"]!="train":continue
        idx=row["catalog_index"];c=samples[idx];pair=row["pair"];key=re.search(r"_(\d+M\d+)_",pair)[1]
        base=STAGE/"framelets"/pair
        if base.exists():
            run=STAGE/json.loads((STAGE/"alignment_status"/(pair+".json")).read_text())["run"]
        else:
            base=OUT/"geometry_products"/pair
            run=next((OUT/"local_registration_checks").glob("*/"+key+"_controls.csv")).parent
        if idx not in models:
            cx,cy=int(c["column"]),int(c["row"]);h=int(np.ceil(3500000/float(c["source_pixel_size_x_m"])))
            points=[]
            for v in rows(run/(key+"_controls.csv")):
                x,y,dx,dy=[float(v[k]) for k in ["x","y","dx","dy"]]
                if abs(x-cx)>h+HALF+32 or abs(y-cy)>h+HALF+32:points.append(dict(x=x+dx,y=y+dy,dx=dx,dy=dy))
            xs=np.linspace(cx-h,cx+h,max(2,int(np.ceil(2*h/16))+1))
            ys=np.linspace(cy-h,cy+h,len(xs));v=np.full((len(ys),len(xs),2),np.nan)
            for i,y in enumerate(ys):
                for j,x in enumerate(xs):
                    pred=local_prediction(np.array([x,y]),points)
                    if pred is not None:v[i,j]=pred
            models[idx]=RegularGridInterpolator((ys,xs),v)
        if pair not in geometries:
            sources=[]
            with rasterio.open(c["product"]) as ref:
                for n,done in enumerate(sorted(base.glob("*/success")),1):
                    file=done.parent/"map.cub"
                    with rasterio.open(file) as ds:
                        x,y=(~ref.transform)*(ds.transform.c,ds.transform.f)
                        assert ref.crs==ds.crs and max(abs(x-round(x)),abs(y-round(y)))<1e-5
                        sources.append((n,file,round(x),round(y),ds.width,ds.height))
            geometries[pair]=sources
        x,y=int(row["native_x"]),int(row["native_y"])
        label=np.zeros((200,200),np.int16);raw=np.full(label.shape,-32768,np.float32)
        layers=[]
        for n,p,xo,yo,w,h in geometries[pair]:
            l,t=max(x-36,xo),max(y-36,yo);r,b=min(x+164,xo+w),min(y+164,yo+h)
            if r<=l or b<=t:continue
            with rasterio.open(p) as ds:a=ds.read(1,window=Window(l-xo,t-yo,r-l,b-t))
            valid=(a>=0)&(a<32760);sl=np.s_[t-y+36:b-y+36,l-x+36:r-x+36]
            if source_review is not None:
                layer=np.full(raw.shape,np.nan,np.float32);layer[sl]=np.where(valid,a,np.nan);layers.append((n,layer))
            label[sl][valid]=n;raw[sl][valid]=a[valid]
        yy,xx=np.mgrid[y:y+128,x:x+128];delta=models[idx]((yy,xx))
        if not np.isfinite(delta).all():raise ValueError("Window outside fit support")
        coord=[yy-y+36-delta[:,:,1],xx-x+36-delta[:,:,0]]
        recovered=map_coordinates(raw,coord,order=1,prefilter=False)
        with np.load(row["patch_path"]) as z:obs=z["observed"];roi=z["vortex_mask"].astype(bool)
        if not np.allclose(recovered,obs[0],rtol=0,atol=.02):raise ValueError("Projected sample mismatch: "+idx)
        if source_review is not None:
            source_review(row,layers,coord,obs)
            continue
        strips=map_coordinates(label,coord,order=0)
        interior=(strips>0)&(maximum_filter(strips,9)==minimum_filter(strips,9))
        counts=Counter(strips[interior].tolist())
        if not counts:continue
        strip=counts.most_common(1)[0][0];valid=interior&(strips==strip)
        if ablation:
            masks={"original_safe":np.ones_like(valid),"all_interiors":interior,"dominant_interior":valid.copy()}
            all_valid=interior.copy()
        for band in obs:
            d=band-median_filter(band,size=7)
            scale=max(1.,1.4826*np.median(np.abs(d[valid]-np.median(d[valid])))) if valid.any() else 1.
            valid &= ~binary_dilation(abs(d)>4*scale,iterations=3)
            if ablation:
                all_scale=max(1.,1.4826*np.median(np.abs(d[all_valid]-np.median(d[all_valid])))) if all_valid.any() else 1.
                all_valid &= ~binary_dilation(abs(d)>4*all_scale,iterations=3)
                if "dominant_methane_screen" not in masks:
                    masks.update(dominant_methane_screen=valid.copy(),all_methane_screen=all_valid.copy())
        name=Path(row["patch_path"]).name
        if ablation:
            np.savez_compressed(out/"windows"/name,**masks,all_four_screens=all_valid,dominant_four_screens=valid)
            continue
        audit.append(dict(file=name,strip=strip,valid_pixels=int(valid.sum()),roi_pixels=int((roi&valid).sum())))
        if valid.sum()<1024:continue
        obs[:,~valid]=0
        patch=out/"windows"/name
        np.savez_compressed(patch,observed=obs,valid_mask=valid.astype(np.uint8),vortex_mask=(roi&valid).astype(np.uint8))
        records.append(dict(row,patch_path=str(patch)))
    if source_review is not None or ablation:return
    table(out/"manifest.csv",records);table(out/"mask_audit.csv",audit)
    by_split=Counter(r["split"] for r in records);print(by_split)
    train=[]
    for i in range(0,len(records),12):
        subset=records[i:i+12];sheet=Image.new("RGB",(840,((len(subset)+2)//3)*155),"white");draw=ImageDraw.Draw(sheet)
        for j,r in enumerate(subset):
            with np.load(r["patch_path"]) as z:a=z["observed"];v=z["valid_mask"]>0
            if r["split"]=="train":train.append(a[:,v])
            def stretch(b):
                lo,hi=np.percentile(b[v],[1,99]);return np.uint8(255*np.clip((b-lo)/max(hi-lo,1),0,1))
            rgb=np.stack([stretch(b) for b in a[1:]],axis=-1);ch=np.repeat(stretch(a[0])[:,:,None],3,axis=2)
            rgb[~v]=ch[~v]=[38,50,65];x=(j%3)*280;y=(j//3)*155
            for dx,arr in [(0,rgb),(130,ch)]:sheet.paste(Image.fromarray(arr),(x+dx,y))
            draw.text((x,y+130),f"PJ{r['orbit']} #{r['catalog_index']} RGB | methane",fill="black")
        sheet.save(out/f"checked_{i:03}.png")
    a=np.concatenate(train,axis=1)
    (out/"normalization.json").write_text(json.dumps(dict(mean=a.mean(1,dtype=float).tolist(),std=a.std(1,dtype=float).tolist(),median=np.median(a,axis=1).tolist())))
if __name__=="__main__":main()
