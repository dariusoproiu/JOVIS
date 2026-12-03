"""Display-only comparison of detector strips and overlap-adjusted methane on one representative scene."""
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import distance_transform_edt
import rasterio
from rasterio.windows import Window
from revise_observed_corpus import OUT,ROOT,rows,table
from run_label_calibration_batch import STAGE
import sys
import json
def main(c=None,bulk=False):
    dest=ROOT/"data/image_review";dest.mkdir(exist_ok=True)
    c=c or next(r for r in rows(OUT/"phase5_dataset_manifest.csv") if r["catalog_index"]=="9261")
    base=STAGE/"framelets"/c["pair"]
    if not base.exists():base=OUT/"geometry_products"/c["pair"]
    if "27M00022" in c["pair"]:base=OUT/"geometry_pilot"
    size=512;x=int(c["column"])-256;y=int(c["row"])-256
    strips=[];names=[]
    with rasterio.open(c["product"]) as ds:
        rgb=ds.read([2,3,4],window=Window(x,y,size,size),boundless=True,fill_value=-32768)
        for p in sorted(base.glob("*/success")):
            with rasterio.open(p.parent/"map.cub") as d:
                xx,yy=(~ds.transform)*(d.transform.c,d.transform.f);xx,yy=round(xx),round(yy)
                l,t=max(x,xx),max(y,yy);r,b=min(x+size,xx+d.width),min(y+size,yy+d.height)
                if r<=l or b<=t:continue
                z=d.read(1,window=Window(l-xx,t-yy,r-l,b-t)).astype(float)
                z[(z<0)|(z>=4000)]=np.nan
                if np.isfinite(z).sum()<30:continue
                a=np.full((size,size),np.nan);a[t-y:b-y,l-x:r-x]=z;strips.append(a);names.append(p.parent.name)
    n=len(strips);equations=[];deltas=[];pairs=[]
    for i in range(n):
        for j in range(i):
            select=np.isfinite(strips[i])&np.isfinite(strips[j]);yy,xx=np.where(select)
            if len(xx)<200:continue
            # Fit on alternating 32-native-pixel blocks. Reserve complementary blocks for checking.
            fit=(xx//32+yy//32)%2==0
            if fit.sum()<75 or (~fit).sum()<75:continue
            diff=(strips[i]-strips[j])[select]
            delta=float(np.median(diff[fit]));row=np.zeros(n);row[i]=1;row[j]=-1
            equations.append(row);deltas.append(delta);pairs.append((i,j,diff[~fit]))
    if not strips:raise ValueError("No valid framelet samples at selected location")
    shifts=np.linalg.lstsq(equations,deltas,rcond=None)[0] if pairs else np.zeros(n)
    raw=np.full((size,size),np.nan);total=np.zeros_like(raw);weight=np.zeros_like(raw)
    for a,s in zip(strips,shifts):
        m=np.isfinite(a);raw[m]=a[m];w=np.minimum(distance_transform_edt(m),16)
        total[m]+=(a[m]-s)*w[m];weight+=w
    blend=np.divide(total,weight,out=np.full_like(total,np.nan),where=weight>0)
    lo,hi=np.nanpercentile(raw,[1,99])
    def scale(a,l,h):
        return np.uint8(255*np.nan_to_num(np.clip((a-l)/max(h-l,1),0,1)))
    def gray(a):return Image.fromarray(scale(a,lo,hi))
    img=Image.new("RGB",(size*3, size+48),"white");draw=ImageDraw.Draw(img)
    good=(rgb>=0).all(0);rc=np.stack([scale(a,*np.percentile(a[good],[1,99])) for a in rgb],axis=-1);rc[~good]=0
    for i,(view,label) in enumerate([(Image.fromarray(rc),"RGB observation"),(gray(raw),"Observed methane, original strip joins"),(gray(blend),"Methane, overlap-adjusted display only")]):
        img.paste(view,(i*size,48));draw.text((i*size+10,12),label,fill="black",font=ImageFont.truetype("segoeui.ttf",19))
    name="native_details/"+c["pair"]+".png" if bulk else "PJ28_native_comparison.png"
    (dest/name).parent.mkdir(exist_ok=True)
    img.save(dest/name)
    before=np.concatenate([np.abs(v) for i,j,v in pairs]) if pairs else np.array([])
    after=np.concatenate([np.abs(v-shifts[i]+shifts[j]) for i,j,v in pairs]) if pairs else np.array([])
    res=dict(pair=c["pair"],file=name,framelets=n,overlap_pairs=len(pairs),heldout_samples=len(before),median_abs_difference_before=float(np.median(before)) if pairs else None,median_abs_difference_after=float(np.median(after)) if pairs else None,overlap_mean_before=float(before.mean()) if pairs else None,overlap_mean_after=float(after.mean()) if pairs else None,source_metres_per_pixel=c["source_pixel_size_x_m"],catalog_index=c["catalog_index"])
    if not bulk:(dest/"overlap_test.json").write_text(json.dumps(res,indent=2))
    return res
if __name__=="__main__":
    if "--all" in sys.argv:
        groups={}
        for r in rows(OUT/"phase5_dataset_manifest.csv"):groups.setdefault(r["pair"],[]).append(r)
        records=[];unavailable=[]
        for pair,rr in groups.items():
            if not ((STAGE/"framelets"/pair).exists() or (OUT/"geometry_products"/pair).exists() or "27M00022" in pair):continue
            c=next((r for r in rr if r["catalog_index"]=="9261"),rr[len(rr)//2])
            candidates=[c]+[r for r in rr if r!=c]
            for candidate in candidates:
                try:result=main(candidate,True)
                except ValueError as exc:
                    if str(exc)!="No valid framelet samples at selected location":raise
                    continue
                records.append(result);break
            else:unavailable.append(dict(pair=pair,reason="No valid corrected strip samples in any candidate cutout"))
        table(ROOT/"data/image_review/native_details.csv",records)
        if unavailable:table(ROOT/"data/image_review/native_unavailable.csv",unavailable)
        print("Native detail views",len(records))
    else:print(main())
