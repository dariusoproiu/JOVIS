"""Export the native validity mask for new tiles and create correctly stretched previews."""
import os
from collections import Counter
from pathlib import Path
import numpy as np
import rasterio
from rasterio.windows import Window
from scipy import ndimage
from revise_observed_corpus import OUT,ROOT,rows,table,review_image

def main():
    out=OUT/"source_masks"
    out.mkdir(exist_ok=True)
    raw={r["methane_rdr_pid"]:r for r in rows(ROOT/"phase3b_core_pair_qc.csv")}
    audit=rows(OUT/"pair_audit.csv")
    results=[]
    for r in audit:
        pair=r["pair"]
        path=ROOT/"data/phase4/products"/pair/"observed_rgb_methane.tif"
        if r["status"] in {"hold_bright_tail","quarantined_raw","failed_projection"} or not path.is_file():
            results.append(dict(pair=pair,status=r["status"],source_mask="",safe_native_pixels=0))
            continue
        if r["status"] not in {"locally_retained","no_retained_patches"}:
            results.append(dict(pair=pair,status=r["status"],source_mask="",safe_native_pixels=0));continue
        target=out/(pair+".tif");tmp=target.with_suffix(".tmp.tif")
        mx=float(raw[pair.split("__")[0]]["rgb_maximum"])
        count=0
        with rasterio.open(path) as ds:
            profile=dict(driver="GTiff",width=ds.width,height=ds.height,count=1,dtype="uint8",transform=ds.transform,crs=ds.crs,compress="deflate",tiled=True,nbits=1)
            with rasterio.open(tmp,"w",**profile) as output:
                for y in range(0,ds.height,256):
                    h=min(256,ds.height-y)
                    lo=max(0,y-10);end=min(ds.height,y+h+10)
                    a=ds.read(window=Window(0,lo,ds.width,end-lo))
                    missing=(a==ds.nodata).any(axis=0)
                    anomaly=~missing & ((a<0).any(axis=0)|(a[0]>=4000)|(a[1:]>mx).any(axis=0))
                    safe=~(missing|ndimage.maximum_filter(anomaly,size=21))
                    core=safe[y-lo:y-lo+h]
                    output.write(core.astype("uint8"),1,window=Window(0,y,ds.width,h));count+=int(core.sum())
                output.set_band_description(1,"joint valid before tile resampling; 1=use")
            os.replace(tmp,target)
            with rasterio.open(target) as mask:
                shape=(max(1,round(768*ds.height/max(ds.shape))),max(1,round(768*ds.width/max(ds.shape))))
                a=ds.read(out_shape=(4,*shape));v=(a!=ds.nodata).all(axis=0)
                if v.any():review_image(OUT/"previews"/(pair+".png"),a,v,mask.read(1,out_shape=shape)>0)
            results.append(dict(pair=pair,status=r["status"],source_mask="source_masks/"+target.name,safe_native_pixels=count))
    table(OUT/"source_mask_manifest.csv",results)
    print("Native masks",sum(bool(r["source_mask"]) for r in results),"statuses",Counter(r["status"] for r in results))
if __name__=="__main__":main()
