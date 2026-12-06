"""Compare historical and PDS-label camera geometry on identical PJ27 footprint pixels."""
from pathlib import Path
import json
import sys
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window
from scipy.ndimage import binary_erosion
from check_wide_alignment import score_shift
from revise_observed_corpus import ROOT, OUT, rows, table

def main(key="27M00022"):
    records=[r for r in rows(OUT/"phase5_dataset_manifest.csv") if key in r["pair"]]
    if len({r["pair"] for r in records})!=1:raise ValueError("Select one product")
    base=OUT/"geometry_pilot" if key=="27M00022" else OUT/"geometry_products"/records[0]["pair"]
    result=[]
    with rasterio.open(records[0]["product"]) as ds:
        profile=ds.profile.copy()
        profile.update(count=1,dtype="int16",nodata=-32768)
        native=np.full(ds.shape,-32768,dtype="int16")
        for success in sorted(base.glob("*/success")):
            with rasterio.open(success.parent/"map.cub") as strip:
                x,y=(~ds.transform)*(strip.transform.c,strip.transform.f)
                assert ds.crs==strip.crs and abs(x-round(x))<1e-5 and abs(y-round(y))<1e-5
                x,y=round(x),round(y)
                l,t=max(0,x),max(0,y)
                r,b=min(ds.width,x+strip.width),min(ds.height,y+strip.height)
                if r<=l or b<=t: continue
                tile=strip.read(1,window=Window(l-x,t-y,r-l,b-t))
                dest=native[t:b,l:r]
                valid=(tile>=0)&(tile<32760)
                dest[valid]=tile[valid]
        tif=base/"labelled_methane.tif"
        with rasterio.open(tif,"w",**profile) as out: out.write(native,1)
        with rasterio.open(tif) as fixed:
            width=7e6/ds.transform.a
            for r in records:
                w=Window(float(r["column"])+.5-width/2,float(r["row"])+.5-width/2,width,width)
                methane=fixed.read(1,window=w,out_shape=(256,256),resampling=Resampling.bilinear,boundless=True,masked=True)
                with np.load(r["patch_path"]) as z:
                    original=z["observed"]; valid=z["valid_mask"]>0
                valid &= binary_erosion(~np.ma.getmaskarray(methane)&(methane.filled(-1)>=0)&(methane.filled(4000)<4000),iterations=3)
                if valid.mean()<.6: continue
                rgb=original[1:].mean(axis=0)
                a=score_shift(original[0],rgb,valid)
                b=score_shift(methane.filled(0),rgb,valid)
                result.append(dict(index=r["catalog_index"],row=r["row"],column=r["column"],old_dy=a[0],old_dx=a[1],old_peak=a[2],old_zero=a[3],new_dy=b[0],new_dx=b[1],new_peak=b[2],new_zero=b[3]))
    table(base/"comparison.csv",result)
    for col in ["old_zero","new_zero","old_peak","new_peak"]:
        print(col,np.quantile([r[col] for r in result],[0,.25,.5,.75,1]))
    print("n",len(result), "strong old matches", sorted(result,key=lambda r:-r["old_peak"])[:5])
if __name__=="__main__": main(*sys.argv[1:])
