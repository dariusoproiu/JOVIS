"""Place corrected detector framelets on the native reference grid for validation."""
import numpy as np
import sys
import rasterio
from rasterio.windows import Window
from revise_observed_corpus import OUT, rows

def export(base,tif,reference):
    with rasterio.open(reference) as ds:
        profile=ds.profile.copy()
        profile.update(count=1,dtype="int16",nodata=-32768)
        buffer=np.full(ds.shape,-32768,dtype="int16")
        for done in sorted(base.glob("*/success")):
            with rasterio.open(done.parent/"map.cub") as strip:
                x,y=(~ds.transform)*(strip.transform.c,strip.transform.f)
                if ds.crs!=strip.crs or max(abs(x-round(x)),abs(y-round(y)))>1e-5 or abs(strip.transform.a-ds.transform.a)>1e-5:raise ValueError("Native map grid differs")
                x,y=round(x),round(y)
                l,t=max(0,x),max(0,y)
                r,b=min(ds.width,x+strip.width),min(ds.height,y+strip.height)
                if r<=l or b<=t:continue
                a=strip.read(1,window=Window(l-x,t-y,r-l,b-t))
                valid=(a>=0)&(a<32760)
                dest=buffer[t:b,l:r]
                dest[valid]=a[valid]
        from restore_periodic_methane import recover
        recover(base,ds,buffer)
        with rasterio.open(tif,"w",**profile) as out:out.write(buffer,1)
if __name__=="__main__":
    ref=next(r["product"] for r in rows(OUT/"phase5_dataset_manifest.csv") if "27M00022" in r["pair"])
    base=OUT/("limb_radius_pj27" if "--radius" in sys.argv else "limb_adjusted_pj27")
    for role in ("green","methane"):export(base/role,base/(role+".tif"),ref)
