"""Independently compare all displayed data panels and missing-data pixels to their source TIFFs."""
import numpy as np
from PIL import Image
import rasterio
from revise_observed_corpus import ROOT,OUT,rows,table
def main():
    results=[]
    metadata={r["methane_rdr_pid"]:r for r in rows(ROOT/"phase3b_core_pair_qc.csv")}
    for p in sorted((ROOT/"data/phase4/products").glob("*/observed_rgb_methane.tif")):
        pair=p.parent.name
        source=metadata[pair.split("__")[0]]
        hold=float(source["methane_p999"])>=4000 and float(source["methane_maximum"])<30000
        with Image.open(OUT/"previews"/(pair+".png")) as im:preview=np.asarray(im.convert("RGB"))
        h=preview.shape[0]-26;w=preview.shape[1]//3
        with rasterio.open(p) as ds:
            assert ds.count==4 and ds.crs and ds.tags()["band_order"]=="methane,red,green,blue"
            assert (h,w)==tuple(max(1,round(768*n/max(ds.width,ds.height))) for n in ds.shape)
            bands=ds.read(out_shape=(4,h,w));valid=(bands!=ds.nodata).all(0)
        panels=[]
        for b in bands:
            lo,hi=np.percentile(b[valid],[2,98]);v=np.uint8(255*np.clip((b.astype(float)-lo)/max(hi-lo,1),0,1));v[~valid]=24;panels.append(v)
        rgb=np.stack(panels[1:],-1);methane=np.repeat(panels[0][:,:,None],3,2);overlay=methane.copy()
        safe=(bands>=0).all(0)&(bands[0]<4000)&(not hold)
        mask_path=OUT/"source_masks"/(pair+".tif")
        if mask_path.exists():
            with rasterio.open(mask_path) as mask:safe=mask.read(1,out_shape=(h,w))>0
        overlay[valid&~safe]=[220,55,60]
        diffs=int(np.any(np.concatenate([rgb,methane,overlay],axis=1)!=preview[26:],axis=2).sum())
        results.append(dict(pair=pair,preview_pixels=3*h*w,shared_pixels=int(valid.sum()),mismatched_display_pixels=diffs))
    table(ROOT/"data/phase6_checked_experiment/preview_verification.csv",results)
    print(len(results),"products;",sum(r["mismatched_display_pixels"] for r in results),"display pixel mismatches")
if __name__=="__main__":main()
