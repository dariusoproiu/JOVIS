"""Trace retained PJ27 patch locations back to the independently projected pilot strip."""
import json
from pathlib import Path
import numpy as np
import rasterio
from rasterio.windows import Window
from revise_observed_corpus import ROOT,OUT,rows

def main():
    p=ROOT/"data/phase3b/pilot_pj27"
    pair="JNCR_2020154_27M00022_V01__JNCR_2020154_27C00023_V01"
    with rasterio.open(p/"masked/methane_METHANE_0010.cub") as ds:
        source=ds.read(1,masked=True).compressed()
    with rasterio.open(OUT/"pj27_bilinear.cub") as bil,rasterio.open(p/"projected/map_methane_METHANE_0010.cub") as cub,rasterio.open(ROOT/"data/phase4/products"/pair/"observed_rgb_methane.tif") as ds:
        assert bil.crs==cub.crs and bil.shape==cub.shape and bil.transform.almost_equals(cub.transform)
        a=cub.read(1);b=bil.read(1);valid=(a!=cub.nodata)&(b!=bil.nodata)
        x,y=(~ds.transform)*(cub.transform.c,cub.transform.f)
        assert abs(x-round(x))<1e-5 and abs(y-round(y))<1e-5
        x,y=round(x),round(y)
        win=Window(x,y,cub.width,cub.height)
        native=ds.read(1,window=win,boundless=True,fill_value=ds.nodata)
        shared=valid&(native==a)
        with rasterio.open(OUT/"source_masks"/(pair+".tif")) as mask:
            safe=mask.read(1,window=win,boundless=True,fill_value=0)>0
        def describe(sel):
            delta=np.abs(a[sel].astype(float)-b[sel])
            return dict(samples=int(sel.sum()),absolute_difference_quantiles=np.percentile(delta,[50,95,99,99.9,100]).tolist()) if delta.size else dict(samples=0)
        result=dict(source_min=int(source.min()),source_max=int(source.max()),cubic_min=int(a[valid].min()),bilinear_min=int(b[valid].min()),common_grid=True,overlap_with_export=describe(shared),safe_mask_overlap=describe(shared&safe))
    (OUT/"pilot_result.json").write_text(json.dumps(result,indent=2))
    print(result)
if __name__=="__main__":main()
