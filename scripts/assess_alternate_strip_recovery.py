"""Find PJ12 bright mosaic pixels with an independent, in-range projected framelet."""
from pathlib import Path
import json
import numpy as np
import rasterio
from scipy.ndimage import minimum_filter

base = Path(__file__).resolve().parents[1] / "data"
work = next((base / "image_review/strip_recovery_work").glob("*12M00078*"))
out = base / "image_review/observed_gallery/diagnostics"
out.mkdir(exist_ok=True)
with rasterio.open(base / "phase4/products" / work.name / "observed_rgb_methane.tif") as ref:
    original = ref.read(1)
    low_id = np.zeros(ref.shape, np.int16)
    high_id = low_id.copy()
    alt_id = low_id.copy()
    alt_value = low_id.copy()
    def read_strip(path):
        with rasterio.open(path) as ds:
            x,y = (~ref.transform) * (ds.transform.c, ds.transform.f)
            assert ds.crs == ref.crs and np.allclose(ds.res, ref.res)
            assert np.allclose([x,y], np.rint([x,y]), atol=1e-5, rtol=0)
            x,y = round(x), round(y)
            left,top=max(0,x),max(0,y)
            right,bottom=min(ref.width,x+ds.width),min(ref.height,y+ds.height)
            assert right>left and bottom>top
            return ds.read(1,window=((top-y,bottom-y),(left-x,right-x))), np.s_[top:bottom,left:right]
    files = sorted(work.glob("*/unscreened.cub"))
    for f in files:
        frame = int(f.parent.name.split("_")[-1])
        a,win = read_strip(f)
        bright = (a>=4000) & (a<32765)
        low_id[win][bright & (low_id[win]==0)] = frame
        high_id[win][bright] = frame
    for f in files:
        frame = int(f.parent.name.split("_")[-1])
        a,win = read_strip(f.parent/"map.cub")
        clean = minimum_filter(((a>=0) & (a<4000)).astype("uint8"),size=5,mode="constant")>0
        different = (low_id[win]>0) & ((frame!=low_id[win]) | (frame!=high_id[win]))
        choose = clean & different & (alt_id[win]==0) & (original[win]>=4000)
        alt_id[win][choose] = frame
        alt_value[win][choose] = a[choose]
    candidate = alt_id>0
    selected_bright = np.where(alt_id==low_id, high_id, low_id)
    assert np.all(selected_bright[candidate]!=alt_id[candidate])
    result = dict(projected_framelets=len(files), original_bright_pixels=int((original>=4000).sum()),
                  matched_bright_pixels=int(((original>=4000)&(low_id>0)).sum()),
                  independent_in_range_candidates=int(candidate.sum()))
    if candidate.any():
        with rasterio.open(out/"PJ12_alternates.tif","w",driver="GTiff",width=ref.width,height=ref.height,
                           transform=ref.transform,crs=ref.crs,count=3,dtype="int16",nodata=-32768,compress="deflate") as dst:
            for i,(band,label) in enumerate([(alt_value,"alternate projected methane"),(selected_bright,"bright source framelet"),(alt_id,"alternate source framelet")],1):
                dst.write(np.where(candidate,band,-32768).astype("int16"),i)
                dst.set_band_description(i,label)
    (out/"PJ12_overlap.json").write_text(json.dumps(result,indent=2))
    print(result)
