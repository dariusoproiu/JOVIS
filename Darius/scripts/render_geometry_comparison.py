"""Render measured, same-window reprojection comparisons in native observation units."""
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window
from revise_observed_corpus import OUT,rows

def stretch(a):
    a=np.where((a>=0)&(a<30000),a,np.nan)
    lo,hi=np.nanpercentile(a,[2,98])
    gray=np.nan_to_num(np.clip((a-lo)/(hi-lo),0,1),nan=0.0)
    return Image.fromarray(np.uint8(255*gray)).convert("RGB")
def get(path,r):
    with rasterio.open(path) as ds:
        width=7e6/ds.transform.a
        w=Window(float(r["column"])+.5-width/2,float(r["row"])+.5-width/2,width,width)
        return ds.read(1,window=w,out_shape=(256,256),resampling=Resampling.bilinear,boundless=True)
def main():
    records=rows(OUT/"phase5_dataset_manifest.csv")
    ids=["10436","8747"]
    canvas=Image.new("RGB",(4*272+16,642),"white")
    draw=ImageDraw.Draw(canvas)
    font=ImageFont.truetype("segoeui.ttf",15)
    for i,id in enumerate(ids):
        r=next(r for r in records if r["catalog_index"]==id)
        with np.load(r["patch_path"]) as z:
            a=z["observed"];mask=z["valid_mask"]>0
            orig=np.where(mask,a[0],np.nan);green=np.where(mask,a[2],np.nan)
        folder=OUT/"geometry_pilot" if i else OUT/"geometry_products"/r["pair"]
        newer=get(folder/"labelled_methane.tif",r)
        panels=[("Observed green",green),("Original methane",orig),("Label-corrected methane",newer)]
        if i:panels.append(("Limb-adjusted methane",get(OUT/"limb_adjusted_pj27/methane.tif",r)))
        y=i*315
        draw.text((16,y+3),f'PJ{r["orbit"]}   |   Catalogue {id}   |   Same mapped area, 7,000 km across',fill="black",font=font)
        for j,(name,arr) in enumerate(panels):
            x=16+j*272
            draw.text((x,y+29),name,fill="black",font=font)
            canvas.paste(stretch(arr),(x,y+51))
    canvas.save(OUT/"geometry_pilot_comparison.png")
if __name__=="__main__":main()
