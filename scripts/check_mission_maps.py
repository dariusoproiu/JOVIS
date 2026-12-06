"""Measure geometric offsets against independently delivered same-filter PDS maps."""
import re
import sys
import numpy as np
import rasterio
from pyproj import CRS, Transformer
from scipy.ndimage import map_coordinates, binary_erosion
from rasterio.windows import Window
from rasterio.enums import Resampling
from check_wide_alignment import score_shift
from revise_observed_corpus import OUT, rows,table

def read_map(orbit,role):
    label=next((OUT/"reference_maps").glob(f"*_{orbit:02d}{role}00000*.LBL"))
    meta=label.read_text()
    def num(k):return int(re.search(fr"^\s*{k}\s*=\s*(\d+)",meta,re.M)[1])
    data=np.memmap(label.with_suffix(".IMG"),dtype="uint8",mode="r",shape=(num("BANDS"),num("LINES"),num("LINE_SAMPLES")))
    return data,num("MAP_RESOLUTION")

def main(orbit):
    targets=[r for r in rows(OUT/"phase5_dataset_manifest.csv") if int(r["orbit"])==orbit]
    maps={k:read_map(orbit,k) for k in "HP"}
    result=[]
    for r in targets:
        with rasterio.open(r["product"]) as ds:
            source_crs=CRS.from_user_input(ds.crs)
            proj=Transformer.from_crs(source_crs,source_crs.geodetic_crs,always_xy=True)
            width=7e6/ds.transform.a
            d=(np.arange(256)+.5-128)*width/256
            col,line=np.meshgrid(float(r["column"])+.5+d,float(r["row"])+.5+d)
            x,y=ds.transform*(col,line)
            east,centric=proj.transform(x,y)
            graphic=np.rad2deg(np.arctan((71492/66854)**2*np.tan(np.deg2rad(centric))))
        with np.load(r["patch_path"]) as z:
            a=z["observed"];m=z["valid_mask"]>0
        pilot=OUT/"geometry_pilot/labelled_methane.tif"
        channels={"H":a[0],"P":a[1:].mean(axis=0)}
        if "27M00022" in r["pair"] and pilot.is_file():
            with rasterio.open(pilot) as fix:
                w=Window(float(r["column"])+.5-width/2,float(r["row"])+.5-width/2,width,width)
                channels["H_pilot"]=fix.read(1,window=w,out_shape=(256,256),resampling=Resampling.bilinear,boundless=True)
        for role,source in channels.items():
            data,res=maps[role[0]]
            xi=((east+180)%360)*res-.5
            yi=(90-graphic)*res-.5
            ref=np.mean([map_coordinates(b,[yi,xi],order=1,mode="nearest") for b in data],axis=0)
            valid=m & binary_erosion((ref>1)&(ref<255)&(source>=0),iterations=4)
            row=dict(pair=r["pair"],index=r["catalog_index"],role=role,coverage=round(valid.mean(),4),dy="",dx="",peak="",zero="")
            if valid.mean()>.65:
                dy,dx,peak,zero=score_shift(source,ref,valid)
                row.update(dy=dy,dx=dx,peak=peak,zero=zero)
            result.append(row)
    table(OUT/f"mission_map_check_pj{orbit}.csv",result)
    from collections import defaultdict
    groups=defaultdict(list)
    for r in result: groups[r["role"]].append(r)
    for k,group in groups.items():
        usable=[r for r in group if r["peak"]!=""]
        good=[r for r in usable if r["peak"]>=.5]
        print(orbit,k,"total/covered/strong",len(group),len(usable),len(good), "median zero and shift in strong samples", [(key,round(np.median([r[key] for r in good]),2)) for key in ("zero","dy","dx")] if good else [])
if __name__=="__main__":
    for orbit in sys.argv[1:]:main(int(orbit))
