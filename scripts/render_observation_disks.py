"""Browse observed footprints on a north-up sphere, with unobserved areas marked explicitly."""
from pathlib import Path
import csv,html
import numpy as np
import rasterio
from rasterio.enums import Resampling
from pyproj import CRS,Transformer
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import map_coordinates
from revise_observed_corpus import ROOT,OUT,table,rows
from run_label_calibration_batch import STAGE

def main():
    dest=ROOT/"data/image_review";folder=dest/"planet_views";folder.mkdir(parents=True,exist_ok=True)
    N=560;axis=(np.arange(N)+.5-N/2)/(N/2-7);u,v=np.meshgrid(axis,-axis);disk=u*u+v*v<=1;z=np.sqrt(np.maximum(0,1-u*u-v*v))
    font=ImageFont.truetype("segoeui.ttf",17);small=ImageFont.truetype("segoeui.ttf",14)
    data=[]
    used={r["pair"] for r in rows(ROOT/"data/phase6_checked_experiment/manifest.csv")}
    audit={r["pair"]:r["status"] for r in rows(OUT/"pair_audit.csv")}
    for path in sorted((ROOT/"data/phase4/products").glob("*/observed_rgb_methane.tif")):
        pair=path.parent.name
        corrected=STAGE/"products"/pair/"methane_label_geometry.tif"
        if not corrected.exists():corrected=OUT/"geometry_products"/pair/"labelled_methane.tif"
        if "27M00022" in pair and not corrected.exists():corrected=OUT/"geometry_pilot/labelled_methane.tif"
        with rasterio.open(path) as ds:
            scale=min(1,2200/max(ds.shape));h,w=[max(1,round(k*scale)) for k in ds.shape]
            bands=ds.read(out_shape=(4,h,w),resampling=Resampling.nearest).astype(np.float32)
            if corrected.exists():
                with rasterio.open(corrected) as d:
                    assert d.crs==ds.crs and d.transform.almost_equals(ds.transform)
                    bands[0]=d.read(1,out_shape=(h,w))
            valid=(bands>=0)&(bands<30000);valid[0]&=bands[0]<4000
            yi,xi=np.where(valid[0]&valid[1:].all(0))
            if len(yi)<5:raise ValueError(pair)
            step=max(1,len(yi)//12000);xi=xi[::step];yi=yi[::step]
            trans=ds.transform*ds.transform.scale(ds.width/w,ds.height/h)
            crs=CRS.from_user_input(ds.crs);proj=Transformer.from_crs(crs.geodetic_crs,crs,always_xy=True,force_over=True)
            lon,lat=proj.transform(*(trans*(xi+.5,yi+.5)),direction="INVERSE")
            l,b=np.deg2rad(lon),np.deg2rad(lat);center=np.array([np.mean(np.cos(b)*np.cos(l)),np.mean(np.cos(b)*np.sin(l)),np.mean(np.sin(b))])
            l=np.arctan2(center[1],center[0]);b=np.arctan2(center[2],np.hypot(*center[:2]))
            lat=np.arcsin(np.clip(v*np.cos(b)+z*np.sin(b),-1,1));lon=l+np.arctan2(u,z*np.cos(b)-v*np.sin(b))
            result=np.zeros((4,N,N),np.float32);use=np.zeros(result.shape,bool)
            for wrap in (0,-360,360):
                px,py=(~trans)*proj.transform(np.rad2deg(lon)+wrap,np.rad2deg(lat));coord=[py-.5,px-.5]
                for i in range(4):
                    wt=map_coordinates(valid[i].astype(np.float32),coord,order=1,mode="constant")
                    sel=(wt>.999)&disk&~use[i]
                    if sel.any():
                        sample=map_coordinates(np.where(valid[i],bands[i],0.),coord,order=1,mode="constant");result[i,sel]=sample[sel];use[i,sel]=True
            status=("Source of checked Phase 6 windows" if pair in used else
                    "Excluded from Phase 6: unusually bright raw methane values" if audit.get(pair)=="hold_bright_tail" else
                    "Coverage only: no windows in the checked Phase 6 experiment")
            canvas=Image.new("RGB",(2*N, N+106),"white");draw=ImageDraw.Draw(canvas)
            for idx,channels in enumerate([[1,2,3],[0,0,0]]):
                common=use[channels].all(0);view=np.zeros((N,N,3),np.uint8);view[:]=[12,16,23];view[disk]=[53,62,73]
                if not common.any():raise ValueError("No displayed footprint "+pair)
                for j,k in enumerate(channels):
                    lo,hi=np.percentile(result[k,common],[1,99]);view[:,:,j][common]=np.uint8(255*np.clip((result[k,common]-lo)/max(hi-lo,1),0,1))
                canvas.paste(Image.fromarray(view),(idx*N,42))
                draw.text((idx*N+12,9),"RGB observation" if idx==0 else "Observed methane band",font=font,fill="black")
            draw.text((12,N+49),pair+"    |    Grey = no displayed sample    |    Footprint-centred spherical map, north up",font=small,fill="black")
            draw.text((12,N+75),status,font=font,fill="#57391d")
            canvas.save(folder/(pair+".jpg"),quality=92)
            data.append(dict(pair=pair,image="planet_views/"+pair+".jpg",corrected_methane_grid=corrected.exists(),longitude_east=float(np.rad2deg(l)),latitude_centric=float(np.rad2deg(b))))
    table(dest/"planet_views.csv",data)
    cards=""
    for r in sorted(data,key=lambda r:(r["pair"] not in used,r["pair"])):
        pair=r["pair"];detail="native_details/"+pair+".png"
        state="Checked windows used" if pair in used else "Bright-tail exclusion" if audit.get(pair)=="hold_bright_tail" else "Coverage only"
        cards+='<article><a href="'+r["image"]+'"><img loading="lazy" src="'+r["image"]+'" alt="'+pair+'"><span>'+pair.split("__")[0]+'</span></a>'+state+(' ? <a href="'+detail+'">Native cloud detail</a>' if (dest/detail).exists() else '')+'</article>'
    (dest/"index.html").write_text('<!doctype html><meta charset=utf-8><title>JOVIS observations</title><style>body{font:16px system-ui;margin:2em;color:#23272d}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(310px,1fr));gap:1em}img{width:100%}a{color:#174c70}span{display:block}</style><h1>JOVIS observations</h1><p>RGB and observed methane shown on a footprint-centred sphere. Grey marks unobserved or screened pixels. Brightness is stretched separately for viewing. These views show coverage and do not certify registration.</p><p><a href="PJ28_native_comparison.png">Open the native-resolution cloud detail and strip comparison</a></p><main>'+cards+'</main>',encoding="utf-8")
    print("rendered",len(data),flush=True)
if __name__=="__main__":main()
